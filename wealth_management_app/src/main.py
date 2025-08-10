from services.macro_data_fetcher import MacroDataFetcher
from models.portfolio_optimization import PortfolioOptimization
# from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from services.alpaca_trading import AlpacaTrading
# from services.huggingface_service import HuggingFaceService
from services.config import ALPACA_API_KEY, ALPACA_SECRET_KEY, FRED_API_KEY
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

# ==============================
# PyTorch (works with Python 3.13)
# ==============================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------- Positional Encoding ----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: (batch, time, d_model)
        T = x.size(1)
        return x + self.pe[:, :T, :]


# ---------- Transformer Regressor ----------
class TransformerRegressor(nn.Module):
    def __init__(self, n_features: int, n_outputs: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 2, dim_feedforward: int = 256, dropout: float = 0.1,
                 pool: str = 'mean'):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = pool  # 'mean' or 'last'
        self.head = nn.Linear(d_model, n_outputs)

    def forward(self, x):  # x: (batch, time, features)
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        if self.pool == 'mean':
            h = h.mean(dim=1)
        else:
            h = h[:, -1, :]
        out = self.head(h)
        return out


# ---------- PyTorch Dataset for sequences ----------
class SequenceDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, y_seq: np.ndarray):
        self.X = torch.from_numpy(X_seq).float()
        self.y = torch.from_numpy(y_seq).float()
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------- Utility: make sequences ----------
def make_sequences(features: np.ndarray, targets: np.ndarray, time_steps: int = 8):
    Xs, ys = [], []
    for i in range(len(features) - time_steps):
        Xs.append(features[i:i + time_steps, :])
        ys.append(targets[i + time_steps, :])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

# ---------- Main function for portfolio optimization ----------
def main(tickers, all_tickers, start_date, end_date, risk_pref):
    # Initialize services
    macro_fetcher = MacroDataFetcher(FRED_API_KEY)
    alpaca_trading = AlpacaTrading(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY)
    # huggingface_service = HuggingFaceService()

    # Fetch historical market data (daily)
    historical_data = {}
    for ticker in all_tickers:
        data = alpaca_trading.fetch_historical_data(ticker, start_date, end_date)
        if data is not None:
            historical_data[ticker] = data["close"]

    # Combine historical data into a DataFrame
    if not historical_data:
        return None, None, "No historical data available for portfolio optimization."

    historical_data_df = pd.DataFrame(historical_data)

    # === Convert daily prices to biweekly log returns ===
    # Resample to biweekly (using last close of the period)
    biweekly_prices = historical_data_df.resample('W-FRI').last()
    # Compute biweekly log returns
    returns = np.log(biweekly_prices / biweekly_prices.shift(1)).dropna()

    # Fetch macroeconomic data (daily, but most are monthly/quarterly, so resample to monthly)
    inflation_data = macro_fetcher.fetch_indicator("CPIAUCSL", start_date=start_date, end_date=end_date)
    gdp_data = macro_fetcher.fetch_indicator("GDPC1", start_date=start_date, end_date=end_date)
    federal_data = macro_fetcher.fetch_indicator("FEDFUNDS", start_date=start_date, end_date=end_date)
    unemployment_data = macro_fetcher.fetch_indicator("UNRATE", start_date=start_date, end_date=end_date)
    treasury_data = macro_fetcher.fetch_indicator("GS10", start_date=start_date, end_date=end_date)
    macro_data_df = pd.DataFrame({
        "Inflation": inflation_data,
        "GDP": gdp_data,
        "Federal Funds Rate": federal_data,
        "Unemployment Rate": unemployment_data,
        "10-Year Treasury Yield": treasury_data
    }).dropna()

    # === Resample macro data to biweekly (forward fill, then take last value of period) ===
    macro_data_df = macro_data_df.resample('W-FRI').ffill().dropna()

    # Ensure indices are tz-naive and DatetimeIndex
    if not macro_data_df.empty:
        if not isinstance(macro_data_df.index, pd.DatetimeIndex):
            macro_data_df.index = pd.to_datetime(macro_data_df.index)
        if macro_data_df.index.tz is not None:
            macro_data_df.index = macro_data_df.index.tz_localize(None)
    if not isinstance(returns.index, pd.DatetimeIndex):
        returns.index = pd.to_datetime(returns.index)
    if getattr(returns.index, "tz", None) is not None:
        returns.index = returns.index.tz_localize(None)
    if not macro_data_df.empty:
        macro_data_df = macro_data_df.reindex(returns.index, method="ffill").fillna(method="ffill")

    # Scale returns and macro data separately
    returns_scaler = StandardScaler()
    macro_scaler = StandardScaler()
    scaled_returns = pd.DataFrame(
        returns_scaler.fit_transform(returns),
        index=returns.index,
        columns=returns.columns
    )
    scaled_macro = pd.DataFrame(
        macro_scaler.fit_transform(macro_data_df),
        index=macro_data_df.index,
        columns=macro_data_df.columns
    )

    # Combine all data
    combined_data = pd.concat([scaled_returns, scaled_macro], axis=1).dropna()

    # Asset columns for optimization
    asset_columns = list(returns.columns)  # Only the tickers

    target_scaled = scaled_returns[asset_columns].shift(-1)
    aligned = combined_data.join(target_scaled, how='inner', rsuffix='_target').dropna()

    feature_cols = combined_data.columns
    target_cols = asset_columns

    feat_array = aligned[feature_cols].values.astype(np.float32)
    targ_array = aligned[target_cols].values.astype(np.float32)

    # Build sequences for Transformer
    TIME_STEPS = 8
    X_seq, y_seq = make_sequences(feat_array, targ_array, time_steps=TIME_STEPS)

    # Time-based split
    split_idx = int(0.8 * len(X_seq))
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

    # Dataloaders
    train_ds = SequenceDataset(X_train, y_train)
    test_ds = SequenceDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Model
    n_features = X_train.shape[2]
    n_outputs = y_train.shape[1]
    model = TransformerRegressor(
        n_features=n_features,
        n_outputs=n_outputs,
        d_model=128,
        nhead=8,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        pool='mean'
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Early stopping
    best_val_loss = float('inf')
    patience = 10
    stale_epochs = 0
    max_epochs = 100

    # validation split (last 10% of train)
    val_split = max(1, int(0.1 * len(train_ds)))
    train_core = SequenceDataset(X_train[:-val_split], y_train[:-val_split]) if len(train_ds) > 10 else train_ds
    val_core = SequenceDataset(X_train[-val_split:], y_train[-val_split:]) if len(train_ds) > 10 else test_ds

    train_loader = DataLoader(train_core, batch_size=32, shuffle=False)
    val_loader = DataLoader(val_core, batch_size=64, shuffle=False)

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    # Restore best model
    if 'best_state' in locals():
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Evaluate on test set
    model.eval()
    preds_list, truth_list = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds = model(xb).cpu().numpy()
            preds_list.append(preds)
            truth_list.append(yb.numpy())

    y_pred = np.vstack(preds_list)
    y_true = np.vstack(truth_list)

    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred, multioutput='variance_weighted')
    print("Model Evaluation (PyTorch Transformer):")
    print(f"Mean Squared Error: {mse:.6f}")
    print(f"R^2 Score: {r2:.4f}")

    # Predict next step (scaled returns)
    last_window = feat_array[-TIME_STEPS:, :].reshape(1, TIME_STEPS, feat_array.shape[1]).astype(np.float32)
    with torch.no_grad():
        next_scaled_returns = model(torch.from_numpy(last_window).to(device)).cpu().numpy()[0]

    # Inverse transform predicted returns to original scale
    predicted_unscaled = returns_scaler.inverse_transform(next_scaled_returns.reshape(1, -1)).flatten()
    predicted_returns = pd.Series(predicted_unscaled, index=asset_columns)


    returns_for_optimization = returns[tickers]
    predicted_returns_for_optimization = predicted_returns[tickers]

    # Portfolio optimization
    portfolio_optimizer = PortfolioOptimization(returns_for_optimization, predicted_returns_for_optimization)
    optimized_weights = portfolio_optimizer.optimize_portfolio(risk_profile=risk_pref)
    if optimized_weights is None:
        return None, None, "Portfolio optimization failed."

    # Remove negative weights and normalize to sum to 100%
    optimized_weights = [max(0, weight) for weight in optimized_weights]
    total_weight = sum(optimized_weights)
    percentage_weights = {ticker: round((weight / total_weight) * 100, 2) for ticker, weight in zip(asset_columns, optimized_weights)}

    percentage_weights = {ticker: weight for ticker, weight in percentage_weights.items() if weight > 0.00}

    # Calculate Sharpe and Sortino ratios
    risk_free_return = 0.000769
    sharpe_ratio = portfolio_optimizer.calculate_sharpe_ratio(optimized_weights, risk_free_return)
    sortino_ratio = portfolio_optimizer.calculate_sortino_ratio(optimized_weights, risk_free_return)

    print("Sharpe Ratio:", sharpe_ratio)
    print("Sortino Ratio:", sortino_ratio)

    # Interpret portfolio results using HuggingFaceService
    # explanation = huggingface_service.interpret_portfolio_results(
    #     weights=optimized_weights,
    #     tickers=asset_columns,
    #     predicted_returns=predicted_returns
    # )

    return percentage_weights, predicted_returns #, explanation