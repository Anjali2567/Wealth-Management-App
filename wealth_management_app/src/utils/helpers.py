def normalize_data(data):
    """Normalize the input data to a range of 0 to 1."""
    min_val = min(data)
    max_val = max(data)
    return [(x - min_val) / (max_val - min_val) for x in data]

def calculate_performance_metrics(returns):
    """Calculate performance metrics such as mean return and volatility."""
    mean_return = sum(returns) / len(returns)
    volatility = (sum((x - mean_return) ** 2 for x in returns) / len(returns)) ** 0.5
    return mean_return, volatility

def sharpe_ratio(returns, risk_free_rate=0.01):
    """Calculate the Sharpe Ratio for a given set of returns."""
    mean_return, volatility = calculate_performance_metrics(returns)
    return (mean_return - risk_free_rate) / volatility if volatility != 0 else 0