# import yfinance as yf


# class DataFetcher:
#     def fetch_market_data(self, ticker):
#         """
#         Fetch real-time market data for a given ticker symbol.
#         This method retrieves the latest market data using the yfinance library.
#         """
#         try:
#             stock = yf.Ticker(ticker)
#             print(ticker, stock)
#             market_data = stock.history(period="1d")
#             latest_data = market_data.iloc[-1]
#             return {
#                 "date": latest_data.name.strftime("%Y-%m-%d"),
#                 "open": latest_data["Open"],
#                 "high": latest_data["High"],
#                 "low": latest_data["Low"],
#                 "close": latest_data["Close"],
#                 "volume": latest_data["Volume"],
#             }
#         except Exception as e:
#             print(f"Error fetching market data for {ticker}: {e}")
#             return None

#     def fetch_historical_data(self, ticker, start_date, end_date):
#         """
#         Fetch historical market data for a given ticker symbol
#         between specified start and end dates using the yfinance library.
#         """
#         try:
#             stock = yf.Ticker(ticker)
#             historical_data = stock.history(start=start_date, end=end_date)
#             historical_data.index = historical_data.index.date  # Convert index to just the date
#             return historical_data
#         except Exception as e:
#             print(f"Error fetching historical data for {ticker}: {e}")
#             return None