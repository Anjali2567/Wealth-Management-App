import requests

class NewsAPI:
    def __init__(self, api_key):
        """
        Initialize the NewsAPI class.
        :param api_key: Your NewsAPI key.
        """
        self.api_key = api_key

    def fetch_news(self, query, from_date, to_date):
        """
        Fetch news articles from NewsAPI.
        :param query: Search query (e.g., "Microsoft").
        :param from_date: Start date for news articles (YYYY-MM-DD).
        :param to_date: End date for news articles (YYYY-MM-DD).
        :return: List of news headlines.
        """
        if not self.api_key:
            raise ValueError("News API key is not set. Please provide a valid News API key.")

        url = f"https://newsapi.org/v2/everything?q={query}&from={from_date}&to={to_date}&apiKey={self.api_key}"
        response = requests.get(url)
        articles = response.json().get("articles", [])
        return [article["title"] for article in articles]