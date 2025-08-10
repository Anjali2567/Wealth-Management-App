import snscrape.modules.twitter as sntwitter
import pandas as pd

class TwitterAPI:
    def __init__(self):
        """No authentication required for snscrape."""
        pass

    def fetch_tweets(self, query, start_date, end_date):
        """
        Fetch tweets using snscrape within a date range.
        :param query: Search query (e.g., "Microsoft").
        :param start_date: Start date string (YYYY-MM-DD).
        :param end_date: End date string (YYYY-MM-DD).
        :param max_tweets: Maximum number of tweets to fetch.
        :return: DataFrame with columns ['content', 'date'].
        """
        search_query = f'{query} since:{start_date} until:{end_date}'
        tweets = []
        for tweet in sntwitter.TwitterSearchScraper(search_query).get_items():
            tweets.append({
                "content": tweet.content,
                "date": tweet.date.date()
            })
        return pd.DataFrame(tweets)