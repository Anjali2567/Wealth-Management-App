import requests

class RedditAPI:
    def fetch_reddit_posts(self, query, subreddit, from_date, to_date):
        """
        Fetch Reddit posts using Pushshift API.
        :param query: Search query (e.g., "Microsoft").
        :param subreddit: Subreddit to search in (e.g., "stocks").
        :param from_date: Start date for posts (UNIX timestamp).
        :param to_date: End date for posts (UNIX timestamp).
        :return: List of Reddit post titles.
        """
        url = f"https://api.pushshift.io/reddit/search/submission/?q={query}&subreddit={subreddit}&size=10"
        response = requests.get(url)
        posts = response.json().get("data", [])
        print (posts)
        return [post["title"] for post in posts]