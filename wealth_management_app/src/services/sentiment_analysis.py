from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from .twitter_api import TwitterAPI

class SentimentAnalysis:
    def __init__(self):
        """
        Initialize the SentimentAnalysis class using the FinBERT model for financial sentiment analysis.
        """
        self.tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
        self.model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
        self.twitter_api = TwitterAPI()

    def fetch_twitter_sentiment(self, query, start_date, end_date, max_tweets=100):
        """
        Fetch tweets using TwitterAPI and analyze their sentiment.
        :param query: Search query (e.g., "Microsoft").
        :param start_date: Start date string (YYYY-MM-DD).
        :param end_date: End date string (YYYY-MM-DD).
        :return: DataFrame with columns ['content', 'date', 'sentiment'].
        """
        tweets_df = self.twitter_api.fetch_tweets(query, start_date, end_date)
        if tweets_df.empty:
            tweets_df["sentiment"] = []
            return tweets_df
        tweets_df["sentiment"] = self.analyze_sentiment(tweets_df["content"].tolist())
        return tweets_df

    def analyze_sentiment(self, texts):
        """
        Analyze sentiment for a list of texts using FinBERT.
        :param texts: List of text data (e.g., tweets).
        :return: List of sentiment scores (positive, neutral, negative).
        """
        sentiment_scores = []
        for text in texts:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            positive_score = predictions[0][0].item()
            neutral_score = predictions[0][1].item()
            negative_score = predictions[0][2].item()

            # Assign sentiment score based on the highest probability
            if positive_score > max(neutral_score, negative_score):
                sentiment_scores.append(positive_score)
            elif negative_score > max(positive_score, neutral_score):
                sentiment_scores.append(-negative_score)
            else:
                sentiment_scores.append(0)  # Neutral sentiment
        return sentiment_scores