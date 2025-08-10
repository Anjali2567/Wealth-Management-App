from openai import OpenAI
from openai import AsyncOpenAI

class OpenAIService:
    def __init__(self, api_key):
        """
        Initialize the OpenAIService class.
        :param api_key: Your OpenAI API key.
        """
        client = OpenAI(
            api_key = api_key,  # this is also the default, it can be omitted
        )

    def interpret_portfolio_results(self, weights, tickers, predicted_returns):
        """
        Use ChatGPT to interpret portfolio results.
        :param weights: List of portfolio weights.
        :param tickers: List of asset tickers.
        :param predicted_returns: Predicted returns for the assets.
        :return: Explanation of portfolio results.
        """
        # Prepare the input for ChatGPT
        portfolio_summary = "\n".join(
            [f"{ticker}: {weight:.2f}% (Predicted Return: {predicted_returns[ticker]:.2f})"
             for ticker, weight in zip(tickers, weights)]
        )
        prompt = f"""
        The following is a portfolio optimization result:
        {portfolio_summary}

        Please explain why certain assets might be overweighted or underweighted in the portfolio.
        Provide a human-friendly summary of the optimization results.
        """

        # Call ChatGPT API
        client = AsyncOpenAI()
        completion = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a financial analyst."},
                {"role": "user", "content": prompt}
            ]
        )

        # Extract the response
        explanation = completion["choices"][0]["message"]["content"]
        return explanation