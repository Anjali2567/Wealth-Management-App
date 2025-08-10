import numpy as np
import pandas as pd

class RiskAnalysis:
    def __init__(self, portfolio_returns):
        """
        Initialize the RiskAnalysis class.
        :param portfolio_returns: A pandas Series of portfolio returns.
        """
        self.portfolio_returns = portfolio_returns

    def assess_risk(self):
        """
        Assess risk by calculating key metrics such as standard deviation and downside deviation.
        :return: A dictionary containing risk metrics.
        """
        risk_metrics = {
            "volatility": self.portfolio_returns.std(),  # Standard deviation of returns
            "downside_deviation": self.portfolio_returns[self.portfolio_returns < 0].std(),  # Downside deviation
        }
        return risk_metrics

    def calculate_var(self, confidence_level=0.95):
        """
        Calculate Value at Risk (VaR) using the historical method.
        :param confidence_level: Confidence level for VaR calculation (default: 95%).
        :return: Value at Risk (VaR).
        """
        sorted_returns = self.portfolio_returns.sort_values()
        index = int((1 - confidence_level) * len(sorted_returns))
        var = abs(sorted_returns.iloc[index])
        return var