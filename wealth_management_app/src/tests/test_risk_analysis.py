import unittest
import pandas as pd
from src.models.risk_analysis import RiskAnalysis

class TestRiskAnalysis(unittest.TestCase):

    def setUp(self):
        # Example portfolio returns
        data = [0.01, 0.02, -0.01, 0.03, -0.02, 0.04, -0.03]
        self.portfolio_returns = pd.Series(data)
        self.risk_analysis = RiskAnalysis(self.portfolio_returns)

    def test_assess_risk(self):
        # Test risk assessment metrics
        risk_metrics = self.risk_analysis.assess_risk()
        self.assertIn("volatility", risk_metrics, "Volatility should be a key metric.")
        self.assertIn("downside_deviation", risk_metrics, "Downside deviation should be a key metric.")
        self.assertGreater(risk_metrics["volatility"], 0, "Volatility should be greater than 0.")
        self.assertGreater(risk_metrics["downside_deviation"], 0, "Downside deviation should be greater than 0.")

    def test_calculate_var(self):
        # Test Value at Risk (VaR) calculation
        confidence_level = 0.95
        var = self.risk_analysis.calculate_var(confidence_level)
        self.assertGreaterEqual(var, 0, "VaR should be a non-negative value.")
        self.assertIsInstance(var, float, "VaR should be a float.")

if __name__ == '__main__':
    unittest.main()