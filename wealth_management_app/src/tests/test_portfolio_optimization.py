import unittest
import pandas as pd
import numpy as np
from src.models.portfolio_optimization import PortfolioOptimization

class TestPortfolioOptimization(unittest.TestCase):

    def setUp(self):
        # Example asset returns (rows: time periods, columns: assets)
        data = {
            "Asset1": [0.01, 0.02, -0.01, 0.03, 0.04],
            "Asset2": [0.02, -0.01, 0.01, 0.03, 0.05],
            "Asset3": [-0.01, 0.01, 0.02, 0.04, 0.03],
        }
        returns = pd.DataFrame(data)
        self.portfolio_optimizer = PortfolioOptimization(returns)

    def test_optimize_portfolio(self):
        # Test portfolio optimization with no target return
        weights = self.portfolio_optimizer.optimize_portfolio()
        self.assertAlmostEqual(sum(weights), 1.0, places=2)
        self.assertTrue(all(0 <= w <= 1 for w in weights), "Weights should be between 0 and 1")

    def test_optimize_portfolio_with_target_return(self):
        # Test portfolio optimization with a target return
        target_return = 0.02
        weights = self.portfolio_optimizer.optimize_portfolio(target_return=target_return)
        self.assertAlmostEqual(sum(weights), 1.0, places=2)
        self.assertAlmostEqual(np.dot(weights, self.portfolio_optimizer.predicted_returns), target_return, places=2)

    def test_calculate_sharpe_ratio(self):
        # Test Sharpe ratio calculation
        risk_free_rate = 0.01
        sharpe_ratio = self.portfolio_optimizer.calculate_sharpe_ratio(risk_free_rate)
        self.assertGreater(sharpe_ratio, 0, "Sharpe Ratio should be greater than 0")

    def test_calculate_sortino_ratio(self):
        # Test Sortino ratio calculation
        risk_free_rate = 0.01
        sortino_ratio = self.portfolio_optimizer.calculate_sortino_ratio(risk_free_rate)
        self.assertGreater(sortino_ratio, 0, "Sortino Ratio should be greater than 0")

    # def test_calculate_max_drawdown(self):
    #     # Test Maximum Drawdown calculation
    #     max_drawdown = self.portfolio_optimizer.calculate_max_drawdown()
    #     self.assertLessEqual(max_drawdown, 0, "Maximum Drawdown should be less than or equal to 0")

if __name__ == '__main__':
    unittest.main()