import pytest
import numpy as np
from core.portfolio_math import (
    calculate_portfolio_return,
    calculate_expected_return,
    calculate_portfolio_risk,
    calculate_sharpe_ratio,
    build_covariance_matrix
)

class TestPortfolioMath:

    def test_portfolio_return(self):
        weights = np.array([0.5, 0.5])
        payoff_matrix = np.array([
            [0.10, 0.20],
            [0.05, 0.15]
        ])

        result = calculate_portfolio_return(weights, payoff_matrix, 0)
        assert abs(result - 0.075) < 1e-6

        result = calculate_portfolio_return(weights, payoff_matrix, 1)
        assert abs(result - 0.175) < 1e-6

    def test_expected_return(self):
        weights = np.array([1.0, 0.0])
        payoff_matrix = np.array([
            [0.10, 0.20, 0.15],
            [0.05, 0.10, 0.08]
        ])
        probabilities = [0.3, 0.4, 0.3]

        expected = 0.3 * 0.10 + 0.4 * 0.20 + 0.3 * 0.15
        result = calculate_expected_return(weights, payoff_matrix, probabilities)
        assert abs(result - 0.155) < 1e-6

    def test_portfolio_risk(self):
        weights = np.array([0.6, 0.4])
        cov_matrix = np.array([
            [0.04, 0.01],
            [0.01, 0.09]
        ])

        result = calculate_portfolio_risk(weights, cov_matrix)
        assert abs(result - 0.1833) < 0.001

    def test_sharpe_ratio(self):
        sharpe = calculate_sharpe_ratio(0.10, 0.15, 0.02)
        assert abs(sharpe - (0.08 / 0.15)) < 1e-6

        sharpe = calculate_sharpe_ratio(0.10, 0.0, 0.02)
        assert sharpe == 0.0

    def test_covariance_matrix(self):
        volatilities = [0.20, 0.10]
        correlation = [[1.0, 0.5], [0.5, 1.0]]

        cov = build_covariance_matrix(volatilities, correlation)

        assert abs(cov[0, 0] - 0.04) < 1e-6
        assert abs(cov[0, 1] - 0.01) < 1e-6
        assert abs(cov[1, 0] - 0.01) < 1e-6
        assert abs(cov[1, 1] - 0.01) < 1e-6