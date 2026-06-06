import pytest
import numpy as np
from core.optimizer import (
    negative_sharpe,
    portfolio_variance,
    optimize_max_sharpe,
    optimize_min_variance
)
from core.portfolio_math import build_covariance_matrix


class TestOptimizer:

    def setup_method(self):
        self.expected_returns = np.array([0.10, 0.06, 0.08])
        self.volatilities = [0.20, 0.10, 0.15]
        self.correlation = [
            [1.0, 0.3, 0.1],
            [0.3, 1.0, 0.2],
            [0.1, 0.2, 1.0]
        ]
        self.cov_matrix = build_covariance_matrix(
            self.volatilities, self.correlation
        )
        self.risk_free_rate = 0.02

    def test_portfolio_variance(self):
        weights = np.array([0.5, 0.3, 0.2])
        var = portfolio_variance(weights, self.cov_matrix)

        assert var >= 0
        assert isinstance(var, float)

    def test_negative_sharpe_function(self):
        weights = np.array([1.0, 0.0, 0.0])
        neg_sharpe = negative_sharpe(
            weights, self.expected_returns, self.cov_matrix, self.risk_free_rate
        )

        assert abs(neg_sharpe + 0.4) < 1e-6

    def test_optimize_max_sharpe(self):
        result = optimize_max_sharpe(
            self.expected_returns,
            self.cov_matrix,
            self.risk_free_rate,
            constraints_min_weight=0.0,
            constraints_max_weight=1.0
        )

        assert result.success
        assert len(result.weights) == 3
        assert abs(sum(result.weights) - 1.0) < 1e-6
        assert all(0 <= w <= 1 for w in result.weights)

    def test_optimize_max_sharpe_with_constraints(self):
        result = optimize_max_sharpe(
            self.expected_returns,
            self.cov_matrix,
            self.risk_free_rate,
            constraints_min_weight=0.2,
            constraints_max_weight=0.6
        )

        assert result.success
        assert all(w >= 0.199 for w in result.weights)  # At least 0.2
        assert all(w <= 0.601 for w in result.weights)  # At most 0.6

    def test_optimize_min_variance(self):
        result = optimize_min_variance(
            self.expected_returns,
            self.cov_matrix,
            target_return=0.07
        )

        assert result.success
        assert len(result.weights) == 3
        assert abs(sum(result.weights) - 1.0) < 1e-6

        assert result.expected_return >= 0.07 - 1e-6

    def test_optimize_min_variance_no_target(self):
        result = optimize_min_variance(
            self.expected_returns,
            self.cov_matrix
        )

        assert result.success
        assert len(result.weights) == 3

    def test_optimization_returns_expected_type(self):
        result = optimize_max_sharpe(
            self.expected_returns,
            self.cov_matrix,
            self.risk_free_rate
        )

        assert hasattr(result, 'success')
        assert hasattr(result, 'weights')
        assert hasattr(result, 'expected_return')
        assert hasattr(result, 'risk')
        assert hasattr(result, 'sharpe_ratio')