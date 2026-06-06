import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint
from typing import List, Optional, Tuple
from core.models import OptimizationResult


def negative_sharpe(
        weights: np.ndarray,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        risk_free_rate: float
) -> float:
    port_return = np.dot(weights, expected_returns)
    port_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    if port_risk < 1e-10:
        return 0.0

    sharpe = (port_return - risk_free_rate) / port_risk
    return -sharpe  # negative because we minimize


def portfolio_variance(
        weights: np.ndarray,
        cov_matrix: np.ndarray
) -> float:
    return np.dot(weights.T, np.dot(cov_matrix, weights))


def optimize_max_sharpe(
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        risk_free_rate: float = 0.02,
        constraints_min_weight: float = 0.0,
        constraints_max_weight: float = 1.0
) -> OptimizationResult:
    n_assets = len(expected_returns)

    x0 = np.ones(n_assets) / n_assets

    bounds = Bounds(
        [constraints_min_weight] * n_assets,
        [constraints_max_weight] * n_assets
    )

    linear_constraint = LinearConstraint(
        np.ones(n_assets),
        lb=1.0,
        ub=1.0
    )

    result = minimize(
        negative_sharpe,
        x0,
        args=(expected_returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=[linear_constraint],
        options={'maxiter': 1000, 'ftol': 1e-9}
    )

    if result.success:
        weights = result.x
        port_return = np.dot(weights, expected_returns)
        port_risk = np.sqrt(portfolio_variance(weights, cov_matrix))
        sharpe = (port_return - risk_free_rate) / port_risk if port_risk > 0 else 0

        return OptimizationResult(
            success=True,
            weights=weights.tolist(),
            expected_return=float(port_return),
            risk=float(port_risk),
            sharpe_ratio=float(sharpe),
            message="Optimization successful"
        )
    else:
        return OptimizationResult(
            success=False,
            weights=[1.0 / n_assets] * n_assets,
            expected_return=float(np.mean(expected_returns)),
            risk=float(np.sqrt(np.mean(np.diag(cov_matrix)))),
            sharpe_ratio=0.0,
            message=result.message
        )


def optimize_min_variance(
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        target_return: Optional[float] = None,
        constraints_min_weight: float = 0.0,
        constraints_max_weight: float = 1.0
) -> OptimizationResult:
    n_assets = len(expected_returns)

    x0 = np.ones(n_assets) / n_assets

    bounds = Bounds(
        [constraints_min_weight] * n_assets,
        [constraints_max_weight] * n_assets
    )

    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}  # sum = 1
    ]

    if target_return is not None:
        constraints.append({
            'type': 'ineq',
            'fun': lambda w: np.dot(w, expected_returns) - target_return
        })

    result = minimize(
        lambda w: portfolio_variance(w, cov_matrix),
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )

    if result.success:
        weights = result.x
        port_return = np.dot(weights, expected_returns)
        port_risk = np.sqrt(portfolio_variance(weights, cov_matrix))

        return OptimizationResult(
            success=True,
            weights=weights.tolist(),
            expected_return=float(port_return),
            risk=float(port_risk),
            sharpe_ratio=0.0,  # Not calculated for min variance
            message="Optimization successful"
        )
    else:
        return OptimizationResult(
            success=False,
            weights=[1.0 / n_assets] * n_assets,
            expected_return=float(np.mean(expected_returns)),
            risk=float(np.sqrt(np.mean(np.diag(cov_matrix)))),
            sharpe_ratio=0.0,
            message=result.message
        )