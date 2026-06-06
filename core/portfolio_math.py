import numpy as np
from typing import List, Dict
from core.models import Asset, ScenarioName


def build_payoff_matrix(
    assets: List[Asset],
    scenarios: List[ScenarioName]
) -> np.ndarray:
    matrix = []
    for asset in assets:
        row = [asset.expected_returns[scenario] for scenario in scenarios]
        matrix.append(row)
    return np.array(matrix)


def calculate_portfolio_return(
    weights: np.ndarray,
    payoff_matrix: np.ndarray,
    scenario_idx: int
) -> float:
    return float(np.dot(weights, payoff_matrix[:, scenario_idx]))


def calculate_expected_return(
    weights: np.ndarray,
    payoff_matrix: np.ndarray,
    probabilities: List[float]
) -> float:
    scenario_returns = [
        calculate_portfolio_return(weights, payoff_matrix, i)
        for i in range(len(probabilities))
    ]
    return float(np.dot(scenario_returns, probabilities))


def calculate_portfolio_risk(
    weights: np.ndarray,
    cov_matrix: np.ndarray
) -> float:
    variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    return float(np.sqrt(max(variance, 0)))


def calculate_sharpe_ratio(
    expected_return: float,
    risk: float,
    risk_free_rate: float
) -> float:
    if risk < 1e-10:
        return 0.0
    return (expected_return - risk_free_rate) / risk


def build_covariance_matrix(
    volatilities: List[float],
    correlation_matrix: List[List[float]]
) -> np.ndarray:
    n = len(volatilities)
    cov = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cov[i, j] = volatilities[i] * volatilities[j] * correlation_matrix[i][j]
    return cov


def scenario_returns_to_vector(
    assets: List[Asset],
    scenario: ScenarioName
) -> np.ndarray:
    return np.array([asset.expected_returns[scenario] for asset in assets])