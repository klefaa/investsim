import numpy as np
from typing import Tuple, Optional, List, Dict
from enum import Enum


class Criterion(str, Enum):
    WALD = "wald"  # максимин (пессимист)
    HURWICZ = "hurwicz"  # взвешенный оптимизм-пессимизм
    BAYES = "bayes"  # с вероятностями сценариев
    SAVAGE = "savage"  # минимакс сожаления


def apply_wald_criterion(payoff_matrix: np.ndarray) -> Tuple[int, float]:
    min_payoffs = np.min(payoff_matrix, axis=1)
    best_idx = int(np.argmax(min_payoffs))
    return best_idx, float(min_payoffs[best_idx])


def apply_hurwicz_criterion(
        payoff_matrix: np.ndarray,
        alpha: float = 0.5
) -> Tuple[int, float]:
    if not 0 <= alpha <= 1:
        raise ValueError(f"Alpha must be in [0,1], got {alpha}")

    max_payoffs = np.max(payoff_matrix, axis=1)
    min_payoffs = np.min(payoff_matrix, axis=1)

    hurwicz_values = alpha * max_payoffs + (1 - alpha) * min_payoffs
    best_idx = int(np.argmax(hurwicz_values))
    return best_idx, float(hurwicz_values[best_idx])


def apply_bayes_criterion(
        payoff_matrix: np.ndarray,
        probabilities: List[float]
) -> Tuple[int, float]:
    if abs(sum(probabilities) - 1.0) > 1e-6:
        raise ValueError(f"Probabilities must sum to 1, got {sum(probabilities)}")

    expected_values = np.dot(payoff_matrix, probabilities)
    best_idx = int(np.argmax(expected_values))
    return best_idx, float(expected_values[best_idx])


def apply_savage_criterion(payoff_matrix: np.ndarray) -> Tuple[int, float]:
    best_per_scenario = np.max(payoff_matrix, axis=0)
    regret_matrix = best_per_scenario - payoff_matrix
    max_regret = np.max(regret_matrix, axis=1)
    best_idx = int(np.argmin(max_regret))
    return best_idx, float(max_regret[best_idx])


def solve_game(
        payoff_matrix: np.ndarray,
        criterion: str,
        alpha: Optional[float] = None,
        probabilities: Optional[List[float]] = None
) -> Tuple[int, float, str]:
    if criterion == Criterion.WALD:
        idx, val = apply_wald_criterion(payoff_matrix)
    elif criterion == Criterion.HURWICZ:
        if alpha is None:
            alpha = 0.5
        idx, val = apply_hurwicz_criterion(payoff_matrix, alpha)
    elif criterion == Criterion.BAYES:
        if probabilities is None:
            n_scenarios = payoff_matrix.shape[1]
            probabilities = [1.0 / n_scenarios] * n_scenarios
        idx, val = apply_bayes_criterion(payoff_matrix, probabilities)
    elif criterion == Criterion.SAVAGE:
        idx, val = apply_savage_criterion(payoff_matrix)
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    return idx, val, criterion