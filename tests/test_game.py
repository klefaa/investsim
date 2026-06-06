import pytest
import numpy as np
from core.game_solver import (
    apply_wald_criterion,
    apply_hurwicz_criterion,
    apply_bayes_criterion,
    apply_savage_criterion,
    solve_game,
    Criterion
)

class TestGameSolver:
    PAYOFF_MATRIX = np.array([
        [0.25, 0.05, -0.15],  # Strategy A: Stocks-heavy
        [0.08, 0.06, 0.04],   # Strategy B: Bonds-heavy
        [0.12, 0.10, 0.20]    # Strategy C: Gold-heavy
    ])

    def test_wald_criterion(self):
        idx, value = apply_wald_criterion(self.PAYOFF_MATRIX)
        assert idx == 2  # Gold strategy
        assert value == 0.10

    def test_hurwicz_optimist(self):
        idx, value = apply_hurwicz_criterion(self.PAYOFF_MATRIX, alpha=1.0)
        assert idx == 0
        assert value == 0.25

    def test_hurwicz_pessimist(self):
        idx, value = apply_hurwicz_criterion(self.PAYOFF_MATRIX, alpha=0.0)
        assert idx == 2
        assert value == 0.10

    def test_hurwicz_neutral(self):
        idx, value = apply_hurwicz_criterion(self.PAYOFF_MATRIX, alpha=0.5)
        assert idx == 2
        assert abs(value - 0.16) < 0.01

    def test_hurwicz_invalid_alpha(self):
        with pytest.raises(ValueError):
            apply_hurwicz_criterion(self.PAYOFF_MATRIX, alpha=1.5)

    def test_bayes_criterion(self):
        probs = [0.3, 0.5, 0.2]  # optimistic, baseline, pessimistic
        idx, value = apply_bayes_criterion(self.PAYOFF_MATRIX, probs)
        assert idx == 2
        assert abs(value - 0.126) < 1e-6

    def test_bayes_invalid_probabilities(self):
        with pytest.raises(ValueError):
            apply_bayes_criterion(self.PAYOFF_MATRIX, [0.3, 0.3, 0.3])

    def test_savage_criterion(self):
        idx, value = apply_savage_criterion(self.PAYOFF_MATRIX)
        assert idx == 2
        assert abs(value - 0.13) < 0.01

    def test_solve_game_hurwicz(self):
        idx, val, criterion = solve_game(
            self.PAYOFF_MATRIX,
            Criterion.HURWICZ,
            alpha=0.7
        )
        assert criterion == Criterion.HURWICZ
        assert 0 <= idx < self.PAYOFF_MATRIX.shape[0]

    def test_edge_case_single_asset(self):
        single_asset = np.array([[0.10, 0.05, 0.08]])

        idx, val = apply_wald_criterion(single_asset)
        assert idx == 0
        assert val == 0.05

        idx, val = apply_savage_criterion(single_asset)
        assert idx == 0