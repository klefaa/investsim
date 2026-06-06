import pytest
import sys
from pathlib import Path
import yaml
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import Asset, Scenario, ScenarioName, Constraints
from core.portfolio_math import build_payoff_matrix, build_covariance_matrix
from core.game_solver import solve_game
from core.optimizer import optimize_max_sharpe


def load_test_configs():
    config_dir = Path(__file__).parent.parent / "config"

    with open(config_dir / "assets.yaml", 'r') as f:
        assets_data = yaml.safe_load(f)

    with open(config_dir / "scenarios.yaml", 'r') as f:
        scenarios_data = yaml.safe_load(f)

    with open(config_dir / "constraints.yaml", 'r') as f:
        constraints_data = yaml.safe_load(f)

    return assets_data, scenarios_data, constraints_data


class TestIntegration:

    def test_full_pipeline_hurwicz(self):
        assets_data, scenarios_data, constraints_data = load_test_configs()

        assets = []
        for asset in assets_data['assets']:
            assets.append(Asset(
                name=asset['name'],
                expected_returns={
                    ScenarioName.OPTIMISTIC: asset['expected_returns']['optimistic'],
                    ScenarioName.BASELINE: asset['expected_returns']['baseline'],
                    ScenarioName.PESSIMISTIC: asset['expected_returns']['pessimistic']
                },
                risk_volatility=asset['risk_volatility']
            ))

        scenario_list = [ScenarioName.OPTIMISTIC, ScenarioName.BASELINE, ScenarioName.PESSIMISTIC]
        payoff_matrix = build_payoff_matrix(assets, scenario_list)

        idx, value, criterion = solve_game(payoff_matrix, 'hurwicz', alpha=0.6)

        assert 0 <= idx < len(assets)
        assert isinstance(value, float)
        assert criterion == 'hurwicz'

    def test_full_pipeline_with_optimization(self):
        assets_data, scenarios_data, constraints_data = load_test_configs()

        assets = []
        for asset in assets_data['assets']:
            assets.append(Asset(
                name=asset['name'],
                expected_returns={
                    ScenarioName.OPTIMISTIC: asset['expected_returns']['optimistic'],
                    ScenarioName.BASELINE: asset['expected_returns']['baseline'],
                    ScenarioName.PESSIMISTIC: asset['expected_returns']['pessimistic']
                },
                risk_volatility=asset['risk_volatility']
            ))

        volatilities = [a.risk_volatility for a in assets]
        corr_matrix = assets_data['correlation_matrix']
        cov_matrix = build_covariance_matrix(volatilities, corr_matrix)

        expected_returns = np.array([
            asset.expected_returns[ScenarioName.BASELINE]
            for asset in assets
        ])

        result = optimize_max_sharpe(
            expected_returns,
            cov_matrix,
            risk_free_rate=assets_data['risk_free_rate']
        )

        assert result.success
        assert len(result.weights) == len(assets)
        assert abs(sum(result.weights) - 1.0) < 1e-6
        assert result.sharpe_ratio > -1  # Reasonable Sharpe value

    def test_config_file_exists(self):
        config_dir = Path(__file__).parent.parent / "config"

        config_files = ['assets.yaml', 'scenarios.yaml', 'constraints.yaml']

        for filename in config_files:
            file_path = config_dir / filename
            assert file_path.exists()

            with open(file_path, 'r') as f:
                data = yaml.safe_load(f)
                assert data is not None

    def test_bayes_with_real_probs(self):
        assets_data, scenarios_data, constraints_data = load_test_configs()

        assets = []
        for asset in assets_data['assets']:
            assets.append(Asset(
                name=asset['name'],
                expected_returns={
                    ScenarioName.OPTIMISTIC: asset['expected_returns']['optimistic'],
                    ScenarioName.BASELINE: asset['expected_returns']['baseline'],
                    ScenarioName.PESSIMISTIC: asset['expected_returns']['pessimistic']
                },
                risk_volatility=asset['risk_volatility']
            ))

        scenario_list = [ScenarioName.OPTIMISTIC, ScenarioName.BASELINE, ScenarioName.PESSIMISTIC]
        payoff_matrix = build_payoff_matrix(assets, scenario_list)

        probs = [
            scenarios_data['bayes_probabilities']['optimistic'],
            scenarios_data['bayes_probabilities']['baseline'],
            scenarios_data['bayes_probabilities']['pessimistic']
        ]

        idx, value, criterion = solve_game(payoff_matrix, 'bayes', probabilities=probs)

        assert 0 <= idx < len(assets)
        assert criterion == 'bayes'