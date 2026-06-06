import click
import yaml
import sys
from pathlib import Path
from typing import List, Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.models import Asset, Scenario, ScenarioName, Constraints
from core.portfolio_math import (
    build_payoff_matrix,
    calculate_expected_return,
    calculate_portfolio_risk,
    calculate_sharpe_ratio,
    build_covariance_matrix,
    scenario_returns_to_vector
)
from core.game_solver import solve_game, Criterion
from core.optimizer import optimize_max_sharpe


def load_configs():
    """Load all configuration files"""
    config_dir = Path(__file__).parent.parent / "config"

    with open(config_dir / "assets.yaml", 'r') as f:
        assets_data = yaml.safe_load(f)

    with open(config_dir / "scenarios.yaml", 'r') as f:
        scenarios_data = yaml.safe_load(f)

    with open(config_dir / "constraints.yaml", 'r') as f:
        constraints_data = yaml.safe_load(f)

    # Parse assets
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

    # Parse scenarios
    scenarios = []
    for sc in scenarios_data['scenarios']:
        scenarios.append(Scenario(
            name=ScenarioName(sc['name']),
            probability=sc['probability'],
            description=sc['description']
        ))

    # Parse constraints
    constraints = Constraints(**constraints_data['constraints'])

    # Get probabilities for Bayes
    bayes_probs = [
        scenarios_data['bayes_probabilities']['optimistic'],
        scenarios_data['bayes_probabilities']['baseline'],
        scenarios_data['bayes_probabilities']['pessimistic']
    ]

    # Build correlation and covariance
    corr_matrix = assets_data['correlation_matrix']
    volatilities = [a.risk_volatility for a in assets]
    cov_matrix = build_covariance_matrix(volatilities, corr_matrix)

    risk_free_rate = assets_data['risk_free_rate']

    # ВОЗВРАЩАЕМ В ПРАВИЛЬНОМ ПОРЯДКЕ
    return assets, scenarios, bayes_probs, constraints, cov_matrix, risk_free_rate


def print_results(
        assets: List[Asset],
        weights: List[float],
        expected_return: float,
        risk: float,
        sharpe: float,
        optimal_strategy_idx: int,
        criterion: str,
        alpha: Optional[float]
):
    click.echo("\n" + "=" * 60)
    click.echo("📊 INVESTMENT PORTFOLIO OPTIMIZATION RESULTS")
    click.echo("=" * 60)

    click.echo("\n📈 Portfolio Composition:")
    for i, asset in enumerate(assets):
        weight_pct = weights[i] * 100
        click.echo(f"  {asset.name:12s}: {weight_pct:6.2f}%")

    click.echo(f"\n📊 Performance Metrics:")
    click.echo(f"  Expected Annual Return: {expected_return * 100:6.2f}%")
    click.echo(f"  Portfolio Risk (Std):    {risk * 100:6.2f}%")
    click.echo(f"  Sharpe Ratio:            {sharpe:6.3f}")

    click.echo(f"\n🎮 Game Theory Results:")
    click.echo(f"  Criterion: {criterion}")
    if alpha is not None:
        click.echo(f"  Alpha (Hurwicz): {alpha}")
    click.echo(f"  Optimal Strategy Index: {optimal_strategy_idx}")

    click.echo("\n" + "=" * 60)


@click.command()
@click.option('--criterion', default='hurwicz',
              type=click.Choice(['wald', 'hurwicz', 'bayes', 'savage']),
              help='Decision criterion for game theory')
@click.option('--alpha', default=0.6, type=float,
              help='Optmism coefficient for Hurwicz (0=pessimist, 1=optimist)')
@click.option('--target-return', default=None, type=float,
              help='Target return for optimization (e.g., 0.08 for 8%)')
@click.option('--verbose/--no-verbose', default=True,
              help='Print detailed output')
def main(criterion: str, alpha: float, target_return: Optional[float], verbose: bool):
    try:
        # ИСПРАВЛЕНО: правильный порядок распаковки
        assets, scenarios, bayes_probs, constraints, cov_matrix, risk_free_rate = load_configs()

        if verbose:
            click.echo("\n🚀 InvestSim Starting...")
            click.echo(f"   Loaded {len(assets)} assets, {len(scenarios)} scenarios")

        scenario_list = [s.name for s in scenarios]
        payoff_matrix = build_payoff_matrix(assets, scenario_list)

        if verbose:
            click.echo("\n📊 Payoff Matrix (%):")
            click.echo("   " + "".join(f"{s.value:12s}" for s in scenario_list))
            for i, asset in enumerate(assets):
                row = f"{asset.name:10s}: " + "".join(
                    f"{payoff_matrix[i, j] * 100:11.2f}%" for j in range(len(scenario_list)))
                click.echo(f"   {row}")

        # Solve game
        probs = bayes_probs if criterion == 'bayes' else None
        opt_idx, opt_value, used_criterion = solve_game(
            payoff_matrix,
            criterion,
            alpha=alpha if criterion == 'hurwicz' else None,
            probabilities=probs
        )

        if verbose:
            click.echo(f"\n🎯 Game Theory Solution ({used_criterion}):")
            click.echo(f"   Best strategy index: {opt_idx}")
            click.echo(f"   Criterion value: {opt_value:.4f}")

        # Get expected returns vector for optimization
        # Using baseline scenario for expected returns
        expected_returns_vector = np.array([
            asset.expected_returns[ScenarioName.BASELINE]
            for asset in assets
        ])

        # Override with target return if provided
        if target_return is not None:
            constraints.target_return = target_return

        # Optimize portfolio (max Sharpe)
        opt_result = optimize_max_sharpe(
            expected_returns_vector,
            cov_matrix,
            risk_free_rate=risk_free_rate,
            constraints_min_weight=constraints.min_weight,
            constraints_max_weight=constraints.max_weight
        )

        if not opt_result.success:
            click.echo(f"\n⚠️  Warning: Optimization {opt_result.message}")

        # Calculate portfolio returns for each scenario
        scenario_returns = {}
        for i, scenario in enumerate(scenario_list):
            ret = np.dot(opt_result.weights, payoff_matrix[:, i])
            scenario_returns[scenario.value] = ret

        # Print results
        print_results(
            assets,
            opt_result.weights,
            opt_result.expected_return,
            opt_result.risk,
            opt_result.sharpe_ratio,
            opt_idx,
            used_criterion,
            alpha if criterion == 'hurwicz' else None
        )

        # Print scenario analysis
        click.echo("\n📈 Scenario Analysis:")
        for scenario in scenario_list:
            ret = scenario_returns[scenario.value] * 100
            prob = next(s.probability for s in scenarios if s.name == scenario)
            click.echo(f"  {scenario.value:12s}: {ret:6.2f}% (prob: {prob * 100:.0f}%)")

        click.echo("\n✅ Анализ завершен\n")

    except Exception as e:
        click.echo(f"\n❌ Ошибка: {e}", err=True)
        raise


if __name__ == "__main__":
    main()