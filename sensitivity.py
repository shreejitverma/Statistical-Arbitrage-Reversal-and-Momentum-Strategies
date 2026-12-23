"""
Cost and execution-delay sensitivity of the 120-day momentum strategy.

Reproduces the README's sensitivity table, average turnover and split by period on
the same pinned dates as main.py. Usage: python sensitivity.py
"""

import pandas as pd

from main import END_DATE, START_DATE
from src.performance_analyzer import PerformanceAnalyzer
from strategy import StatArbitrageStrategy

WINDOW = 120
BASELINE_COST = 0.0005  # 5 bps, as in main.py

# (label, cost per unit of one-way turnover, extra days before a signal trades)
SCENARIOS = [
    ("0 bps costs", 0.0, 0),
    ("5 bps costs (baseline)", BASELINE_COST, 0),
    ("10 bps costs", 0.0010, 0),
    ("20 bps costs", 0.0020, 0),
    ("5 bps costs, execution delayed one extra day", BASELINE_COST, 1),
]


def sensitivity_table(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Return CAGR, Sharpe and maximum drawdown for each scenario."""
    analyzer = PerformanceAnalyzer()
    rows = {}
    for label, cost, extra_delay in SCENARIOS:
        strategy_returns = analyzer.calculate_returns(
            weights.shift(extra_delay), returns, transaction_cost_pct=cost
        )
        metrics = analyzer.calculate_performance_metrics(strategy_returns)
        rows[label] = {
            "CAGR": metrics["annualized_return"],
            "Sharpe": metrics["sharpe_ratio"],
            "Max Drawdown": metrics["max_drawdown"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    strategy = StatArbitrageStrategy(
        start_date=START_DATE, end_date=END_DATE, momentum_windows=[WINDOW]
    )
    strategy.fetch_data()
    strategy.prepare_data()
    weights = strategy.generate_signals()[f"{WINDOW}d"]["portfolio_weights"]

    table = sensitivity_table(weights, strategy.returns)
    print(
        table.to_string(
            formatters={
                "CAGR": "{:.2%}".format,
                "Sharpe": "{:.2f}".format,
                "Max Drawdown": "{:.2%}".format,
            }
        )
    )

    baseline = PerformanceAnalyzer().calculate_returns(
        weights, strategy.returns, transaction_cost_pct=BASELINE_COST
    )
    # Books held on the reported dates are the ones formed one day earlier.
    turnover = weights.fillna(0.0).diff().abs().sum(axis=1).shift(1)
    print(f"Average daily one-way turnover: {turnover.loc[baseline.index].mean():.4f}")
    for period in (baseline.loc[:"2021-12-31"], baseline.loc["2022-01-01":]):
        print(
            f"Baseline total return {period.index[0].date()} to "
            f"{period.index[-1].date()}: {(1 + period).prod() - 1:.1%}"
        )


if __name__ == "__main__":
    main()
