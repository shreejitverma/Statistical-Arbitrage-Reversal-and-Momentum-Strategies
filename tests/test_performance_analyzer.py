"""
Regression tests for performance metrics and backtest accounting.

Every expected value below is derived by hand from the textbook definition of
the metric (written out in the test), not from the implementation under test.
"""

import logging
import math

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from src.performance_analyzer import PerformanceAnalyzer
from strategy import StatArbitrageStrategy

DAYS = pd.date_range("2024-01-01", periods=6, freq="D")


def test_alpha_is_annualized_jensen_alpha_in_fraction_units():
    """
    Oracle: if strategy = a + b * benchmark exactly, OLS gives beta = b and
    daily intercept = a, so annualized Jensen's alpha (rf = 0) is a * 365.

    Here a = 0.001 (10 bps per day) and b = 0.5, so alpha must be 0.365
    (36.5% per year, as a fraction). The old implementation subtracted an
    arithmetic benchmark mean from a geometric strategy CAGR and returned a
    value that is neither a daily nor an annual intercept.
    """
    benchmark = pd.Series([0.01, -0.02, 0.03, 0.00, -0.01, 0.02], index=DAYS)
    strategy = 0.001 + 0.5 * benchmark

    metrics = PerformanceAnalyzer().calculate_performance_metrics(
        strategy, benchmark, periods_per_year=365
    )

    assert_allclose(metrics["beta"], 0.5, rtol=1e-12)
    assert_allclose(metrics["alpha"], 0.001 * 365, rtol=1e-9)
    assert_allclose(metrics["correlation"], 1.0, rtol=1e-12)


def test_alpha_is_zero_when_strategy_is_pure_leveraged_benchmark():
    """Oracle: strategy = 2 * benchmark has beta 2 and no intercept."""
    benchmark = pd.Series([0.01, -0.02, 0.03, 0.00, -0.01, 0.02], index=DAYS)

    metrics = PerformanceAnalyzer().calculate_performance_metrics(
        2.0 * benchmark, benchmark, periods_per_year=365
    )

    assert_allclose(metrics["beta"], 2.0, rtol=1e-12)
    assert_allclose(metrics["alpha"], 0.0, atol=1e-12)


def test_sharpe_is_annualized_mean_over_annualized_std():
    """
    Oracle: returns 1%, -1%, 2%, 0% have mean 0.005 and sample variance
    (0.005^2 + 0.015^2 + 0.015^2 + 0.005^2) / 3 = 0.0005 / 3, so the
    annualized Sharpe (rf = 0) is 0.005 / sqrt(0.0005 / 3) * sqrt(365).
    """
    returns = pd.Series([0.01, -0.01, 0.02, 0.0], index=DAYS[:4])

    metrics = PerformanceAnalyzer().calculate_performance_metrics(
        returns, periods_per_year=365
    )

    expected = 0.005 / math.sqrt(0.0005 / 3) * math.sqrt(365)
    assert_allclose(metrics["sharpe_ratio"], expected, rtol=1e-12)
    assert_allclose(
        metrics["annualized_volatility"], math.sqrt(0.0005 / 3) * math.sqrt(365), rtol=1e-12
    )


def test_default_annualization_uses_365_days_for_crypto():
    """
    Oracle: 365 calendar days of +0.1% compound to 1.001**365 over one year,
    so the CAGR is 1.001**365 - 1 (about 44.0%). Annualizing with 252
    trading days would report 1.001**252 - 1 (about 28.7%).
    """
    index = pd.date_range("2024-01-01", periods=365, freq="D")
    returns = pd.Series(0.001, index=index)

    metrics = PerformanceAnalyzer().calculate_performance_metrics(returns)

    assert_allclose(metrics["annualized_return"], 1.001**365 - 1, rtol=1e-10)


def test_benchmark_metrics_are_reported_on_the_strategy_window():
    """Benchmark stats must use only dates the strategy traded."""
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    benchmark = pd.Series([0.10, 0.01, -0.01, 0.02], index=index)
    strategy = pd.Series([0.0, 0.01, 0.02], index=index[1:])

    metrics = PerformanceAnalyzer().calculate_performance_metrics(
        strategy, benchmark, periods_per_year=365
    )

    # Benchmark over the strategy window is +1%, -1%, +2%: total 1.01*0.99*1.02 - 1.
    total = 1.01 * 0.99 * 1.02 - 1
    assert_allclose(
        metrics["benchmark_annualized_return"], (1 + total) ** (365 / 3) - 1, rtol=1e-10
    )


def test_calculate_returns_lags_weights_charges_entry_cost_and_drops_warmup():
    """
    Oracle, worked by hand with c = 10 bps per unit of turnover:

    day0: no signal yet (warm-up)          -> no strategy return
    day1: first weights [+0.5, -0.5]       -> no prior position, no return;
          turnover from flat = 1.0
    day2: holds day1 weights, returns [+2%, -1%]
          gross = 0.5 * 0.02 - 0.5 * (-0.01) = 0.015
          cost  = c * 1.0 (entering day1 position)
    day3: holds day2 weights [-0.5, +0.5], returns [+1%, +3%]
          gross = -0.5 * 0.01 + 0.5 * 0.03 = 0.010
          cost  = c * 2.0 (flip from day1 to day2 weights)

    The old implementation booked zero-return days during warm-up and
    charged no cost for opening the first position.
    """
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    weights = pd.DataFrame(
        {
            "A": [np.nan, 0.5, -0.5, -0.5],
            "B": [np.nan, -0.5, 0.5, 0.5],
        },
        index=index,
    )
    daily_returns = pd.DataFrame(
        {
            "A": [0.05, 0.04, 0.02, 0.01],
            "B": [-0.05, 0.03, -0.01, 0.03],
        },
        index=index,
    )
    c = 0.001

    got = PerformanceAnalyzer().calculate_returns(weights, daily_returns, transaction_cost_pct=c)

    expected = pd.Series([0.015 - c * 1.0, 0.010 - c * 2.0], index=index[2:])
    pd.testing.assert_series_equal(got, expected, check_names=False, rtol=1e-12)


def test_calculate_returns_charges_cost_when_asset_enters_universe():
    """
    Oracle: asset B has no signal on day0 (not yet listed) and receives
    weight on day1. All returns are zero, so net return is minus cost:

    day0 book [1.0, flat]: turnover from flat = 1.0
    day1 book [0.5, -0.5]: turnover = |0.5 - 1.0| + |-0.5 - 0| = 1.0

    Each cost is charged on the next day, when that book is held. Ignoring
    B's entry (treating NaN -> -0.5 as no trade) would give 0.5 on day1.
    """
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    weights = pd.DataFrame(
        {"A": [1.0, 0.5, 0.5], "B": [np.nan, -0.5, -0.5]}, index=index
    )
    daily_returns = pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [np.nan, 0.0, 0.0]}, index=index)
    c = 0.001

    got = PerformanceAnalyzer().calculate_returns(weights, daily_returns, transaction_cost_pct=c)

    expected = pd.Series([-c * 1.0, -c * 1.0], index=index[1:])
    pd.testing.assert_series_equal(got, expected, check_names=False, rtol=1e-12)


def test_logged_turnover_averages_held_days_and_counts_the_opening_book(caplog):
    """
    Oracle, by hand with a 2-day window: no book on day0, [+0.5, -0.5] on day1,
    [-0.5, +0.5] on day2 and day3. Books are held one day later, so day2 pays
    1.0 (opening from flat) and day3 pays 2.0 (flip): the average is 1.5.
    """
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    strategy = StatArbitrageStrategy(symbols=["A", "B"], momentum_windows=[2])
    strategy.returns = pd.DataFrame(
        {"A": [0.01, 0.01, -0.05, -0.05], "B": [0.0] * 4}, index=index
    )

    with caplog.at_level(logging.INFO):
        strategy.generate_signals()

    logged = [m for m in caplog.messages if "turnover" in m]
    assert [float(m.rsplit(" ", 1)[1]) for m in logged] == [1.5]


def test_max_drawdown_includes_loss_from_starting_capital():
    """
    Oracle: 1.00 -> 0.50 -> 0.55 falls 50% from the starting capital, and
    1.00 -> 0.80 -> 0.88 falls 20%. Measuring from the first day's closing
    equity would report 0% for both.
    """
    strategy = pd.Series([-0.50, 0.10], index=DAYS[:2])
    benchmark = pd.Series([-0.20, 0.10], index=DAYS[:2])

    metrics = PerformanceAnalyzer().calculate_performance_metrics(strategy, benchmark)

    assert_allclose(metrics["max_drawdown"], -0.50, rtol=1e-12)
    assert_allclose(metrics["benchmark_max_drawdown"], -0.20, rtol=1e-12)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_metrics_reject_non_finite_returns(bad):
    returns = pd.Series([0.01, bad, 0.02], index=DAYS[:3])
    with pytest.raises(ValueError):
        PerformanceAnalyzer().calculate_performance_metrics(returns, periods_per_year=365)
