"""Offline check of the scenarios behind the README sensitivity table."""

import pandas as pd
from numpy.testing import assert_allclose

from sensitivity import sensitivity_table


def test_scenarios_apply_cost_and_extra_delay_on_common_dates():
    """
    Oracle, by hand: the book is [+0.5, -0.5] on day0 and [-0.5, +0.5] from day1.
    The delayed scenario has its first book on day1, so every scenario opens
    from flat on day1 (turnover 1.0) and earns day2 and day3 only.

    0.5 * (r_A - r_B) is +2% on day2 and -1% on day3.
    No delay: holds the day1 book on both days, so it earns -2% then +1%.
    Delayed:  holds the day0 book on day2 (+2%), then flips to the day1 book
              (turnover 2.0) and earns +1% on day3.
    """
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    weights = pd.DataFrame(
        {"A": [0.5, -0.5, -0.5, -0.5], "B": [-0.5, 0.5, 0.5, 0.5]}, index=index
    )
    returns = pd.DataFrame({"A": [0.0, 0.02, 0.04, -0.02], "B": [0.0] * 4}, index=index)

    cagr = sensitivity_table(weights, returns)["CAGR"]

    def annualize(growth):
        return growth ** (365 / 2) - 1

    assert_allclose(cagr["0 bps costs"], annualize(0.98 * 1.01))
    assert_allclose(cagr["20 bps costs"], annualize(0.978 * 1.01))
    assert_allclose(
        cagr["5 bps costs, execution delayed one extra day"],
        annualize(1.0195 * 1.009),
    )
