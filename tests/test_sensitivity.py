"""Offline check of the scenarios behind the README sensitivity table."""

import pandas as pd
from numpy.testing import assert_allclose

from sensitivity import sensitivity_table


def test_scenarios_apply_cost_and_extra_delay():
    """
    Oracle, by hand: the book is flat-to-[+0.5, -0.5] on day0 (turnover 1.0)
    and never changes, so only the first held day pays a cost.

    Per-day gross return is 0.5 * (r_A - r_B): day1 = 1%, day2 = 2%, day3 = -1%.
    No delay holds day1..day3; one extra day of delay holds day2..day3.
    """
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    weights = pd.DataFrame({"A": [0.5] * 4, "B": [-0.5] * 4}, index=index)
    returns = pd.DataFrame({"A": [0.0, 0.02, 0.04, -0.02], "B": [0.0] * 4}, index=index)

    cagr = sensitivity_table(weights, returns)["CAGR"]

    def annualize(growth, days):
        return growth ** (365 / days) - 1

    assert_allclose(cagr["0 bps costs"], annualize(1.01 * 1.02 * 0.99, 3))
    assert_allclose(cagr["20 bps costs"], annualize(1.008 * 1.02 * 0.99, 3))
    assert_allclose(
        cagr["5 bps costs, execution delayed one extra day"],
        annualize(1.0195 * 0.99, 2),
    )
