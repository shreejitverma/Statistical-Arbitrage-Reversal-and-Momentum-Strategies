"""Offline checks that universe_test.py picks its universes without hindsight."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import universe_test
from src.data_fetcher import DataFetcher
from src.signal_generator import SignalGenerator


@pytest.fixture
def market():
    """400 days of 12 pairs whose volume ranking keeps changing, with late
    listings, a halt and a gap."""
    rng = np.random.default_rng(1234)
    days = pd.date_range("2020-09-02", periods=400, freq="D")
    pairs = [f"P{i}USDT" for i in range(12)]
    volumes = pd.DataFrame(
        np.exp(rng.normal(0, 0.3, (400, 12)).cumsum(axis=0)), index=days, columns=pairs
    )
    returns = pd.DataFrame(rng.normal(0, 0.05, (400, 12)), index=days, columns=pairs)
    missing = np.zeros((400, 12), dtype=bool)
    missing[:100, 0] = True  # lists late
    missing[:215, 1] = True  # lists later still
    missing[250:, 2] = True  # halted for good
    missing[150:155, 3] = True  # trading gap
    return returns.mask(missing), volumes.mask(missing)


@pytest.mark.parametrize("history", [None, 120])
def test_monthly_universe_does_not_change_when_later_data_is_removed(market, history):
    """
    Oracle: what could be known on a day is fixed on that day. Cutting the data
    after any day must leave the universe on that day, and before it, as it was.
    """
    returns, volumes = market
    full = universe_test.monthly_universe(returns, volumes, 4, history)
    assert full.drop_duplicates().shape[0] > 5  # the ranking really does move

    for end in range(1, len(full) + 1):
        cut = universe_test.monthly_universe(
            returns.iloc[:end], volumes.iloc[:end], 4, history
        )
        pd.testing.assert_frame_equal(cut, full.iloc[:end])


def test_fixed_universe_does_not_change_when_later_data_is_removed(market):
    returns, volumes = market
    as_of = returns.index[119]

    full = universe_test.rank_by_volume_until(returns, volumes, as_of)
    cut = universe_test.rank_by_volume_until(
        returns.loc[:as_of], volumes.loc[:as_of], as_of
    )

    assert list(cut) == list(full)
    assert "P0USDT" not in full  # listed on day 100, so no full history


def test_monthly_universe_is_chosen_on_the_first_and_held():
    """
    Oracle, by hand: A trades 10 a day and B trades 1, until B jumps to 1000 on
    2024-02-02. The 1 February choice cannot know that, so A stays through
    February and B replaces it on 1 March. C trades most of all but misses
    2024-01-20, inside the 30 days before 1 February, and lists for good only
    after that, so it first qualifies on 1 March and takes the place then.
    """
    days = pd.date_range("2024-01-01", "2024-03-05", freq="D")
    volumes = pd.DataFrame({"A": 10.0, "B": 1.0}, index=days)
    volumes.loc["2024-02-02":, "B"] = 1000.0
    returns = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])

    chosen = universe_test.monthly_universe(returns[["A", "B"]], volumes, 1)
    assert not chosen.loc[:"2024-01-31"].any(axis=None)  # no 30 days on 1 January
    assert chosen.loc["2024-02-01":"2024-02-29", "A"].all()
    assert chosen.loc["2024-03-01":, "B"].all()
    assert (chosen.sum(axis=1) <= 1).all()

    volumes["C"] = 5000.0
    volumes.loc["2024-01-20", "C"] = np.nan
    chosen = universe_test.monthly_universe(returns, volumes, 1)
    assert chosen.loc["2024-02-01":"2024-02-29", "A"].all()
    assert chosen.loc["2024-03-01":, "C"].all()


def test_history_rule_waits_for_an_unbroken_window(market):
    """
    Oracle: P1 lists on day 215 (2021-04-05), so its 120th return is on day 334
    (2021-08-02) and the first choice that may include it is 1 September.
    """
    returns, volumes = market
    everyone = len(volumes.columns)

    chosen = universe_test.monthly_universe(returns, volumes, everyone, history=120)

    assert chosen["P1USDT"].idxmax() == pd.Timestamp("2021-09-01")
    # The gap on days 150 to 154 also costs P3 its place until it is 120 days old.
    assert not chosen.loc["2021-03-01":"2021-05-31", "P3USDT"].any()


@pytest.mark.parametrize(
    ("pair", "expected"),
    [
        ("BTCUSDT", True),
        ("JUPUSDT", True),
        ("SYRUPUSDT", True),
        ("SHIBUSDT", True),
        ("BNBUSDT", True),
        ("BTCUPUSDT", False),
        ("ETHDOWNUSDT", False),
        ("XRPBULLUSDT", False),
        ("BEARUSDT", False),
        ("USDCUSDT", False),
        ("EURUSDT", False),
        ("PAXGUSDT", False),
        ("WBTCUSDT", False),
        ("NVDABUSDT", False),
    ],
)
def test_is_coin(pair, expected):
    assert universe_test.is_coin(pair) is expected


def test_eligible_mask_limits_ranking_but_keeps_earlier_returns():
    """
    Oracle, by hand, 2-day window: C is the best performer but is eligible only
    on the last day. Until then A and B are ranked alone, +0.5 against -0.5. On
    the last day C is ranked at once, on returns from before it was eligible:
    demeaned ranks 0, -1, +1 scaled to a gross exposure of 1.
    """
    days = pd.date_range("2024-01-01", periods=4, freq="D")
    returns = pd.DataFrame({"A": 0.02, "B": 0.01, "C": 0.03}, index=days)
    eligible = pd.DataFrame(True, index=days, columns=returns.columns)
    eligible.loc[days[:3], "C"] = False

    weights = SignalGenerator().generate_momentum_signals(returns, [2], eligible)["2d"][
        "portfolio_weights"
    ]

    assert weights.iloc[0].isna().all()
    assert weights["C"].iloc[:3].isna().all()
    assert_allclose(weights[["A", "B"]].iloc[1:3], [[0.5, -0.5]] * 2)
    assert_allclose(weights.iloc[3], [0.0, -0.5, 0.5])


def test_fetch_market_does_not_bridge_a_trading_gap(monkeypatch):
    """
    Oracle: X stops at 1.0 on day 1 and returns on day 4 at 100.0 as another
    coin. No holder earned +9900%, so day 4 has no return; day 5 earns 10%.
    """
    days = pd.date_range("2024-01-01", periods=5, freq="D")
    candles = {
        "XUSDT": pd.DataFrame(
            {
                "close": [1.0, 1.0, 100.0, 110.0],
                "volume": 1.0,
                "quote_asset_volume": 7.0,
            },
            index=days[[0, 1, 3, 4]],
        ),
        "EMPTYUSDT": pd.DataFrame(columns=["close", "volume", "quote_asset_volume"]),
    }
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher, "fetch_candles", lambda pair, start, end, now: candles[pair]
    )

    returns, volumes = universe_test.fetch_market(
        fetcher, list(candles), "2024-01-01", "2024-01-05"
    )

    assert list(returns.columns) == list(volumes.columns) == ["XUSDT"]
    assert returns.index.equals(days[1:]) and volumes.index.equals(days[1:])
    assert_allclose(returns["XUSDT"], [0.0, np.nan, np.nan, 0.1])
    assert_allclose(volumes["XUSDT"], [7.0, np.nan, 7.0, 7.0])


@pytest.mark.parametrize("autocorrelation", [0.0, 0.5])
def test_bootstrap_interval_matches_the_large_sample_error(autocorrelation):
    """
    Oracle: for a small daily Sharpe ratio, the large-sample 95% interval is the
    estimate +/- 1.96 * sqrt(365 / n), widened by sqrt((1 + p) / (1 - p)) when
    returns follow an AR(1) process with autocorrelation p. Each end must agree
    within 10% of that half-width. Independent returns reject wrong percentiles
    or annualization; autocorrelated ones reject blocks too short to keep
    neighbouring days together, such as single days.
    """
    n = 20_000
    shocks = np.random.default_rng(7).normal(0, 0.01, n)
    values = np.empty(n)
    values[0] = shocks[0]
    for day in range(1, n):
        values[day] = autocorrelation * values[day - 1] + shocks[day]
    sharpe = values.mean() / values.std(ddof=1) * np.sqrt(365)
    inflation = np.sqrt((1 + autocorrelation) / (1 - autocorrelation))
    half_width = 1.96 * np.sqrt(365 / n) * inflation

    interval = universe_test.bootstrap_interval(pd.Series(values))

    assert_allclose(
        interval,
        [sharpe - half_width, sharpe + half_width],
        rtol=0,
        atol=0.1 * half_width,
    )


def test_random_draws_and_interval_repeat_with_the_same_seed(market):
    returns = pd.concat([market[0].iloc[:, 4:]] * 2, axis=1)
    returns.columns = [f"P{i}USDT" for i in range(16)]

    first = universe_test.random_draw_sharpes(returns, returns.columns, draws=3)
    assert_allclose(
        first, universe_test.random_draw_sharpes(returns, returns.columns, draws=3)
    )
    assert len(set(first)) == 3

    daily = universe_test.momentum_returns(returns)
    low, high = universe_test.bootstrap_interval(daily)
    assert (low, high) == universe_test.bootstrap_interval(daily)
    assert low < universe_test.annualized_sharpe(daily.to_numpy()) < high
