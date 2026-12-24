"""
Regression tests for look-ahead and silent-failure bugs in data handling.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import requests

import main
import src.data_fetcher
from src.data_cleaner import DataCleaner
from src.data_fetcher import DataFetcher

DAY_MS = 86_400_000


def test_clean_and_align_does_not_backfill_pre_listing_returns():
    """
    Oracle: asset C lists on day2, so it has no return on day0 or day1.
    Backfilling would copy C's day2 return (+50%) into the past, which is
    look-ahead (and fabricates a tradable history). Those cells must stay NaN.
    """
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    returns = pd.DataFrame(
        {
            "A_Close": [0.01, 0.02, 0.03, 0.04],
            "B_Close": [0.00, -0.01, 0.01, 0.00],
            "C_Close": [np.nan, np.nan, 0.50, 0.10],
        },
        index=index,
    )
    volumes = pd.DataFrame(
        {"A_Vol": [1.0] * 4, "B_Vol": [1.0] * 4, "C_Vol": [np.nan, np.nan, 5.0, 5.0]},
        index=index,
    )

    clean_returns, _ = DataCleaner().clean_and_align(returns, volumes, min_assets=2)

    assert clean_returns["C_Close"].iloc[:2].isna().all()
    assert clean_returns["C_Close"].iloc[2] == 0.50


def test_clean_and_align_does_not_forward_fill_returns():
    """
    Oracle: a missing return is unknown, not a repeat of yesterday's return.
    Forward-filling A's +10% into the gap would double-count a move.
    """
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    returns = pd.DataFrame(
        {"A_Close": [0.10, np.nan, 0.01], "B_Close": [0.0, 0.0, 0.0]}, index=index
    )
    volumes = pd.DataFrame({"A_Vol": [1.0] * 3, "B_Vol": [1.0] * 3}, index=index)

    clean_returns, _ = DataCleaner().clean_and_align(returns, volumes, min_assets=2)

    assert np.isnan(clean_returns.loc[index[1], "A_Close"])


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _kline(open_ms, close_price, step_ms=DAY_MS):
    # Binance kline layout: open_time, o, h, l, c, volume, close_time, ...
    return [open_ms, "1", "1", "1", str(close_price), "10", open_ms + step_ms - 1, "0", 0, "0", "0", "0"]


def test_fetcher_drops_incomplete_candle_and_returns_naive_utc_index(monkeypatch):
    """
    Oracle: a daily candle whose close_time is in the future is still
    forming; its close is a live price, not a daily close, and must not be
    used. Index is tz-naive UTC so it aligns with the cleaned frames.
    """
    now = pd.Timestamp.now(tz="UTC")
    today_open = int(now.normalize().timestamp() * 1000)
    klines = [
        _kline(today_open - 2 * DAY_MS, 100.0),
        _kline(today_open - DAY_MS, 110.0),
        _kline(today_open, 999.0),  # still forming
    ]
    pages = iter([klines, []])  # one page of data, then end of history
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher.session, "get", lambda *a, **k: _FakeResponse(next(pages)))

    returns, _ = fetcher.fetch_cryptocurrency_data(
        ["BTCUSDT"],
        start_date=(now - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
        end_date=(now + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    )

    series = returns["BTCUSDT_Close"]
    assert series.index.tz is None
    assert len(series) == 2
    assert series.iloc[-1] == pytest.approx(0.10)


def test_fetcher_raises_instead_of_returning_partial_history(monkeypatch):
    """A failed API page must not silently truncate a symbol's history."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher.session, "get", lambda *a, **k: _FakeResponse([], status=500))

    with pytest.raises(requests.exceptions.HTTPError):
        fetcher.fetch_cryptocurrency_data(["BTCUSDT"], start_date="2024-01-01", end_date="2024-01-10")


def _exchange_serving(step_ms):
    """Fake klines endpoint: startTime and endTime both include a candle's open time."""

    def get(url, params, timeout):
        first = -(-params["startTime"] // step_ms) * step_ms
        opens = range(first, params["endTime"] + 1, step_ms)[: params["limit"]]
        return _FakeResponse([_kline(ms, 100.0, step_ms) for ms in opens])

    return get


@pytest.mark.parametrize(
    ("interval", "hours", "last_open"),
    [("1d", 24, "2024-01-10 00:00"), ("4h", 4, "2024-01-10 20:00")],
)
def test_end_date_is_inclusive(monkeypatch, interval, hours, last_open):
    """
    Oracle: end_date is the last UTC day in the data, all of it. For daily bars
    that is the candle opened at 00:00 on end_date; for 4h bars it is the one
    opened at 20:00. Nothing from the following day may appear.
    """
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher.session, "get", _exchange_serving(hours * 3_600_000))

    returns, _ = fetcher.fetch_cryptocurrency_data(
        ["BTCUSDT"], start_date="2024-01-01", end_date="2024-01-10", interval=interval
    )

    assert returns["BTCUSDT_Close"].index[-1] == pd.Timestamp(last_open)


@pytest.mark.parametrize("end_date", [None, "2024-01-10"])
def test_symbols_share_one_cutoff_when_the_run_crosses_midnight(monkeypatch, end_date):
    """
    Oracle: the run starts on 2024-01-10 at 23:59:59 UTC, when the last closed
    daily candle is that of 2024-01-09. Midnight passes while the first symbol
    downloads. Both symbols must still end on 2024-01-09; a cutoff taken per
    symbol would give the second one an extra day.
    """
    clock = [datetime(2024, 1, 10, 23, 59, 59, tzinfo=timezone.utc)]
    exchange = _exchange_serving(DAY_MS)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0].astimezone(tz)

    def slow_get(*args, **kwargs):
        clock[0] += timedelta(seconds=2)
        return exchange(*args, **kwargs)

    monkeypatch.setattr(src.data_fetcher, "datetime", Clock)
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher.session, "get", slow_get)

    returns, volumes = fetcher.fetch_cryptocurrency_data(
        ["BTCUSDT", "ETHUSDT"], start_date="2024-01-01", end_date=end_date
    )

    last_days = [series.index[-1] for series in (*returns.values(), *volumes.values())]
    assert last_days == [pd.Timestamp("2024-01-09")] * 4


def test_pinned_run_ends_on_the_last_day_the_readme_reports(monkeypatch):
    """The README figures stop at the 2026-10-08 candle, so main.py must too."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher.session, "get", _exchange_serving(DAY_MS))

    returns, _ = fetcher.fetch_cryptocurrency_data(
        ["BTCUSDT"], start_date=main.START_DATE, end_date=main.END_DATE
    )

    assert returns["BTCUSDT_Close"].index[-1] == pd.Timestamp("2026-10-08")
