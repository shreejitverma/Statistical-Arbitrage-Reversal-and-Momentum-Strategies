"""
Regression tests for look-ahead and silent-failure bugs in data handling.
"""

import numpy as np
import pandas as pd
import pytest
import requests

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


def _kline(open_ms, close_price):
    # Binance kline layout: open_time, o, h, l, c, volume, close_time, ...
    return [open_ms, "1", "1", "1", str(close_price), "10", open_ms + DAY_MS - 1, "0", 0, "0", "0", "0"]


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
