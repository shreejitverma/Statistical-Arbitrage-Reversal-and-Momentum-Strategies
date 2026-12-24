"""
Does the 120-day momentum result survive a universe chosen without hindsight?

Reruns the main.py strategy on universes picked from Binance volume known at the
time, and on random draws of coins, over the same pinned dates. Reproduces the
README's coin-selection table. Downloads every USDT pair Binance still lists,
which takes a minute or two. Usage: python universe_test.py
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from main import END_DATE, START_DATE
from src.data_fetcher import DataFetcher
from src.performance_analyzer import PerformanceAnalyzer
from src.signal_generator import SignalGenerator
from strategy import StatArbitrageStrategy

WINDOW = 120  # momentum window, in days
COST = 0.0005  # 5 bps per unit of turnover, as in main.py
PERIODS_PER_YEAR = 365
VOLUME_WINDOW = 30  # days of volume behind each monthly ranking
SIZES = (12, 20, 30)
SEED = 20261223
DRAWS = 4000  # random universes
DRAW_SIZE = 12
DRAW_POOL = 40  # drawn from this many most-traded pairs of late 2020
BOOTSTRAP_SAMPLES = 4000
BLOCK_DAYS = 20
DOWNLOAD_THREADS = 8

# Pairs that are not a bet on a coin of their own. The filter uses names only: a
# filter on price behaviour over the whole sample would itself be hindsight.
NOT_A_COIN = frozenset(
    # Dollar stablecoins
    "USDC BUSD TUSD USDP PAX DAI FDUSD UST USTC SUSD USDS USDSOLD USD1 XUSD USDE "
    "BFUSD RLUSD RWUSD U "
    # Other currencies, and gold
    "EUR AEUR EURI GBP AUD TRY BRL RUB UAH NGN BIDR IDRT BVND BKRW KGST PAXG XAUT "
    # Wrapped or staked copies of a coin that is listed itself
    "WBTC WBETH BETH BNSOL".split()
)
# Leveraged tokens (BTCUP, ETHBEAR) and tokenized stocks (NVDAB, listed from June
# 2026), except the coins whose own ticker ends the same way.
DERIVED_SUFFIX = re.compile(r"(UP|DOWN|BULL|BEAR|B)$")
COINS_WITH_DERIVED_SUFFIX = frozenset(
    "JUP SYRUP AMB ARB BB BNB CKB DGB MOB PHB SHIB TRB VIB YB".split()
)


def is_coin(pair: str) -> bool:
    """Return whether a USDT pair trades a coin, judging by its name alone."""
    base = pair.removesuffix("USDT")
    if base in COINS_WITH_DERIVED_SUFFIX:
        return True
    return base not in NOT_A_COIN and not DERIVED_SUFFIX.search(base)


def fetch_market(
    fetcher: DataFetcher, pairs: List[str], start_date: str, end_date: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (daily returns, daily USDT volume) with one column per pair with data.

    Both are on an unbroken daily calendar, so a day without a candle is NaN and
    so is the return after it. LUNAUSDT needs this: it stopped in May 2022 and
    came back 18 days later as a different coin under the same symbol.
    """
    # Eight threads reuse connections and stay under the request limit; if it is
    # reached anyway, wait as the server asks instead of failing.
    fetcher.session.mount(
        "https://",
        HTTPAdapter(
            pool_maxsize=DOWNLOAD_THREADS,
            max_retries=Retry(total=5, status_forcelist=[429], backoff_factor=1),
        ),
    )
    now = datetime.now(timezone.utc)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as executor:
        frames = executor.map(
            lambda pair: fetcher.fetch_candles(pair, start_date, end_date, now), pairs
        )
        candles = {pair: frame for pair, frame in zip(pairs, frames) if not frame.empty}

    days = pd.date_range(start_date, end_date, freq="D")
    closes = pd.DataFrame({p: c["close"] for p, c in candles.items()}).reindex(days)
    volumes = pd.DataFrame(
        {p: c["quote_asset_volume"] for p, c in candles.items()}
    ).reindex(days)
    # The first day has no return, so drop it from both.
    return closes.pct_change(fill_method=None).iloc[1:], volumes.iloc[1:]


def monthly_universe(
    returns: pd.DataFrame,
    volumes: pd.DataFrame,
    size: int,
    history: Optional[int] = None,
) -> pd.DataFrame:
    """
    Mark the `size` most traded pairs, chosen on the first of each month.

    The ranking uses average USDT volume over the 30 days up to and including
    the first of the month, and the choice holds until the next one. A pair
    needs all 30 days. With `history`, it also needs an unbroken return on each
    of the last `history` days, or on every day so far while the data is shorter.

    Returns:
        Boolean DataFrame shaped like volumes. Each row depends only on that
        day and earlier ones.
    """
    trailing = volumes.rolling(VOLUME_WINDOW).mean()
    if history is not None:
        unbroken = returns.notna().rolling(history, min_periods=1).min() == 1
        trailing = trailing.where(unbroken)
    choices = trailing[trailing.index.is_month_start]
    chosen = choices.rank(axis=1, ascending=False, method="first") <= size
    return chosen.reindex(volumes.index, method="ffill", fill_value=False)


def rank_by_volume_until(
    returns: pd.DataFrame, volumes: pd.DataFrame, as_of: pd.Timestamp
) -> pd.Index:
    """
    Return pairs by average USDT volume from the first day to `as_of`, largest first.

    Only pairs with a return on every one of those days are ranked.
    """
    complete = returns.loc[:as_of].notna().all()
    average = volumes.loc[:as_of, complete].mean()
    return average.sort_values(ascending=False, kind="stable").index


def momentum_returns(
    returns: pd.DataFrame, eligible: Optional[pd.DataFrame] = None
) -> pd.Series:
    """Run the main.py strategy, net of costs, ranking only eligible pairs."""
    signals = SignalGenerator().generate_momentum_signals(
        returns, windows=[WINDOW], eligible=eligible
    )
    return PerformanceAnalyzer().calculate_returns(
        signals[f"{WINDOW}d"]["portfolio_weights"], returns, transaction_cost_pct=COST
    )


def annualized_sharpe(daily: np.ndarray) -> float:
    return daily.mean() / daily.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)


def bootstrap_interval(daily: pd.Series, seed: int = SEED) -> Tuple[float, float]:
    """Return the 95% interval of the Sharpe ratio from a circular block bootstrap."""
    values = daily.to_numpy()
    n = len(values)
    rng = np.random.default_rng(seed)
    offsets = np.arange(BLOCK_DAYS)
    sharpes = []
    for _ in range(BOOTSTRAP_SAMPLES):
        starts = rng.integers(n, size=-(-n // BLOCK_DAYS))
        days = (starts[:, None] + offsets).ravel()[:n] % n
        sharpes.append(annualized_sharpe(values[days]))
    low, high = np.percentile(sharpes, [2.5, 97.5])
    return low, high


def summarize(daily: pd.Series) -> Dict[str, float]:
    metrics = PerformanceAnalyzer().calculate_performance_metrics(
        daily, periods_per_year=PERIODS_PER_YEAR
    )
    low, high = bootstrap_interval(daily)
    return {
        "Sharpe": metrics["sharpe_ratio"],
        "CAGR": metrics["annualized_return"],
        "Max Drawdown": metrics["max_drawdown"],
        "t-stat": metrics["sharpe_ratio"] * np.sqrt(len(daily) / PERIODS_PER_YEAR),
        "95% low": low,
        "95% high": high,
    }


def random_draw_sharpes(
    returns: pd.DataFrame, pool: pd.Index, draws: int = DRAWS, seed: int = SEED
) -> np.ndarray:
    """Return the strategy's Sharpe ratio on each random universe drawn from pool."""
    rng = np.random.default_rng(seed)
    return np.array(
        [
            annualized_sharpe(
                momentum_returns(
                    returns[rng.choice(pool, DRAW_SIZE, replace=False)]
                ).to_numpy()
            )
            for _ in range(draws)
        ]
    )


def main() -> None:
    logging.getLogger("src.signal_generator").setLevel(logging.WARNING)

    fetcher = DataFetcher()
    statuses = fetcher.list_pairs("USDT")
    coins = sorted(filter(is_coin, statuses))
    returns, volumes = fetch_market(fetcher, coins, START_DATE, END_DATE)
    halted = sum(statuses[pair] != "TRADING" for pair in returns)
    print(
        f"{len(statuses)} USDT pairs listed; {returns.shape[1]} coins with data, "
        f"{halted} of them no longer trading"
    )

    study = StatArbitrageStrategy().symbols
    first_signal = returns.index[WINDOW - 1]
    by_2020_volume = rank_by_volume_until(returns, volumes, first_signal)

    results = {"Study's 12 coins, picked in 2025": momentum_returns(returns[study])}
    for size in SIZES:
        for history, label in ((None, "any history"), (WINDOW, f"{WINDOW}d history")):
            universe = monthly_universe(returns, volumes, size, history)
            results[f"Top {size}, monthly, {label}"] = momentum_returns(
                returns, universe
            )
    results[f"Top {DRAW_SIZE} by late-2020 volume, fixed"] = momentum_returns(
        returns[by_2020_volume[:DRAW_SIZE]]
    )

    baseline = next(iter(results.values()))
    for label, daily in results.items():
        if not daily.index.equals(baseline.index):
            raise ValueError(f"{label} does not cover the same dates as the study")
    print(
        f"Strategy returns {baseline.index[0].date()} to {baseline.index[-1].date()}, "
        f"{len(baseline)} days"
    )

    table = pd.DataFrame.from_dict(
        {label: summarize(daily) for label, daily in results.items()}, orient="index"
    )
    percent, decimal = "{:.2%}".format, "{:.2f}".format
    print(
        table.to_string(
            formatters={
                column: percent if column in ("CAGR", "Max Drawdown") else decimal
                for column in table
            }
        )
    )

    print(
        f"Rank by volume, {returns.index[0].date()} to {first_signal.date()}, "
        f"of {len(by_2020_volume)} coins with a full history:"
    )
    for pair in study:
        rank = (
            by_2020_volume.get_loc(pair) + 1
            if pair in by_2020_volume
            else "no full history"
        )
        print(f"  {pair}: {rank}")
    print(f"Fixed universe: {', '.join(by_2020_volume[:DRAW_SIZE])}")

    draws = random_draw_sharpes(returns, by_2020_volume[:DRAW_POOL])
    low, high = np.percentile(draws, [5, 95])
    reached = int((draws >= table["Sharpe"].iloc[0]).sum())
    print(
        f"{DRAWS:,} random draws of {DRAW_SIZE} from the {DRAW_POOL} most traded: "
        f"median Sharpe {np.median(draws):.2f}, 5th to 95th percentile "
        f"{low:.2f} to {high:.2f}, highest {draws.max():.2f}, "
        f"{reached} reach the study's"
    )


if __name__ == "__main__":
    main()
