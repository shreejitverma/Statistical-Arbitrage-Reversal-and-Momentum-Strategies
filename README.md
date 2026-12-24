# Statistical Arbitrage Momentum Strategy

A quantitative research project investigating cross-sectional statistical arbitrage strategies built from reversal and momentum signals on a universe of cryptocurrencies.

## Overview

This project backtests a dollar-neutral, rank-weighted cross-sectional momentum strategy on 12 Binance USDT pairs using daily candles from September 2020 onward, and compares it with BTC buy-and-hold.
Reversal signal construction is implemented in `SignalGenerator`, but the pipeline in `main.py` currently backtests only the momentum signals.

### Key Results (120-day momentum, net of 5 bps costs)

The strategy did not beat simply holding Bitcoin on either annualized return or Sharpe ratio.
The evidence points to the choice of coins as the source of its positive result: the 12 were picked in 2025, and on coins chosen with only the information available at the time the Sharpe ratio falls from 0.58 to between 0.27 and -0.83 (see [Coin Selection](#coin-selection-120d-strategy)).
Produced by `python main.py` with Binance daily data; strategy returns cover 2020-12-31 to 2026-10-08.
See [Key Results](#key-results) for the full tables and [Limitations](#limitations) before relying on any of these numbers.

- **Annualized Return (CAGR)**: 15.54% (vs 19.75% BTC buy-and-hold over the same dates)
- **Sharpe Ratio**: 0.58 (vs 0.60 for BTC)
- **Correlation with BTC**: 0.05
- **Maximum Drawdown**: -38.13% (vs -76.63% for BTC)
- **Alpha (Annualized, Jensen)**: 18.60%

Figures published in earlier versions of this README (155.76% annualized return, 1.94 Sharpe, 7,669.91 alpha) could not be reproduced by this code and have been withdrawn; see [Correction](#correction-october-2026).

## Project Structure

```
Statistical-Arbitrage-Reversal-and-Momentum-Strategies/
├── README.md
├── LICENSE.md
├── requirements.txt
├── config.yaml
├── main.py                      # Runs the backtest behind the results tables
├── sensitivity.py               # Runs the cost and delay sensitivity table
├── universe_test.py             # Runs the coin-selection table
├── strategy.py
├── pytest.ini
├── .python-version              # Python 3.12
├── src/
│   ├── data_fetcher.py          # Binance API data retrieval
│   ├── data_cleaner.py          # Data cleaning and alignment
│   ├── signal_generator.py      # Reversal and momentum signal construction
│   └── performance_analyzer.py  # Metrics and backtesting analysis
└── tests/
    ├── test_data_pipeline.py        # Look-ahead, end-date and silent-failure regressions
    ├── test_performance_analyzer.py # Metric and cost-accounting regressions
    ├── test_sensitivity.py          # Cost and delay scenarios
    └── test_universe.py             # Point-in-time universe rule
```

## Features

### 1. **Data Acquisition**
- Fetches historical OHLCV klines from Binance's public market-data endpoint (`data-api.binance.vision`)
- Default universe of 12 USDT pairs (see `strategy.py`)
- Daily bars, indexed by UTC candle open time; the start and end dates are inclusive, and the still-forming current candle is dropped
- API errors raise instead of returning a truncated history

### 2. **Data Processing**
- Returns are never filled: an asset is excluded from ranking before it lists and after a gap, so no future return leaks into the past
- Volumes are forward-filled up to 5 days
- Start date is the first day on which at least 8 assets have data
- A liquidity filter (`DataCleaner.filter_by_liquidity`) exists but is not applied by the pipeline

### 3. **Signal Generation**
- **Reversal Signals**: Short-term mean-reversion exploitation
- **Momentum Signals**: Long-term trend-following strategies
- Multiple timeframes: 1d, 5d, 10d, 20d, 60d, 120d, 252d
- Dollar-neutral portfolio construction

### 4. **Strategy Implementation**
- Rank-weighted long-short positions, gross exposure 1 (sum of absolute weights = 1), net exposure 0
- Weights formed at the close of day t earn day t+1 returns
- Transaction costs: 5 bps per unit of turnover (sum of absolute weight changes), including opening the first book and assets entering or leaving the universe
- Risk metrics: Sharpe ratio, maximum drawdown, beta, alpha
- BTC benchmark comparison

### 5. **Performance Analysis**
- Comprehensive backtest metrics
- Visualization of cumulative returns
- Correlation and distribution analysis
- Strategy comparison across timeframes

## Installation

### Prerequisites
- Python 3.12 (pinned in `.python-version`; the results are identical on 3.13)
- pip or conda

### Setup

```bash
# Clone the repository
git clone https://github.com/shreejitverma/Statistical-Arbitrage-Reversal-and-Momentum-Strategies.git
cd Statistical-Arbitrage-Reversal-and-Momentum-Strategies

# Create virtual environment
python3.12 -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

`config.yaml` documents the intended parameters, but it is not loaded by the code yet.
To change a run, edit `START_DATE`, `END_DATE` and the `StatArbitrageStrategy(...)` arguments in `main.py`.
`END_DATE` is the last UTC day included; it is pinned to 2026-10-08 so the command reproduces the figures below.
The file looks like this:

```yaml
# Data Configuration
data:
  start_date: "2018-01-01"
  end_date: null  # null means current date
  frequency: "1d"  # Daily bars
  
# Asset Configuration
assets:
  primary: ["BTCUSDT", "ETHUSDT", "ADAUSDT", "BNBUSDT"]
  expanded: ["XRPUSDT", "SOLUSDT", "DOGEUSDT", "MATICUSDT", "LINKUSDT", "UNIUSDT", "AAVEUSDT", "ATOMUSDT"]
  
# Strategy Configuration
strategy:
  liquidity_threshold: 0.40  # 40% threshold
  momentum_windows: [60, 120, 252]  # Days
  reversal_windows: [1, 5, 10, 20]  # Days
  transaction_cost_pct: 0.0005  # 5 bps
```

## Usage

### Basic Usage

```python
from strategy import StatArbitrageStrategy

# Initialize strategy
strategy = StatArbitrageStrategy()

# Fetch data
strategy.fetch_data()

# Clean and prepare data
strategy.prepare_data()

# Generate signals
strategy.generate_signals()

# Run backtest
performance = strategy.backtest()
```

### Running the Full Pipeline

```bash
python main.py           # results tables
python sensitivity.py    # cost and delay sensitivity
python universe_test.py  # coin selection; downloads every listed coin's USDT pair, about a minute
```

## Module Documentation

### `data_fetcher.py`
Handles data retrieval from Binance API with error handling and validation.

```python
from src.data_fetcher import DataFetcher

fetcher = DataFetcher()
returns, volumes = fetcher.fetch_cryptocurrency_data(
    symbols=['BTCUSDT', 'ETHUSDT'],
    start_date='2018-01-01'
)
```

### `data_cleaner.py`
Performs comprehensive data cleaning, alignment, and validation.

```python
from src.data_cleaner import DataCleaner

cleaner = DataCleaner(liquidity_threshold=0.40)
clean_returns, clean_volumes = cleaner.clean_and_align(
    returns_df,
    volumes_df,
    min_assets=8
)
```

### `signal_generator.py`
Generates momentum and reversal trading signals.

```python
from src.signal_generator import SignalGenerator

generator = SignalGenerator()
signals = generator.generate_momentum_signals(
    returns=clean_returns,
    windows=[60, 120, 252]
)
```

### `performance_analyzer.py`
Comprehensive backtesting and performance metrics.

```python
from src.performance_analyzer import PerformanceAnalyzer

analyzer = PerformanceAnalyzer()
strategy_returns = analyzer.calculate_returns(
    portfolio_weights=weights,
    daily_returns=clean_returns,
    transaction_cost_pct=0.0005  # 5 bps
)
metrics = analyzer.calculate_performance_metrics(
    strategy_returns,
    benchmark_returns,
    periods_per_year=365  # crypto trades every calendar day
)
```

## Methodology

### 1. **Data Selection**
- Requested start date: September 1, 2020 (`main.py`); effective start is the first day with at least 8 assets
- Assets: BTC, ETH, ADA, BNB, XRP, SOL, DOGE, MATIC, LINK, UNI, AAVE, ATOM (USDT pairs), chosen in 2025
- Frequency: Daily OHLCV bars

### 2. **Rolling Returns Analysis**
- Multiple time horizons for reversal and momentum signals
- Short-term windows (1-20d) for mean-reversion exploitation
- Long-term windows (60-252d) for momentum capitalization

### 3. **Signal Processing**
- Ranking and demeaning of returns
- Dollar-neutral portfolio construction
- Rank weighting: weights are proportional to the demeaned rank

### 4. **Transaction Costs**
- 5 basis points (0.05%) per unit of turnover (sum of absolute weight changes), so buys and sells both pay
- No slippage, market impact, borrow, or funding costs (see [Limitations](#limitations))

### 5. **Performance Metrics**
All metrics annualize with 365 periods per year, because crypto trades every calendar day, and use a 0% risk-free rate.
- **Annualized Return**: Geometric CAGR, `(1 + total return) ** (365 / days) - 1`
- **Volatility**: Sample standard deviation of daily returns times `sqrt(365)`
- **Sharpe Ratio**: Mean daily return times 365, divided by annualized volatility
- **Maximum Drawdown**: Peak-to-trough decline of the compounded equity curve, with starting capital as the first peak
- **Beta**: `cov(strategy, BTC) / var(BTC)` on daily returns
- **Alpha**: Jensen's alpha, the daily CAPM intercept `mean(strategy) - beta * mean(BTC)` times 365, as a fraction (0.186 = 18.6% per year)

## Key Results

### Run Details
- **Commands**: `python main.py` for the results tables, `python sensitivity.py` for the sensitivity table, turnover and the split by period, `python universe_test.py` for the coin-selection table
- **Last checked**: 2026-12-23 with Python 3.12 and 3.13, pandas 3.1.2 and numpy 2.5.5
- **Data**: Binance daily candles from 2020-09-02 to 2026-10-08 (UTC), 12 USDT pairs; MATICUSDT stops on 2024-09-10 (migrated to POL)
- **Strategy return windows** (after each signal's warm-up): 60d from 2020-11-01, 120d from 2020-12-31, 252d from 2021-05-12, all to 2026-10-08
- **Costs**: 5 bps per unit of turnover (sum of absolute weight changes); all figures are net of costs
- **Benchmark**: BTCUSDT buy-and-hold over exactly the same dates as each strategy

#### Stat Arb 120-Day Momentum Strategy (2020-12-31 to 2026-10-08)
| Metric | Strategy | BTC Buy-and-Hold |
|--------|----------|------------------|
| Annualized Return (CAGR) | 15.54% | 19.75% |
| Annualized Volatility | 33.90% | 57.01% |
| Sharpe Ratio | 0.58 | 0.60 |
| Maximum Drawdown | -38.13% | -76.63% |
| Beta to BTC | 0.03 | 1.00 |
| Correlation with BTC | 0.05 | 1.00 |
| Alpha (Annualized, Jensen) | 18.60% | 0.00% |

#### All Momentum Windows
| Window | CAGR | Volatility | Sharpe | Max Drawdown | Alpha | BTC CAGR (same dates) | BTC Sharpe |
|--------|------|------------|--------|--------------|-------|-----------------------|------------|
| 60d | 12.77% | 29.52% | 0.55 | -34.71% | 15.39% | 34.94% | 0.81 |
| 120d | 15.54% | 33.90% | 0.58 | -38.13% | 18.60% | 19.75% | 0.60 |
| 252d | 0.29% | 19.86% | 0.11 | -35.11% | 1.61% | 7.00% | 0.40 |

#### Sensitivity of the 120d Strategy
| Assumption | CAGR | Sharpe | Max Drawdown |
|------------|------|--------|--------------|
| 0 bps costs | 18.41% | 0.65 | -36.24% |
| 5 bps costs (baseline) | 15.74% | 0.59 | -38.13% |
| 10 bps costs | 13.14% | 0.52 | -39.96% |
| 20 bps costs | 8.11% | 0.38 | -43.46% |
| 5 bps costs, execution delayed one extra day | 12.99% | 0.52 | -40.76% |

Every row covers 2021-01-01 to 2026-10-08, the dates available to the delayed scenario, and opens its first book from flat.
The baseline row therefore starts one day later than the 15.54% headline result.

Average daily turnover of the 120d book (sum of absolute weight changes, buys plus sells) is about 0.125, so each 5 bps of cost removes roughly 2.3% of return per year before compounding.

#### Coin Selection (120d Strategy)

The 12 coins were picked in 2025, so the backtest knew which coins would still matter five years later.
`universe_test.py` runs the same strategy, costs and dates (2020-12-31 to 2026-10-08) on universes chosen only from what was known at the time.

| Universe | Sharpe | 95% interval | t-statistic | CAGR | Max Drawdown |
|----------|--------|--------------|-------------|------|--------------|
| Study's 12 coins, picked in 2025 | 0.58 | -0.24 to 1.27 | 1.39 | 15.54% | -38.13% |
| Top 12 by volume, rebuilt monthly | 0.27 | -0.53 to 1.06 | 0.65 | 3.54% | -45.21% |
| Top 12, 120-day history required | -0.04 | -0.78 to 0.68 | -0.10 | -6.30% | -60.46% |
| Top 20 by volume, rebuilt monthly | -0.27 | -1.04 to 0.46 | -0.66 | -11.30% | -61.36% |
| Top 20, 120-day history required | -0.45 | -1.22 to 0.30 | -1.08 | -15.13% | -69.83% |
| Top 30 by volume, rebuilt monthly | -0.82 | -1.60 to -0.07 | -1.97 | -21.58% | -75.75% |
| Top 30, 120-day history required | -0.83 | -1.62 to -0.09 | -2.00 | -21.22% | -75.34% |
| Top 12 by late-2020 volume, held fixed | -0.44 | -1.21 to 0.32 | -1.05 | -11.79% | -60.87% |

**The evidence points to the choice of coins as the source of the positive result, but does not settle it.**
The 0.58 is therefore not evidence that the momentum signal works.

- No universe chosen without hindsight reaches 0.58, and six of the seven have a negative Sharpe ratio.
- Of 4,000 random draws of 12 coins from the 40 most traded of late 2020, 3 reach the study's Sharpe ratio; the median is -0.62, and 5% to 95% of draws lie between -1.30 and 0.06.
- By volume from 2020-09-02 to 2020-12-30, SOL, DOGE and MATIC ranked 42nd, 50th and 51st, and UNI and AAVE were not yet listed when the data starts. A top 12 by that ranking leaves out all five, and ATOM (24th).

Method:
- **Monthly universes**: on the first of each month, coins are ranked by average daily USDT volume on Binance over the previous 30 days, and the choice holds until the next month. A coin is only traded once it has 120 days of returns, so a recent listing can hold a place without being traded; the "120-day history required" rows give that place to the next coin instead. While the data itself is shorter than 120 days (the December 2020 choice), that rule asks for a return on every day so far.
- **Fixed universe and random draws**: ranked by average volume from 2020-09-02 to 2020-12-30, the day of the first signal, among the 136 coins with a return on every one of those days.
- **t-statistic and interval**: the t-statistic tests a mean daily return of zero. The interval is the 95% range of the Sharpe ratio over 4,000 circular block-bootstrap samples with 20-day blocks. The random draws and the bootstrap use a fixed seed.

Limits:
- **Volume, not market value**: Binance's candles carry no market value, so these are the most traded coins, not the largest, and a ranking by market value could give different figures.
- **Only pairs Binance still lists**: 581 coins with data on 2026-12-23, 193 of them no longer trading. Pairs removed from the listing altogether are missing, so some survivorship bias remains, and a later run may see a different list.
- **Name filters**: stablecoins, other currencies, gold, wrapped or staked coins, leveraged tokens and tokenized stocks are excluded by lists and suffixes in `universe_test.py`. They were written in 2026, and a mistake there changes a universe.
- **Wide intervals**: the study's own interval includes zero, so 0.58 is not significant even before allowing for the choice of coins, and it overlaps the interval of every other row. The case rests on all the rows and draws together, not on any single comparison.

### Key Findings

1. **Does not beat Bitcoin**: All three momentum windows have a lower CAGR and a lower Sharpe ratio than BTC buy-and-hold over the same dates; for 120 days it is 15.54% against 19.75% and 0.58 against 0.60.
2. **Low correlation, smaller drawdown**: The 120-day book has near-zero beta (0.03) and correlation (0.05) to BTC, with about 60% of its volatility and half its maximum drawdown.
3. **Sensitive to window and costs**: The 252-day window earns essentially nothing, and the 120-day CAGR falls from 18.41% to 13.14% between 0 and 10 bps of costs (sensitivity table dates).
4. **Most of the return comes early**: The 120d strategy returned about 104% from 2020-12-31 to 2021-12-31 and about 13% in total from 2022-01-01 to 2026-10-08 (net of 5 bps), so results are concentrated in the 2021 bull market.
5. **Appears to depend on hindsight in the choice of coins**: on universes chosen from information available at the time, the 120d Sharpe ratio is between 0.27 and -0.83 instead of 0.58; see [Coin Selection](#coin-selection-120d-strategy).

### Correction (October 2026)

Earlier versions of this README reported 155.76% annualized return, 80.41% volatility, 1.94 Sharpe, -51.34% max drawdown, 0.01 beta, 0.20 correlation and "7,669.91" alpha for the 120d strategy, against 49.30% return and 0.96 Sharpe for BTC.
Those figures are withdrawn:
- The committed pipeline could not produce them: `strategy.py` failed on import, and after that, the benchmark join failed on mismatched time zones.
- With those two crashes patched but every other line of the original strategy unchanged, the same data through 2026-10-08 gives 9.22% annualized return and 0.35 Sharpe for the 120d strategy (run with pandas 2.3, because the original also calls an API that pandas 3 removed).
- The alpha formula subtracted an arithmetic annualized BTC mean (`mean * 252`) from the strategy's geometric CAGR, which is not a regression intercept.
- The origin of the "7,669.91" alpha is unknown. It does not fit the CAGR and beta published beside it: with 155.76% and 0.01, even the old formula gives roughly 155%, not 7,670%.
- Metrics annualized with 252 periods although crypto trades 365 days a year, and Sharpe divided CAGR (rather than mean return) by volatility.

## Limitations

Found while auditing the backtest; items marked "fixed" were changed in the code, the rest still apply to the numbers above.

### Look-ahead and data handling
- **Fixed - backfilled returns**: the cleaner back-filled missing returns, so assets that listed after the start date (UNI, AAVE) were assigned their first real return for every earlier day, leaking future data into both signals and P&L. Missing returns are now left as NaN.
- **Fixed - forward-filled returns**: gaps were filled by repeating the previous day's return, double-counting moves.
- **Fixed - partial final candle**: with the default end date, the still-forming daily candle was used as a close. It is now dropped.
- **Fixed - silent truncation**: an API error mid-pagination returned partial history and was only logged; a failed symbol was skipped. Errors now raise.
- **Same-close execution**: signals use the day-t close and are assumed to trade at that same close. Delaying execution one more day lowers the 120d CAGR from 15.74% to 12.99% and the Sharpe ratio from 0.59 to 0.52 over the same dates.

### Universe and survivorship
- **Hindsight universe**: the 12 coins were picked in 2025, with hindsight, from the large caps of that time. Coins that were prominent early in the period and later collapsed (for example LUNA and FTT) are absent. The positive 120d result appears to depend on this choice: it falls to a Sharpe ratio of 0.27 in one of the seven universes chosen from volume known at the time and is negative in the other six (see [Coin Selection](#coin-selection-120d-strategy)). The 60d and 252d windows were not rerun that way.
- **Delisting**: MATICUSDT stops on 2024-09-10 when MATIC migrated to POL. The last open MATIC position earns 0% on the following day and is then closed (with costs); POL is not included.
- **Small cross-section**: about 12 assets, so the long and short legs each hold roughly 6 names and results are concentrated.

### Costs and implementation
- **Costs**: 5 bps per unit of turnover (sum of absolute weight changes) is below Binance's standard 10 bps spot taker fee; at 10 bps the 120d CAGR is 13.14% and the Sharpe ratio 0.52, against 15.74% and 0.59 at 5 bps over the same dates. No slippage or market impact.
- **Shorting**: the short leg cannot be held on spot, so the backtest is not implementable with the spot prices it uses. Perpetual funding, margin borrow costs and borrow availability are not modeled.
- **Fixed - cost accounting**: turnover ignored assets entering or leaving the universe and never charged the cost of opening the first book; warm-up days were booked as zero-return trading days, diluting every annualized metric. All three are fixed.
- **Rebalancing**: turnover is measured between target weights and ignores intraday drift between rebalances.

### Methodology
- **No out-of-sample test**: the 60/120/252-day windows and the September 2020 start were chosen on the same data the results are reported on; there is no walk-forward or hold-out period.
- **Multiple windows**: three momentum windows (60, 120 and 252 days) were run and reported on the same data, and the headline is the best of the three. No figure is adjusted for that selection.
- **Regime concentration**: much of the return comes from 2021; see Key Findings.
- **Unused configuration**: `config.yaml` is not loaded, the liquidity filter is not applied, and the risk limits (`max_position_size`, `max_drawdown_stop`) are not implemented.
- **Reversal signals**: four reversal windows (1, 5, 10 and 20 days) are implemented but are not part of the reported results.

## Future Enhancements

- [ ] Add regime detection (bull/bear/sideways markets)
- [ ] Implement dynamic position sizing based on volatility
- [ ] Machine learning signal enhancement
- [ ] Multi-factor analysis and optimization
- [ ] Live trading integration with order execution
- [ ] Portfolio-level risk constraints
- [ ] Walk-forward analysis and parameter optimization

## Risk Disclaimer

**This is a research project for educational purposes only.** The strategy is based on historical backtesting and does not guarantee future performance. Cryptocurrency markets are highly volatile and risky. Trading involves substantial risk of loss. Always:

- Understand the strategies before implementation
- Test thoroughly with paper trading
- Use proper risk management (position sizing, stop losses)
- Never risk capital you cannot afford to lose
- Consult with financial advisors

## References

### Academic Papers
- Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). "Time series momentum." Journal of Financial Economics, 104(2), 228-250.
- Bender, J., Sun, X., Thomas, R., & Zdorovtsov, V. (2018). "The promises and pitfalls of factor timing." Research Affiliates.

### Data Sources
- Binance API Documentation: https://binance-docs.github.io/apidocs/
- CoinGecko API: https://www.coingecko.com/en/api

## Testing

The tests are offline and use hand-computed examples as oracles for each metric and for the cost and look-ahead fixes.
For the coin-selection table they check that the universe on any day stays the same when all later data is removed.

```bash
# Run unit tests
pytest

# Run with coverage
pytest --cov=src
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE.md file for details.

## Author

**Shreejit Verma**

- GitHub: [@shreejitverma](https://github.com/shreejitverma)
- LinkedIn: [Shreejit Verma](https://linkedin.com/in/shreejitverma)

## Citation

If you use this research in your work, please cite:

```bibtex
@misc{verma2025statarb,
  author={Verma, Shreejit},
  title={Statistical Arbitrage Momentum Strategy: A Quantitative Analysis},
  year={2025},
  url={https://github.com/shreejitverma/Statistical-Arbitrage-Reversal-and-Momentum-Strategies}
}
```

## Acknowledgments

- Binance for providing cryptocurrency market data
- Python community for excellent data science libraries (pandas, numpy, matplotlib)
- Quantitative finance community for foundational research

## Changelog

### Version 1.2.0 (Dec 2026)
- Added `universe_test.py` and coin-selection results for the 120d strategy: it falls to a Sharpe ratio of 0.27 in one of the seven universes chosen from volume known at the time and is negative in the other six
- Added `DataFetcher.fetch_candles` and `DataFetcher.list_pairs`, and an optional `eligible` mask in `SignalGenerator.generate_momentum_signals`; existing results are unchanged

### Version 1.1.0 (Oct 2026)
- Fixed alpha, Sharpe and annualization (365 days) in the performance analyzer
- Removed look-ahead from return filling; dropped the forming candle; API errors now raise
- Fixed transaction-cost accounting and warm-up handling
- Reran the backtest and replaced all reported results; added Limitations and regression tests
- Maximum drawdown now counts losses from the starting capital
- Made the end date an inclusive UTC day, pinned it and Python 3.12, and added `sensitivity.py`
- Removed the `fillna_method` argument of `DataCleaner.clean_and_align` and the unused `SignalGenerator.calculate_signal_statistics`

### Version 1.0.0 (Aug 2025)
- Initial release
- Core strategy implementation
- Backtest engine
- Comprehensive documentation

---

**Last Updated**: Dec 2026  
**Status**: Active Development

For questions, issues, or suggestions, please open a GitHub issue or contact the author.
