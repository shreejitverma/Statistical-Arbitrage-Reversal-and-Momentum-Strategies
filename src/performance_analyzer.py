"""
Performance Analyzer Module
Calculates backtesting metrics and strategy performance analysis.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """Analyzes strategy performance and calculates key metrics."""
    
    def __init__(self):
        """Initialize PerformanceAnalyzer."""
        self.metrics = {}
        
    def calculate_turnover(self, portfolio_weights: pd.DataFrame) -> pd.Series:
        """
        Calculate the turnover paid on each day a book is held.

        Turnover is the sum of absolute weight changes, buys plus sells. A
        missing weight means "not held", so it counts as 0: entering or leaving
        the universe is a trade, and opening the first book from flat is
        counted in full.

        Args:
            portfolio_weights: DataFrame with the weights formed at each day's close

        Returns:
            Series with the turnover of the book formed at the previous close,
            NaN on days without a book
        """
        held = portfolio_weights.shift(1)
        turnover = held.fillna(0.0).diff().abs().sum(axis=1)
        return turnover.where(held.notna().any(axis=1))

    def calculate_returns(
        self,
        portfolio_weights: pd.DataFrame,
        daily_returns: pd.DataFrame,
        transaction_cost_pct: float = 0.0005
    ) -> pd.Series:
        """
        Calculate strategy returns given portfolio weights and daily returns.
        
        Args:
            portfolio_weights: DataFrame with portfolio weights for each day
            daily_returns: DataFrame with daily returns for each asset
            transaction_cost_pct: Transaction cost as percentage (default 5bps)
            
        Returns:
            Series with daily strategy returns
        """
        # Align data
        weights = portfolio_weights.loc[daily_returns.index]
        returns = daily_returns.loc[weights.index]

        # Weights formed at the close of day t (from returns up to and
        # including t) earn day t+1 returns. min_count=1 keeps warm-up days
        # (no prior position at all) as NaN so they are dropped below instead
        # of being booked as zero-return trading days.
        gross_returns = weights.shift(1).mul(returns).sum(axis=1, min_count=1)

        # The cost of trading into the day-t book is paid in the period that
        # book is held (day t+1), so it is not lost with the warm-up rows.
        transaction_costs = self.calculate_turnover(weights) * transaction_cost_pct
        strategy_returns = gross_returns - transaction_costs

        return strategy_returns.dropna()

    def calculate_performance_metrics(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series = None,
        periods_per_year: int = 365
    ) -> Dict:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            strategy_returns: Series with daily strategy returns
            benchmark_returns: Series with daily benchmark returns (optional)
            periods_per_year: Periods per year. Default 365 because crypto
                trades every calendar day; 252 is an equity convention.
            
        Returns:
            Dictionary with performance metrics
        """
        if not np.isfinite(strategy_returns.to_numpy(dtype=float)).all():
            raise ValueError("strategy_returns contains NaN or inf values")
        if len(strategy_returns) < 2:
            raise ValueError("Need at least 2 return observations")
        if len(strategy_returns) < periods_per_year:
            logger.warning("Insufficient data for annualized metrics")

        # Annualized return is the geometric CAGR. Volatility and Sharpe use
        # the arithmetic mean and sample standard deviation of periodic
        # returns, annualized by periods_per_year (risk-free rate = 0).
        total_return = (1 + strategy_returns).prod() - 1
        annualized_return = (1 + total_return) ** (periods_per_year / len(strategy_returns)) - 1

        mean_return = strategy_returns.mean()
        periodic_volatility = strategy_returns.std()
        annualized_volatility = periodic_volatility * np.sqrt(periods_per_year)

        sharpe_ratio = (
            mean_return * periods_per_year / annualized_volatility
            if annualized_volatility > 0
            else 0.0
        )

        # Maximum drawdown, with the starting capital of 1.0 as the first peak
        cumulative_returns = (1 + strategy_returns).cumprod()
        running_max = cumulative_returns.cummax().clip(lower=1.0)
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()

        # Win rate
        win_rate = (strategy_returns > 0).sum() / len(strategy_returns)

        metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'cumulative_returns': cumulative_returns
        }

        # Benchmark comparison, on exactly the dates the strategy traded
        if benchmark_returns is not None:
            aligned = pd.concat(
                [strategy_returns.rename('strategy'), benchmark_returns.rename('benchmark')],
                axis=1,
                join='inner',
            ).dropna()
            if len(aligned) < len(strategy_returns):
                raise ValueError(
                    f"Benchmark is missing {len(strategy_returns) - len(aligned)} "
                    "of the strategy's return dates"
                )
            strat = aligned['strategy']
            bench = aligned['benchmark']

            # CAPM regression r_s = a + beta * r_b + e (rf = 0):
            # beta = cov(r_s, r_b) / var(r_b), a = mean(r_s) - beta * mean(r_b).
            # Jensen's alpha is the periodic intercept scaled by
            # periods_per_year, in fraction units (0.10 == 10% per year).
            benchmark_variance = bench.var()
            beta = strat.cov(bench) / benchmark_variance if benchmark_variance > 0 else 0.0
            alpha = (strat.mean() - beta * bench.mean()) * periods_per_year

            benchmark_metrics = self.calculate_performance_metrics(
                bench, periods_per_year=periods_per_year
            )

            metrics['beta'] = beta
            metrics['alpha'] = alpha
            metrics['correlation'] = strat.corr(bench)
            for key in ('annualized_return', 'annualized_volatility', 'sharpe_ratio', 'max_drawdown'):
                metrics[f'benchmark_{key}'] = benchmark_metrics[key]

        return metrics

    def print_performance_summary(self, metrics: Dict, name: str = "Strategy") -> None:
        """
        Print formatted performance summary.
        
        Args:
            metrics: Dictionary with performance metrics
            name: Name of the strategy
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"PERFORMANCE SUMMARY: {name}")
        logger.info(f"{'='*50}")
        
        logger.info(f"Total Return:          {metrics['total_return']*100:.2f}%")
        logger.info(f"Annualized Return:     {metrics['annualized_return']*100:.2f}%")
        logger.info(f"Annualized Volatility: {metrics['annualized_volatility']*100:.2f}%")
        logger.info(f"Sharpe Ratio:          {metrics['sharpe_ratio']:.2f}")
        logger.info(f"Maximum Drawdown:      {metrics['max_drawdown']*100:.2f}%")
        logger.info(f"Win Rate:              {metrics['win_rate']*100:.2f}%")
        
        if 'beta' in metrics:
            logger.info(f"Beta:                  {metrics['beta']:.4f}")
            logger.info(f"Alpha (Annualized):    {metrics['alpha']*100:.2f}%")
            logger.info(f"Correlation:           {metrics['correlation']:.4f}")
            logger.info(f"Benchmark Ann. Return: {metrics['benchmark_annualized_return']*100:.2f}%")
            logger.info(f"Benchmark Sharpe:      {metrics['benchmark_sharpe_ratio']:.2f}")
            logger.info(f"Benchmark Max DD:      {metrics['benchmark_max_drawdown']*100:.2f}%")
            
        logger.info(f"{'='*50}\n")
    
    def compare_strategies(
        self,
        strategies_dict: Dict[str, pd.Series],
        benchmark: pd.Series = None
    ) -> pd.DataFrame:
        """
        Compare multiple strategies and return metrics comparison.
        
        Args:
            strategies_dict: Dictionary of {strategy_name: returns_series}
            benchmark: Optional benchmark series for comparison
            
        Returns:
            DataFrame with metrics for each strategy
        """
        comparison = {}
        
        for name, returns in strategies_dict.items():
            metrics = self.calculate_performance_metrics(returns, benchmark)
            comparison[name] = metrics
            
        return pd.DataFrame(comparison).T
