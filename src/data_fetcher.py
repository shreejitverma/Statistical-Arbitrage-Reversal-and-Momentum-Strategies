"""
Data Fetcher Module
Handles fetching cryptocurrency data from Binance API with robust error handling.
"""

import pandas as pd
from datetime import datetime, timezone
import requests
import logging
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataFetcher:
    """Fetches cryptocurrency OHLCV data from Binance API."""
    
    # Binance's public market-data endpoint. It serves the same klines as
    # api.binance.com without authentication, and is reachable from regions
    # where api.binance.com returns HTTP 451.
    BASE_URL = "https://data-api.binance.vision/api/v3/klines"
    EXCHANGE_INFO_URL = "https://data-api.binance.vision/api/v3/exchangeInfo"
    
    def __init__(self, timeout: int = 30):
        """Initialize DataFetcher with timeout parameter."""
        self.timeout = timeout
        self.session = requests.Session()
        
    def fetch_cryptocurrency_data(
        self,
        symbols: list,
        start_date: str,
        end_date: Optional[str] = None,
        interval: str = "1d"
    ) -> Tuple[Dict[str, pd.Series], Dict[str, pd.Series]]:
        """
        Fetch cryptocurrency data from Binance API.
        
        Args:
            symbols: List of cryptocurrency pairs (e.g., ['BTCUSDT', 'ETHUSDT'])
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: Last UTC day to include, in 'YYYY-MM-DD' format
                (default: today, whose daily candle is still forming and
                therefore dropped)
            interval: Kline interval (default: '1d' for daily)
            
        Returns:
            Tuple of (returns_dict, volumes_dict) with pd.Series for each
            symbol, indexed by tz-naive UTC candle open time. Candles that
            have not closed yet are dropped.

        Raises:
            requests.exceptions.RequestException: if any API request fails,
                so a symbol's history is never silently truncated.
        """
        now = datetime.now(timezone.utc)
        if end_date is None:
            end_date = now.strftime('%Y-%m-%d')

        returns_data = {}
        volumes_data = {}

        for symbol in symbols:
            logger.info(f"Fetching data for {symbol}...")

            df = self.fetch_candles(symbol, start_date, end_date, now, interval)
            if df.empty:
                logger.warning(f"No data received for {symbol}")
                continue

            # Calculate daily returns
            returns = df['close'].pct_change()
            returns.name = f"{symbol}_Close"

            # Extract volumes
            volumes = df['volume']
            volumes.name = f"{symbol}_Vol"

            returns_data[f"{symbol}_Close"] = returns
            volumes_data[f"{symbol}_Vol"] = volumes

            logger.info(f"Successfully processed {symbol}: {len(df)} records")

        return returns_data, volumes_data
    
    def fetch_candles(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        now: datetime,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch one symbol's closed candles.

        Args:
            symbol: Cryptocurrency pair (e.g., 'BTCUSDT')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: Last UTC day to include, in 'YYYY-MM-DD' format
            now: Timezone-aware time of the run; candles that close later are
                dropped. Pass the same value for every symbol of a run, so
                that all of them end on the same candle.
            interval: Kline interval (default: '1d' for daily)

        Returns:
            DataFrame of close, volume (base asset) and quote_asset_volume,
            indexed by tz-naive UTC candle open time; empty if the symbol has
            no closed candle in the range. Days without a candle are absent.

        Raises:
            requests.exceptions.RequestException: if any API request fails.
        """
        # Convert dates to milliseconds
        start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
        # Binance's endTime includes a candle opening exactly then, so stop
        # at the last millisecond of end_date.
        end_ts = int((pd.Timestamp(end_date) + pd.Timedelta(days=1)).timestamp() * 1000) - 1

        klines = self._fetch_klines(symbol, interval, start_ts, end_ts)
        df = pd.DataFrame(klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'num_trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore'
        ])

        # Drop the candle that is still forming: its "close" is a live
        # price, not the daily close the signal assumes.
        df = df[df['close_time'].astype('int64') < int(now.timestamp() * 1000)]

        # Index is tz-naive UTC so it aligns with every other frame in the
        # pipeline.
        df = df.set_index(pd.to_datetime(df['open_time'].astype('int64'), unit='ms'))
        columns = ['close', 'volume', 'quote_asset_volume']
        return df[columns].apply(pd.to_numeric, errors='coerce')

    def list_pairs(self, quote_asset: str = "USDT") -> Dict[str, str]:
        """
        Return {symbol: status} for every pair the exchange still lists.

        Halted pairs are included (status "BREAK"); pairs the exchange has
        removed from its listing are not.
        """
        response = self.session.get(self.EXCHANGE_INFO_URL, timeout=self.timeout)
        response.raise_for_status()
        return {
            pair['symbol']: pair['status']
            for pair in response.json()['symbols']
            if pair['quoteAsset'] == quote_asset
        }

    def _fetch_klines(self, symbol: str, interval: str, start_ts: int, end_ts: int, limit: int = 1000):
        """
        Fetch klines from Binance API with pagination.
        
        Args:
            symbol: Trading pair symbol
            interval: Kline interval
            start_ts: Start timestamp in milliseconds
            end_ts: End timestamp in milliseconds
            limit: Number of klines per request (max 1000)
            
        Returns:
            List of klines data
        """
        all_klines = []
        current_start = start_ts
        
        while current_start < end_ts:
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': current_start,
                'endTime': end_ts,
                'limit': limit
            }

            # Errors propagate: returning the pages fetched so far would hand
            # the backtest a silently truncated history.
            response = self.session.get(
                self.BASE_URL,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()

            klines = response.json()

            if not klines:
                break

            all_klines.extend(klines)

            # Update start time for next request
            current_start = klines[-1][0] + 1

        return all_klines
    
    def close(self):
        """Close the session."""
        self.session.close()
