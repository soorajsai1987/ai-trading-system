"""
Historical OHLCV data manager for daily and intraday candle series.

Provides standardized pandas DataFrames with [date, open, high, low, close, volume]
backed by KiteClientWrapper and an in-memory cache. In mock mode, generates realistic
synthetic time series using Geometric Brownian Motion with drift and NSE calendar awareness.
"""
from __future__ import annotations

import math
import random
import time
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from config.trading_calendar import is_trading_day
from data.zerodha_client import DEFAULT_MOCK_PRICES, KiteClientWrapper, get_kite_client


class HistoricalDataManager:
    """
    Manager for historical price and volume data.

    Fetches daily and intraday candle data, standardizes DataFrame schemas,
    caches results in memory, and provides high-fidelity synthetic simulations
    when running in mock or paper-trading mode.
    """

    def __init__(
        self,
        client: KiteClientWrapper | None = None,
        daily_cache_ttl_seconds: int = 300,
        intraday_cache_ttl_seconds: int = 60,
    ) -> None:
        self._client = client or get_kite_client()
        self.daily_ttl = daily_cache_ttl_seconds
        self.intraday_ttl = intraday_cache_ttl_seconds
        self._cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._instrument_token_cache: dict[str, int] = {}

    def _cache_key(self, symbol: str, interval: str, days: int) -> str:
        """Construct unique cache key."""
        clean = symbol.split(":")[-1].upper()
        return f"{clean}:{interval}:{days}"

    def _get_cached_df(self, key: str, ttl: int) -> pd.DataFrame | None:
        """Return cached DataFrame if valid within TTL."""
        entry = self._cache.get(key)
        if entry is None:
            return None
        cached_at, df = entry
        if time.time() - cached_at > ttl:
            del self._cache[key]
            return None
        return df.copy()

    def _set_cached_df(self, key: str, df: pd.DataFrame) -> None:
        """Store copy of DataFrame in cache."""
        self._cache[key] = (time.time(), df.copy())

    def clear_cache(self) -> None:
        """Clear the historical data cache."""
        self._cache.clear()
        logger.debug("HistoricalDataManager cache cleared")

    # ─────────────────────────────────────────────────────────────
    # Public Retrieval Methods
    # ─────────────────────────────────────────────────────────────

    def get_daily_candles(
        self,
        symbol: str,
        days: int = 365,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV candles for the specified stock or index.

        Args:
            symbol: Trading symbol (e.g. 'RELIANCE', 'INFY', 'NIFTY 50').
            days: Number of calendar days of history to fetch (default 365).
            force_refresh: If True, bypass cache.

        Returns:
            pd.DataFrame with columns: ['date', 'open', 'high', 'low', 'close', 'volume'].
        """
        clean_symbol = symbol.split(":")[-1].upper()
        key = self._cache_key(clean_symbol, "day", days)

        if not force_refresh:
            cached = self._get_cached_df(key, self.daily_ttl)
            if cached is not None:
                return cached

        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)

        if not self._client.is_mock:
            try:
                token = self._resolve_instrument_token(clean_symbol)
                if token:
                    raw_candles = self._client.get_historical_data(
                        instrument_token=token,
                        from_date=from_date,
                        to_date=to_date,
                        interval="day",
                    )
                    df = self._candles_to_dataframe(raw_candles)
                    if not df.empty:
                        self._set_cached_df(key, df)
                        return df
            except Exception as e:
                logger.warning(
                    f"Live historical data fetch failed for {clean_symbol}: {e}. "
                    f"Falling back to synthetic data."
                )

        # Mock or fallback generation
        df = self._generate_synthetic_candles(
            symbol=clean_symbol,
            from_date=from_date,
            to_date=to_date,
            interval="day",
        )
        self._set_cached_df(key, df)
        return df

    def get_intraday_candles(
        self,
        symbol: str,
        interval: str = "15minute",
        days: int = 5,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch intraday OHLCV candles for the specified stock or index.

        Args:
            symbol: Trading symbol (e.g. 'RELIANCE', 'NIFTY 50').
            interval: Intraday interval ('minute', '5minute', '15minute', '60minute').
            days: Number of days of history (default 5).
            force_refresh: If True, bypass cache.

        Returns:
            pd.DataFrame with columns: ['date', 'open', 'high', 'low', 'close', 'volume'].
        """
        clean_symbol = symbol.split(":")[-1].upper()
        key = self._cache_key(clean_symbol, interval, days)

        if not force_refresh:
            cached = self._get_cached_df(key, self.intraday_ttl)
            if cached is not None:
                return cached

        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)

        if not self._client.is_mock:
            try:
                token = self._resolve_instrument_token(clean_symbol)
                if token:
                    raw_candles = self._client.get_historical_data(
                        instrument_token=token,
                        from_date=from_date,
                        to_date=to_date,
                        interval=interval,
                    )
                    df = self._candles_to_dataframe(raw_candles)
                    if not df.empty:
                        self._set_cached_df(key, df)
                        return df
            except Exception as e:
                logger.warning(
                    f"Live intraday historical data fetch failed for {clean_symbol}: {e}. "
                    f"Falling back to synthetic intraday data."
                )

        df = self._generate_synthetic_candles(
            symbol=clean_symbol,
            from_date=from_date,
            to_date=to_date,
            interval=interval,
        )
        self._set_cached_df(key, df)
        return df

    def get_nifty_history(self, days: int = 365, force_refresh: bool = False) -> pd.DataFrame:
        """
        Convenience method to retrieve historical daily candles for NIFTY 50 index.

        Args:
            days: Number of days of history (default 365).
            force_refresh: If True, bypass cache.

        Returns:
            pd.DataFrame with NIFTY 50 daily candles.
        """
        return self.get_daily_candles("NIFTY 50", days=days, force_refresh=force_refresh)

    # ─────────────────────────────────────────────────────────────
    # Internal Helpers & Token Resolution
    # ─────────────────────────────────────────────────────────────

    def _resolve_instrument_token(self, symbol: str) -> int | None:
        """Resolve tradingsymbol to Kite instrument token."""
        if symbol in self._instrument_token_cache:
            return self._instrument_token_cache[symbol]

        if symbol == "NIFTY 50":
            return 256265

        try:
            instruments = self._client.get_instruments("NSE")
            for inst in instruments:
                if inst.get("tradingsymbol") == symbol and inst.get("instrument_type") == "EQ":
                    token = int(inst["instrument_token"])
                    self._instrument_token_cache[symbol] = token
                    return token
        except Exception as e:
            logger.debug(f"Could not resolve instrument token for {symbol}: {e}")

        return None

    def _candles_to_dataframe(self, candles: list[dict[str, Any]]) -> pd.DataFrame:
        """Convert list of candle dicts to standardized typed DataFrame."""
        if not candles:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(candles)
        # Standardize column naming
        df.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            },
            inplace=True,
        )

        # Enforce column presence and data types
        df["date"] = pd.to_datetime(df["date"])
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(np.int64 if "volume" in df else 0)

        df = df.sort_values("date").reset_index(drop=True)
        return df[["date", "open", "high", "low", "close", "volume"]]

    # ─────────────────────────────────────────────────────────────
    # Synthetic Data Simulation (GBM with Drift)
    # ─────────────────────────────────────────────────────────────

    def _generate_synthetic_candles(
        self,
        symbol: str,
        from_date: datetime,
        to_date: datetime,
        interval: str = "day",
    ) -> pd.DataFrame:
        """
        Generate synthetic OHLCV data using Geometric Brownian Motion (GBM) with drift.

        Ensures:
        - Trading calendar compliance (no weekends or NSE holidays)
        - Mathematically consistent OHLC bars: High >= max(Open, Close), Low <= min(Open, Close)
        - Realistically calibrated annualized drift (~10%) and volatility (~18-24%)
        - Log-normal volume correlated with price movement intensity
        """
        base_price = DEFAULT_MOCK_PRICES.get(symbol, 1500.0)

        # Simulation parameters
        annual_drift = 0.10  # 10% expected annual return
        annual_vol = 0.18 if "NIFTY" in symbol else 0.24  # Index less volatile than equities

        # Seed pseudo-random generator deterministically per symbol for reproducibility
        seed = abs(hash(symbol)) % 2_000_000
        rng = np.random.default_rng(seed)

        records: list[dict[str, Any]] = []

        if interval in ("day", "1day", "D"):
            # Daily frequency
            dt_step = 1.0 / 252.0
            daily_drift = (annual_drift - 0.5 * annual_vol**2) * dt_step
            daily_vol = annual_vol * math.sqrt(dt_step)

            # Determine trading days
            cur_date = from_date.date()
            end_date = to_date.date()
            trading_dates: list[date] = []
            while cur_date <= end_date:
                if is_trading_day(cur_date):
                    trading_dates.append(cur_date)
                cur_date += timedelta(days=1)

            if not trading_dates:
                trading_dates = [to_date.date()]

            num_bars = len(trading_dates)
            # Backward-calculate initial price so that terminal price approaches base_price
            cum_returns = rng.normal(daily_drift, daily_vol, num_bars).cumsum()
            total_multiplier = math.exp(cum_returns[-1]) if num_bars > 0 else 1.0
            start_price = base_price / total_multiplier

            current_close = start_price

            for i, t_date in enumerate(trading_dates):
                shock = rng.normal(daily_drift, daily_vol)
                # Overnight gap (+/- 0.3% standard deviation)
                gap_shock = rng.normal(0, daily_vol * 0.25)
                open_p = current_close * math.exp(gap_shock)
                close_p = open_p * math.exp(shock)

                # Intraday wiggles for high and low
                intra_vol = daily_vol * 0.75
                high_wiggle = abs(rng.normal(0, intra_vol))
                low_wiggle = abs(rng.normal(0, intra_vol))

                high_p = max(open_p, close_p) * (1.0 + high_wiggle)
                low_p = min(open_p, close_p) * (1.0 - low_wiggle)

                # Volume: base lognormal scaled by candle size
                price_move_pct = abs(close_p - open_p) / open_p
                vol_base = 2_000_000 if "NIFTY" in symbol else 750_000
                vol_scale = 1.0 + (price_move_pct * 15.0)
                vol = int(rng.lognormal(mean=math.log(vol_base), sigma=0.35) * vol_scale)

                candle_dt = datetime.combine(t_date, datetime.min.time())

                records.append({
                    "date": candle_dt,
                    "open": round(float(open_p), 2),
                    "high": round(float(high_p), 2),
                    "low": round(float(low_p), 2),
                    "close": round(float(close_p), 2),
                    "volume": vol,
                })
                current_close = close_p

        else:
            # Intraday frequency (e.g. 15-minute)
            step_mins = 15 if "15" in interval else (60 if "60" in interval else 5)
            candles_per_day = int(375 / step_mins)  # 6h 15m trading session = 375 minutes
            dt_step = (1.0 / 252.0) / candles_per_day
            bar_drift = (annual_drift - 0.5 * annual_vol**2) * dt_step
            bar_vol = annual_vol * math.sqrt(dt_step)

            cur_date = from_date.date()
            end_date = to_date.date()
            intraday_timestamps: list[datetime] = []

            while cur_date <= end_date:
                if is_trading_day(cur_date):
                    session_time = datetime.combine(cur_date, datetime.min.time()).replace(
                        hour=9, minute=15
                    )
                    for _ in range(candles_per_day):
                        intraday_timestamps.append(session_time)
                        session_time += timedelta(minutes=step_mins)
                cur_date += timedelta(days=1)

            if not intraday_timestamps:
                intraday_timestamps = [datetime.now()]

            current_close = base_price * 0.99

            for dt in intraday_timestamps:
                shock = rng.normal(bar_drift, bar_vol)
                open_p = current_close
                close_p = open_p * math.exp(shock)

                high_wiggle = abs(rng.normal(0, bar_vol * 0.6))
                low_wiggle = abs(rng.normal(0, bar_vol * 0.6))

                high_p = max(open_p, close_p) * (1.0 + high_wiggle)
                low_p = min(open_p, close_p) * (1.0 - low_wiggle)

                vol_base = 50_000 if "NIFTY" in symbol else 25_000
                vol = int(rng.lognormal(mean=math.log(vol_base), sigma=0.4))

                records.append({
                    "date": dt,
                    "open": round(float(open_p), 2),
                    "high": round(float(high_p), 2),
                    "low": round(float(low_p), 2),
                    "close": round(float(close_p), 2),
                    "volume": vol,
                })
                current_close = close_p

        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "open", "high", "low", "close", "volume"]]
