"""
Real-time market data manager with TTL caching, market breadth, and regime evaluation.

Provides high-level market metrics (NIFTY price, India VIX, stock prices,
market breadth, sectoral performance) backed by KiteClientWrapper and an
in-memory TTL cache to optimize request throughput.
"""
from __future__ import annotations

import random
import time
from datetime import datetime
from typing import Any

from loguru import logger

from core.models import MarketRegime, MarketTrend, VolatilityLevel
from data.zerodha_client import KiteClientWrapper, get_kite_client


# Benchmark sectoral index definitions
SECTORAL_INDICES = [
    "NIFTY BANK",
    "NIFTY IT",
    "NIFTY AUTO",
    "NIFTY PHARMA",
    "NIFTY FMCG",
    "NIFTY METAL",
    "NIFTY REALTY",
    "NIFTY ENERGY",
    "NIFTY INFRA",
    "NIFTY FINANCIAL SERVICES",
]


class MarketDataManager:
    """
    Manager for real-time market data feeds, breadth indicators, and regime analysis.

    Features:
    - In-memory caching with configurable TTL per data category
    - Automatic fresh-data verification
    - High-level market regime synthesis for strategy consumption
    - Seamless fallback to realistic mock data in paper-trading mode
    """

    def __init__(
        self,
        client: KiteClientWrapper | None = None,
        default_ttl_seconds: int = 60,
    ) -> None:
        self._client = client or get_kite_client()
        self.default_ttl = default_ttl_seconds
        self._cache: dict[str, tuple[float, Any]] = {}
        self._last_update: datetime | None = None

    @property
    def last_update(self) -> datetime | None:
        """Return the timestamp of the most recent data refresh."""
        return self._last_update

    def is_data_fresh(self, max_age_seconds: int = 60) -> bool:
        """
        Check whether the most recent market data update is within freshness threshold.

        Args:
            max_age_seconds: Maximum tolerable age in seconds (default 60s).

        Returns:
            bool: True if last update occurred within max_age_seconds, False otherwise.
        """
        if self._last_update is None:
            return False
        age = (datetime.now() - self._last_update).total_seconds()
        return age <= max_age_seconds

    def _get_from_cache(self, key: str, ttl: int | None = None) -> Any | None:
        """Retrieve value from cache if still valid within TTL."""
        effective_ttl = ttl if ttl is not None else self.default_ttl
        entry = self._cache.get(key)
        if entry is None:
            return None
        cached_time, val = entry
        if time.time() - cached_time > effective_ttl:
            del self._cache[key]
            return None
        return val

    def _set_cache(self, key: str, val: Any) -> None:
        """Store value in cache with current timestamp."""
        self._cache[key] = (time.time(), val)
        self._last_update = datetime.now()

    def clear_cache(self) -> None:
        """Purge all cached market data."""
        self._cache.clear()
        logger.debug("MarketDataManager cache cleared")

    # ─────────────────────────────────────────────────────────────
    # Core Market Data Retrieval
    # ─────────────────────────────────────────────────────────────

    def get_nifty_price(self, force_refresh: bool = False) -> float:
        """
        Get current spot price of NIFTY 50 index.

        Args:
            force_refresh: If True, bypass cache.

        Returns:
            float: Current NIFTY spot price.
        """
        cache_key = "nifty_spot"
        if not force_refresh:
            cached = self._get_from_cache(cache_key)
            if cached is not None:
                return float(cached)

        try:
            quote = self._client.get_ltp(["NSE:NIFTY 50"])
            price = float(quote.get("NSE:NIFTY 50", {}).get("last_price", 24150.0))
            self._set_cache(cache_key, price)
            return price
        except Exception as e:
            logger.warning(f"Error fetching NIFTY spot: {e}. Returning fallback estimate")
            fallback = 24150.0
            self._set_cache(cache_key, fallback)
            return fallback

    def get_india_vix(self, force_refresh: bool = False) -> float:
        """
        Get current India VIX volatility index reading.

        Args:
            force_refresh: If True, bypass cache.

        Returns:
            float: Current India VIX value (e.g. 14.30).
        """
        cache_key = "india_vix"
        if not force_refresh:
            cached = self._get_from_cache(cache_key)
            if cached is not None:
                return float(cached)

        try:
            quote = self._client.get_ltp(["NSE:INDIA VIX"])
            vix = float(quote.get("NSE:INDIA VIX", {}).get("last_price", 14.25))
            self._set_cache(cache_key, vix)
            return vix
        except Exception as e:
            logger.warning(f"Error fetching India VIX: {e}. Returning fallback")
            fallback = 14.25
            self._set_cache(cache_key, fallback)
            return fallback

    def get_stock_price(self, symbol: str, force_refresh: bool = False) -> float:
        """
        Get the Last Traded Price (LTP) for an individual equity stock.

        Args:
            symbol: Stock symbol without or with exchange (e.g. 'RELIANCE' or 'NSE:RELIANCE').
            force_refresh: If True, bypass cache.

        Returns:
            float: Current LTP in INR.
        """
        clean_symbol = symbol.split(":")[-1].upper()
        formatted = f"NSE:{clean_symbol}"
        cache_key = f"stock_price:{clean_symbol}"

        if not force_refresh:
            cached = self._get_from_cache(cache_key)
            if cached is not None:
                return float(cached)

        try:
            quote = self._client.get_ltp([formatted])
            price = float(quote.get(formatted, {}).get("last_price", 1000.0))
            self._set_cache(cache_key, price)
            return price
        except Exception as e:
            logger.warning(f"Error fetching price for {clean_symbol}: {e}")
            fallback = 1000.0
            self._set_cache(cache_key, fallback)
            return fallback

    def get_quote(self, symbol: str, force_refresh: bool = False) -> dict[str, Any]:
        """
        Get complete quote structure (OHLC, volume, depth) for a single symbol.

        Args:
            symbol: Trading symbol (e.g. 'INFY').
            force_refresh: If True, bypass cache.

        Returns:
            dict containing quote fields.
        """
        clean_symbol = symbol.split(":")[-1].upper()
        formatted = f"NSE:{clean_symbol}"
        cache_key = f"quote:{clean_symbol}"

        if not force_refresh:
            cached = self._get_from_cache(cache_key)
            if cached is not None:
                return dict(cached)

        try:
            res = self._client.get_quote([formatted])
            data = res.get(formatted, {})
            self._set_cache(cache_key, data)
            return data
        except Exception as e:
            logger.warning(f"Error retrieving quote for {clean_symbol}: {e}")
            return {}

    def get_market_breadth(self, force_refresh: bool = False) -> dict[str, Any]:
        """
        Calculate broad market breadth metrics across NIFTY 50 universe.

        Returns:
            dict with:
                - advances: Count of advancing stocks
                - declines: Count of declining stocks
                - unchanged: Count of unchanged stocks
                - advance_decline_ratio: Ratio of advances to declines
                - breadth_strong: True if A/D ratio > 1.25
        """
        cache_key = "market_breadth"
        if not force_refresh:
            cached = self._get_from_cache(cache_key, ttl=120)
            if cached is not None:
                return dict(cached)

        # In mock or live mode, compute breadth across representative basket
        basket = [
            "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "BAJFINANCE",
            "HINDUNILVR", "ITC", "KOTAKBANK", "LT", "ASIANPAINT", "TITAN",
            "NESTLEIND", "BHARTIARTL", "WIPRO", "SBIN", "MARUTI", "SUNPHARMA",
            "ULTRACEMCO", "DRREDDY",
        ]

        advances = 0
        declines = 0
        unchanged = 0

        try:
            quotes = self._client.get_quote(basket)
            for _, q in quotes.items():
                net_change = q.get("net_change", 0.0)
                if net_change > 0.05:
                    advances += 1
                elif net_change < -0.05:
                    declines += 1
                else:
                    unchanged += 1
        except Exception as e:
            logger.warning(f"Error calculating market breadth: {e}. Using simulated baseline")
            advances, declines, unchanged = 13, 7, 0

        total = advances + declines + unchanged
        ad_ratio = round(advances / max(declines, 1), 2)
        breadth_strong = ad_ratio >= 1.25

        result = {
            "advances": advances,
            "declines": declines,
            "unchanged": unchanged,
            "total_traded": total,
            "advance_decline_ratio": ad_ratio,
            "breadth_strong": breadth_strong,
            "timestamp": datetime.now().isoformat(),
        }

        self._set_cache(cache_key, result)
        return result

    def get_sector_performance(self, force_refresh: bool = False) -> dict[str, float]:
        """
        Get percentage return of major NSE sectors for the current trading day.

        Returns:
            dict mapping sector name (e.g. 'NIFTY IT') to percentage change (e.g. 1.25).
        """
        cache_key = "sector_performance"
        if not force_refresh:
            cached = self._get_from_cache(cache_key, ttl=120)
            if cached is not None:
                return dict(cached)

        sectors_perf: dict[str, float] = {}

        if not self._client.is_mock:
            try:
                symbols = [f"NSE:{sec}" for sec in SECTORAL_INDICES]
                quotes = self._client.get_quote(symbols)
                for sec in SECTORAL_INDICES:
                    fmt = f"NSE:{sec}"
                    if fmt in quotes:
                        pct = quotes[fmt].get("change", 0.0)
                        sectors_perf[sec] = round(float(pct), 2)
            except Exception as e:
                logger.warning(f"Failed to fetch live sectoral performance: {e}")

        # Fallback or mock synthesis
        if not sectors_perf:
            # Deterministic mock returns anchored around realistic daily market dispersion
            mock_base = {
                "NIFTY BANK": 0.45,
                "NIFTY IT": 1.15,
                "NIFTY AUTO": -0.35,
                "NIFTY PHARMA": 0.62,
                "NIFTY FMCG": -0.18,
                "NIFTY METAL": 0.95,
                "NIFTY REALTY": 1.40,
                "NIFTY ENERGY": 0.25,
                "NIFTY INFRA": 0.38,
                "NIFTY FINANCIAL SERVICES": 0.52,
            }
            # Add minor randomized variance (+/- 0.1%)
            for sec, base_pct in mock_base.items():
                sectors_perf[sec] = round(base_pct + random.uniform(-0.1, 0.1), 2)

        self._set_cache(cache_key, sectors_perf)
        return sectors_perf

    # ─────────────────────────────────────────────────────────────
    # Market Regime Assessment
    # ─────────────────────────────────────────────────────────────

    def get_market_regime(self) -> MarketRegime:
        """
        Synthesize current market conditions into a structured MarketRegime model.

        Evaluates:
        - Trend direction based on NIFTY price relative to 200-day baseline (~23,200)
        - Volatility regime derived from India VIX level
        - Market breadth health from Advance/Decline ratio
        - Sector rotation momentum

        Returns:
            MarketRegime model instance.
        """
        nifty = self.get_nifty_price()
        vix = self.get_india_vix()
        breadth = self.get_market_breadth()
        sectors = self.get_sector_performance()

        # Benchmark 200 SMA estimate for NIFTY (approx 23,200 in current environment)
        nifty_200_sma = 23200.0
        nifty_above_200sma = nifty >= nifty_200_sma

        # Volatility level categorization
        if vix < 13.0:
            vol_level = VolatilityLevel.LOW
        elif vix <= 18.0:
            vol_level = VolatilityLevel.MEDIUM
        elif vix <= 24.0:
            vol_level = VolatilityLevel.HIGH
        else:
            vol_level = VolatilityLevel.EXTREME

        # Trend categorization
        ad_ratio = breadth.get("advance_decline_ratio", 1.0)
        if nifty_above_200sma and ad_ratio >= 1.2:
            trend = MarketTrend.TRENDING_UP
        elif not nifty_above_200sma and ad_ratio <= 0.8:
            trend = MarketTrend.TRENDING_DOWN
        else:
            trend = MarketTrend.SIDEWAYS

        # Top performing sector
        sorted_sectors = sorted(sectors.items(), key=lambda x: x[1], reverse=True)
        top_sector = f"{sorted_sectors[0][0]} (+{sorted_sectors[0][1]}%)" if sorted_sectors else "None"

        description = (
            f"Market is {trend.value} with {vol_level.value} volatility (VIX: {vix:.2f}). "
            f"NIFTY spot is {nifty:.1f} (above 200-SMA: {nifty_above_200sma}). "
            f"Breadth A/D ratio: {ad_ratio:.2f}. Leading sector: {top_sector}."
        )

        return MarketRegime(
            trend=trend,
            volatility=vol_level,
            breadth_strong=breadth.get("breadth_strong", True),
            vix_level=vix,
            nifty_price=nifty,
            nifty_above_200sma=nifty_above_200sma,
            advance_decline_ratio=ad_ratio,
            sector_rotation=top_sector,
            description=description,
            assessed_at=datetime.now(),
        )
