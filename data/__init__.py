"""
Data layer package for the AI Trading Intelligence System.

Provides market data acquisition, Zerodha Kite Connect integration,
historical OHLCV data management, NIFTY options chain analytics,
and fundamental stock screening data.
"""
from __future__ import annotations

from data.fundamentals import FundamentalsProvider
from data.historical_data import HistoricalDataManager
from data.kotak_client import KotakNeoClientWrapper, get_kotak_client
from data.market_data import MarketDataManager
from data.options_chain import OptionsChainManager
from data.zerodha_client import KiteClientWrapper, get_kite_client

__all__ = [
    "KiteClientWrapper",
    "get_kite_client",
    "KotakNeoClientWrapper",
    "get_kotak_client",
    "MarketDataManager",
    "HistoricalDataManager",
    "OptionsChainManager",
    "FundamentalsProvider",
]
