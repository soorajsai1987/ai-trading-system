"""
Unit tests for the Data Layer modules:
- KiteClientWrapper
- MarketDataManager
- HistoricalDataManager
- OptionsChainManager
- FundamentalsProvider
"""
from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from core.models import OptionType, StockFundamentals
from data.fundamentals import FundamentalsProvider
from data.historical_data import HistoricalDataManager
from data.market_data import MarketDataManager
from data.options_chain import OptionsChainManager
from data.zerodha_client import KiteClientWrapper, get_kite_client


# ═════════════════════════════════════════════════════════════════════
# 1. KiteClientWrapper Tests
# ═════════════════════════════════════════════════════════════════════

class TestKiteClientWrapper:
    def test_singleton_pattern(self):
        client1 = get_kite_client()
        client2 = KiteClientWrapper.get_instance()
        assert client1 is client2

    def test_mock_mode_active_by_default(self):
        client = get_kite_client()
        assert client.is_mock is True
        assert client.is_connected is True
        assert client.connect() is True

    def test_get_ltp_and_quotes(self):
        client = get_kite_client()
        symbols = ["RELIANCE", "INFY", "NIFTY 50"]
        ltp_data = client.get_ltp(symbols)

        assert "NSE:RELIANCE" in ltp_data
        assert "NSE:INFY" in ltp_data
        assert "NSE:NIFTY 50" in ltp_data
        assert ltp_data["NSE:RELIANCE"]["last_price"] > 1000
        assert ltp_data["NSE:NIFTY 50"]["last_price"] > 20000

        quote_data = client.get_quote(["RELIANCE"])
        rel_quote = quote_data["NSE:RELIANCE"]
        assert "last_price" in rel_quote
        assert "ohlc" in rel_quote
        assert "depth" in rel_quote
        assert rel_quote["ohlc"]["high"] >= rel_quote["ohlc"]["low"]

    def test_get_margins_and_holdings(self):
        client = get_kite_client()
        margins = client.get_margins()
        assert "equity" in margins
        assert margins["equity"]["net"] == 500_000.0
        assert margins["equity"]["available"]["cash"] > 0

        holdings = client.get_holdings()
        assert isinstance(holdings, list)
        assert len(holdings) >= 3
        assert any(h["tradingsymbol"] == "RELIANCE" for h in holdings)

    def test_place_order_and_history(self):
        client = get_kite_client()
        order_res = client.place_order(
            tradingsymbol="INFY",
            exchange="NSE",
            transaction_type="BUY",
            quantity=10,
            order_type="LIMIT",
            price=1850.0,
            product="CNC",
        )
        assert "order_id" in order_res
        order_id = order_res["order_id"]
        assert order_id.startswith("mock_")

        history = client.get_order_history(order_id)
        assert len(history) > 0
        assert history[0]["status"] == "COMPLETE"
        assert history[0]["filled_quantity"] == 10


# ═════════════════════════════════════════════════════════════════════
# 2. MarketDataManager Tests
# ═════════════════════════════════════════════════════════════════════

class TestMarketDataManager:
    def test_market_prices(self):
        md = MarketDataManager()
        nifty = md.get_nifty_price()
        assert 22_000 < nifty < 26_000

        vix = md.get_india_vix()
        assert 10.0 < vix < 30.0

        rel_price = md.get_stock_price("RELIANCE")
        assert 1100 < rel_price < 1700

    def test_data_freshness_tracking(self):
        md = MarketDataManager()
        md.get_nifty_price()
        assert md.is_data_fresh(max_age_seconds=60) is True
        assert md.is_data_fresh(max_age_seconds=-1) is False

    def test_market_breadth_and_sectors(self):
        md = MarketDataManager()
        breadth = md.get_market_breadth()
        assert "advances" in breadth
        assert "declines" in breadth
        assert "advance_decline_ratio" in breadth
        assert breadth["advances"] + breadth["declines"] + breadth["unchanged"] > 0

        sectors = md.get_sector_performance()
        assert "NIFTY BANK" in sectors
        assert "NIFTY IT" in sectors
        assert isinstance(sectors["NIFTY BANK"], float)

    def test_market_regime_synthesis(self):
        md = MarketDataManager()
        regime = md.get_market_regime()
        assert regime.nifty_price > 0
        assert regime.vix_level > 0
        assert regime.trend in ("TRENDING_UP", "TRENDING_DOWN", "SIDEWAYS")
        assert regime.volatility in ("LOW", "MEDIUM", "HIGH", "EXTREME")
        assert len(regime.description) > 0


# ═════════════════════════════════════════════════════════════════════
# 3. HistoricalDataManager Tests
# ═════════════════════════════════════════════════════════════════════

class TestHistoricalDataManager:
    def test_daily_candles_structure(self):
        hdm = HistoricalDataManager()
        df = hdm.get_daily_candles("RELIANCE", days=100)

        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        expected_cols = ["date", "open", "high", "low", "close", "volume"]
        for col in expected_cols:
            assert col in df.columns

        # Verify OHLC mathematical bounds: High >= max(Open, Close), Low <= min(Open, Close)
        assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-5).all()
        assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-5).all()
        assert (df["volume"] > 0).all()

    def test_intraday_candles(self):
        hdm = HistoricalDataManager()
        df = hdm.get_intraday_candles("INFY", interval="15minute", days=3)

        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert (df["high"] >= df["low"]).all()

    def test_nifty_history_and_caching(self):
        hdm = HistoricalDataManager()
        df1 = hdm.get_nifty_history(days=60)
        df2 = hdm.get_nifty_history(days=60)
        assert len(df1) == len(df2)
        pd.testing.assert_frame_equal(df1, df2)


# ═════════════════════════════════════════════════════════════════════
# 4. OptionsChainManager Tests
# ═════════════════════════════════════════════════════════════════════

class TestOptionsChainManager:
    def test_black_scholes_pricing_and_bounds(self):
        ocm = OptionsChainManager()
        spot = 24000.0
        strike = 24000.0
        dte = 7
        iv = 0.14

        call_price = ocm.calculate_black_scholes_price(spot, strike, dte, iv, OptionType.CE)
        put_price = ocm.calculate_black_scholes_price(spot, strike, dte, iv, OptionType.PE)

        assert call_price > 0
        assert put_price > 0
        # Put-Call Parity: C - P = S - K * exp(-r * T)
        # For S=K=24000, r=0.07, T=7/365, S - K*exp(-r*T) ≈ 32.2 INR
        expected_diff = spot - strike * math.exp(-0.07 * (dte / 365.0))
        assert abs((call_price - put_price) - expected_diff) < 1.0

    def test_greeks_properties(self):
        ocm = OptionsChainManager()
        spot = 24000.0
        strike = 24000.0
        dte = 14
        iv = 0.15

        ce_greeks = ocm.get_greeks(strike, OptionType.CE, spot, dte, iv)
        pe_greeks = ocm.get_greeks(strike, OptionType.PE, spot, dte, iv)

        # Delta bounds
        assert 0.40 < ce_greeks["delta"] < 0.60
        assert -0.60 < pe_greeks["delta"] < -0.40
        # Gamma must be positive and equal
        assert ce_greeks["gamma"] > 0
        assert abs(ce_greeks["gamma"] - pe_greeks["gamma"]) < 1e-6
        # Theta must be negative (time decay)
        assert ce_greeks["theta"] < 0
        assert pe_greeks["theta"] < 0
        # Vega must be positive and equal
        assert ce_greeks["vega"] > 0
        assert abs(ce_greeks["vega"] - pe_greeks["vega"]) < 1e-4

    def test_implied_volatility_inversion(self):
        ocm = OptionsChainManager()
        spot = 24150.0
        strike = 24100.0
        dte = 10
        expected_iv = 0.145

        # Calculate theoretical market price
        premium = ocm.calculate_black_scholes_price(spot, strike, dte, expected_iv, OptionType.CE)

        # Invert to find IV
        recovered_iv = ocm.calculate_iv(premium, spot, strike, dte, OptionType.CE)
        assert abs(recovered_iv - expected_iv) < 0.005

    def test_options_chain_and_pcr_max_pain(self):
        ocm = OptionsChainManager()
        chain = ocm.get_options_chain(num_strikes=21)
        assert len(chain) == 21

        sample_row = chain[len(chain) // 2]
        assert "strike" in sample_row
        assert "ce_ltp" in sample_row
        assert "pe_ltp" in sample_row
        assert "ce_delta" in sample_row
        assert "pe_delta" in sample_row
        assert sample_row["ce_oi"] > 0
        assert sample_row["pe_oi"] > 0

        pcr = ocm.get_pcr()
        assert 0.5 < pcr < 2.0

        max_pain = ocm.get_max_pain()
        assert 22_000 < max_pain < 26_000


# ═════════════════════════════════════════════════════════════════════
# 5. FundamentalsProvider Tests
# ═════════════════════════════════════════════════════════════════════

class TestFundamentalsProvider:
    def test_all_20_stocks_present(self):
        fp = FundamentalsProvider()
        expected_stocks = [
            "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "BAJFINANCE",
            "HINDUNILVR", "ITC", "KOTAKBANK", "LT", "ASIANPAINT", "TITAN",
            "NESTLEIND", "BHARTIARTL", "WIPRO", "SBIN", "MARUTI", "SUNPHARMA",
            "ULTRACEMCO", "DRREDDY",
        ]
        all_funds = fp.get_all_fundamentals()
        symbols = [s.symbol for s in all_funds]

        assert len(all_funds) == 20
        for exp in expected_stocks:
            assert exp in symbols
            stock = fp.get_stock_fundamentals(exp)
            assert stock is not None
            assert stock.market_cap_cr is not None
            assert stock.roe_pct is not None
            assert stock.pe_ratio is not None

    def test_screening_filters_qualify_and_reject(self):
        fp = FundamentalsProvider()

        # Strict Quality Compounder Screen:
        # ROE >= 20%, D/E <= 0.1, Profit Growth >= 8%, Positive Cash Flow
        quality_screen = {
            "min_roe_pct": 20.0,
            "max_debt_equity": 0.10,
            "min_profit_growth_3y_pct": 8.0,
            "require_positive_cashflow": True,
        }
        passed = fp.get_screened_stocks(quality_screen)
        passed_symbols = [s.symbol for s in passed]

        # TCS, INFY, ITC, DRREDDY should comfortably pass
        assert "TCS" in passed_symbols
        assert "INFY" in passed_symbols
        assert "ITC" in passed_symbols
        assert "DRREDDY" in passed_symbols

        # Non-qualifiers should be rejected:
        # WIPRO has negative profit growth (-2.1%)
        assert "WIPRO" not in passed_symbols
        # BHARTIARTL has high D/E (1.45)
        assert "BHARTIARTL" not in passed_symbols
        # RELIANCE has ROE 9.6% (< 20%)
        assert "RELIANCE" not in passed_symbols
        # ULTRACEMCO has ROE 13.2% (< 20%)
        assert "ULTRACEMCO" not in passed_symbols

    def test_promoter_pledge_filter(self):
        fp = FundamentalsProvider()
        # ASIANPAINT has 7.2% pledge, so setting max_promoter_pledge_pct=5.0 should exclude it
        passed = fp.get_screened_stocks({"max_promoter_pledge_pct": 5.0})
        symbols = [s.symbol for s in passed]
        assert "ASIANPAINT" not in symbols
        assert "TCS" in symbols  # 0% pledge
