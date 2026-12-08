"""
GetMarket Strength (India) Quantitative Engine.

Implements getmarketstrength.com/#india analytics for NSE equities and indices:
- 5 Broad NSE Indices: Nifty 50, Nifty Bank, Nifty 500, Nifty Midcap 150, Nifty Smallcap 250
- Market Pulse Breadth (% > 50-DMA, % > 200-DMA, Advances/Declines, 52W Highs/Lows)
- Weinstein Stage 1-4 & Minervini 8/8 Trend Template scoring
- IBD/RS Rating (1-99), RS Rank Delta, RS Line vs Nifty & RS Line New Highs
- 8 Ready-Made Scan Board Presets (Darvas Box, VCP, Cup with Handle, Pocket Pivots,
  Near Breakout, RS Line New Highs, Trend Template Leaders, Just Entered Stage 2)
- Sector Rotation (RRG) with multi-week trailing tails
- 4 Point-in-Time Strategy Backtests (Trend Pullback, Breakout, Early Leader, Momentum)
"""
from __future__ import annotations

import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import (
    Exchange,
    Product,
    StrategySource,
    TradeDirection,
    TradeProposal,
    generate_id,
)
from data.zerodha_client import DEFAULT_MOCK_PRICES


IST_TZ = timezone(timedelta(hours=5, minutes=30))
_GMS_LOCK = threading.Lock()
_GMS_CACHE: dict[str, tuple[float, dict[str, pd.DataFrame]]] = {}
_GMS_TTL = 1800.0
_DISK_CACHE_TTL = 14400.0  # 4 hours
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_NIFTY500_CSV = _PROJECT_ROOT / "data" / "nifty500_constituents.csv"
_DISK_CACHE_PATH = _PROJECT_ROOT / "data_cache" / "gms_nifty500_2y.pkl"
_YF_SYMBOL_ALIASES: dict[str, str] = {
    "HEGRAPHITE": "HEG.NS",
}
_NIFTY500_META_CACHE: dict[str, tuple[str, str]] | None = None


class WeinsteinStage(str, Enum):
    STAGE_1 = "Stage 1"
    STAGE_2 = "Stage 2"
    STAGE_3 = "Stage 3"
    STAGE_4 = "Stage 4"


class RotationQuadrant(str, Enum):
    LEADING = "Leading"
    IMPROVING = "Improving"
    WEAKENING = "Weakening"
    LAGGING = "Lagging"


class IndexQuoteCard(BaseModel):
    name: str
    ticker: str
    price: float
    change_1d_pct: float


class MarketPulseBreadth(BaseModel):
    stocks_ranked: int
    advancing: int
    declining: int
    pct_above_50dma: float
    pct_above_200dma: float
    new_52w_highs: int
    new_52w_lows: int
    regime_label: str
    as_of_date: str


class StockStrengthRow(BaseModel):
    symbol: str
    company_name: str
    sector: str
    close: float
    change_1d_pct: float
    return_1m_pct: float
    return_3m_pct: float
    from_52w_high_pct: float
    rs_rating: int = Field(ge=1, le=99)
    rs_delta: int = 0
    stage: WeinsteinStage
    trend_template_score: int = Field(ge=0, le=8)
    rs_line_new_high: bool = False
    pocket_pivot: bool = False
    darvas_box: bool = False
    vcp_setup: bool = False
    cup_with_handle: bool = False
    near_breakout: bool = False
    just_entered_stage_2: bool = False
    near_52w_high_flag: bool = False
    flags: list[str] = Field(default_factory=list)
    sparkline_6m: list[float] = Field(default_factory=list)


class ScanBoardCard(BaseModel):
    name: str
    category: str  # "Breakout" or "Trend"
    filter_rule: str
    description: str
    match_count: int
    matching_symbols: list[str]
    top_rs_symbols: list[str]


class SectorStrengthCard(BaseModel):
    sector: str
    rs_rating: int
    stage_2_pct: float
    quadrant: RotationQuadrant
    rs_ratio: float
    rs_momentum: float
    return_3m_pct: float
    top_stock: str
    stock_count: int
    trail_points: list[dict[str, float]] = Field(default_factory=list)


class StrategyBacktestReport(BaseModel):
    strategy_name: str
    description: str
    rules: list[str]
    total_trades: int
    cagr_pct: float
    nifty_cagr_pct: float
    win_rate_pct: float
    profit_factor: float
    max_drawdown_pct: float
    avg_return_pct: float
    avg_holding_days: float
    total_return_pct: float
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    yearly_comparison: list[dict[str, Any]] = Field(default_factory=list)


# 5 Broad NSE Indices from GetMarket Strength "Market today"
GMS_INDICES: dict[str, tuple[str, float]] = {
    "Nifty 50": ("^NSEI", 25670.00),
    "Nifty Bank": ("^NSEBANK", 63785.55),
    "Nifty 500": ("^CRSLDX", 24054.30),
    "Nifty Midcap 150": ("NIFTYMIDCAP150.NS", 22715.55),
    "Nifty Smallcap 250": ("NIFTYSMLCAP250.NS", 18015.30),
}

# Liquid NSE equity universe grouped by broad Indian sectors
GMS_STOCK_META: dict[str, tuple[str, str]] = {
    "RELIANCE": ("Reliance Industries Ltd.", "Energy & Oil"),
    "TCS": ("Tata Consultancy Services", "IT Services"),
    "INFY": ("Infosys Ltd.", "IT Services"),
    "PERSISTENT": ("Persistent Systems Ltd.", "IT Services"),
    "WIPRO": ("Wipro Ltd.", "IT Services"),
    "HDFCBANK": ("HDFC Bank Ltd.", "Financial Services"),
    "ICICIBANK": ("ICICI Bank Ltd.", "Financial Services"),
    "SBIN": ("State Bank of India", "Financial Services"),
    "AXISBANK": ("Axis Bank Ltd.", "Financial Services"),
    "KOTAKBANK": ("Kotak Mahindra Bank", "Financial Services"),
    "BAJFINANCE": ("Bajaj Finance Ltd.", "Financial Services"),
    "PNB": ("Punjab National Bank", "Financial Services"),
    "BHARTIARTL": ("Bharti Airtel Ltd.", "Telecom & Media"),
    "CUPID": ("Cupid Ltd.", "Healthcare"),
    "SUNPHARMA": ("Sun Pharmaceutical Ind.", "Healthcare"),
    "DRREDDY": ("Dr. Reddy's Laboratories", "Healthcare"),
    "GLENMARK": ("Glenmark Pharmaceuticals", "Healthcare"),
    "MARUTI": ("Maruti Suzuki India", "Automobile & Auto"),
    "M&M": ("Mahindra & Mahindra", "Automobile & Auto"),
    "BAJAJ-AUTO": ("Bajaj Auto Ltd.", "Automobile & Auto"),
    "SANSERA": ("Sansera Engineering Ltd.", "Automobile & Auto"),
    "GREAVESCOT": ("Greaves Cotton Ltd.", "Automobile & Auto"),
    "HYUNDAI": ("Hyundai Motor India", "Automobile & Auto"),
    "LT": ("Larsen & Toubro Ltd.", "Capital Goods"),
    "HAL": ("Hindustan Aeronautics", "Capital Goods"),
    "BEL": ("Bharat Electronics Ltd.", "Capital Goods"),
    "POLYCAB": ("Polycab India Ltd.", "Capital Goods"),
    "APARINDS": ("Apar Industries Ltd.", "Capital Goods"),
    "MTARTECH": ("MTAR Technologies Ltd.", "Capital Goods"),
    "DIXON": ("Dixon Technologies", "Capital Goods"),
    "WELSPUNLIV": ("Welspun Living Ltd.", "Textiles"),
    "TRENT": ("Trent Ltd.", "Consumer Services"),
    "TITAN": ("Titan Company Ltd.", "Consumer Services"),
    "ETERNAL": ("Eternal Ltd.", "Consumer Services"),
    "SWIGGY": ("Swiggy Ltd.", "Consumer Services"),
    "INDIGO": ("InterGlobe Aviation", "Services"),
    "ITC": ("ITC Ltd.", "FMCG"),
    "HINDUNILVR": ("Hindustan Unilever Ltd.", "FMCG"),
    "NESTLEIND": ("Nestle India Ltd.", "FMCG"),
    "ASIANPAINT": ("Asian Paints Ltd.", "Consumer Durables"),
    "ULTRACEMCO": ("UltraTech Cement Ltd.", "Materials & Chemicals"),
    "NEOGEN": ("Neogen Chemicals Ltd.", "Materials & Chemicals"),
    "AETHER": ("Aether Industries Ltd.", "Materials & Chemicals"),
    "NTPC": ("NTPC Ltd.", "Power & Utilities"),
    "POWERGRID": ("Power Grid Corp.", "Power & Utilities"),
    "WAAREEENER": ("Waaree Energies Ltd.", "Power & Utilities"),
    "STLTECH": ("Sterlite Technologies", "Telecom & Media"),
}


def load_nifty500_meta() -> dict[str, tuple[str, str]]:
    """
    Load full Nifty 500 constituents (symbol -> (company_name, industry))
    from data/nifty500_constituents.csv, falling back to GMS_STOCK_META.
    """
    global _NIFTY500_META_CACHE
    if _NIFTY500_META_CACHE is not None:
        return _NIFTY500_META_CACHE

    if _NIFTY500_CSV.exists():
        try:
            df = pd.read_csv(_NIFTY500_CSV)
            meta: dict[str, tuple[str, str]] = {}
            for _, row in df.iterrows():
                sym = str(row.get("Symbol", "")).strip().upper()
                if not sym or sym.startswith("DUMMY"):
                    continue
                comp = str(row.get("Company Name", sym)).strip()
                ind = str(row.get("Industry", "NSE Equities")).strip()
                meta[sym] = (comp, ind)
            if meta:
                _NIFTY500_META_CACHE = meta
                return _NIFTY500_META_CACHE
        except Exception:
            pass

    _NIFTY500_META_CACHE = dict(GMS_STOCK_META)
    return _NIFTY500_META_CACHE


class GetMarketStrengthEngine:
    """
    Quantitative market breadth, relative strength ranking, scan board,
    RRG rotation, and systematic strategy backtesting engine.
    """

    @staticmethod
    def _is_test_env() -> bool:
        return bool(os.environ.get("PYTEST_CURRENT_TEST"))

    @classmethod
    def fetch_live_histories(
        cls,
        force_refresh: bool = False,
        allow_network: bool = True,
        period: str = "2y",
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], bool]:
        """
        Fetch 2y daily bars for the 5 broad NSE indices and all Nifty 500 stocks.
        Uses memory + disk caching so 500-stock loads are instant after first fetch.
        Returns (index_histories, stock_histories, is_live).
        """
        universe_meta = load_nifty500_meta()
        now = time.time()
        cache_key = f"gms:{period}:{len(universe_meta)}"

        def _split_fetched(all_data: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
            i_map = {k: all_data[v[0]].copy() for k, v in GMS_INDICES.items() if v[0] in all_data}
            s_map: dict[str, pd.DataFrame] = {}
            for sym in universe_meta:
                tk = _YF_SYMBOL_ALIASES.get(sym, f"{sym}.NS")
                if tk in all_data:
                    s_map[sym] = all_data[tk].copy()
            return i_map, s_map

        if not force_refresh:
            with _GMS_LOCK:
                cached = _GMS_CACHE.get(cache_key)
                if cached and (now - cached[0]) <= _GMS_TTL:
                    idx_map, stk_map = _split_fetched(cached[1])
                    if idx_map and len(stk_map) >= 100:
                        return idx_map, stk_map, True

            # Check local disk cache if outside pytest
            if not cls._is_test_env() and _DISK_CACHE_PATH.exists():
                try:
                    age = now - _DISK_CACHE_PATH.stat().st_mtime
                    if age <= _DISK_CACHE_TTL:
                        with open(_DISK_CACHE_PATH, "rb") as f:
                            disk_data = pickle.load(f)
                        if isinstance(disk_data, dict) and len(disk_data) >= 100:
                            with _GMS_LOCK:
                                _GMS_CACHE[cache_key] = (now, disk_data)
                            idx_map, stk_map = _split_fetched(disk_data)
                            if idx_map and len(stk_map) >= 100:
                                return idx_map, stk_map, True
                except Exception:
                    pass

        idx_tickers = [v[0] for v in GMS_INDICES.values()]
        stk_tickers = [_YF_SYMBOL_ALIASES.get(s, f"{s}.NS") for s in universe_meta]
        all_tickers = list(dict.fromkeys(idx_tickers + stk_tickers))

        fetched: dict[str, pd.DataFrame] = {}
        is_live = False

        if allow_network and not cls._is_test_env():
            try:
                with httpx.Client(
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                    timeout=10.0,
                    follow_redirects=True,
                    limits=httpx.Limits(max_connections=40, max_keepalive_connections=30),
                ) as client:
                    def _fetch_one(tk: str) -> tuple[str, pd.DataFrame]:
                        try:
                            resp = client.get(
                                f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}",
                                params={"range": period, "interval": "1d"},
                            )
                            if resp.status_code != 200:
                                return tk, pd.DataFrame()
                            res = (resp.json().get("chart") or {}).get("result") or []
                            if not res:
                                return tk, pd.DataFrame()
                            item = res[0]
                            ts_list = item.get("timestamp") or []
                            quotes = (item.get("indicators") or {}).get("quote") or []
                            if not ts_list or not quotes:
                                return tk, pd.DataFrame()
                            q = quotes[0]
                            rows = []
                            for i, ts_val in enumerate(ts_list):
                                o = q["open"][i] if i < len(q.get("open", [])) else None
                                h = q["high"][i] if i < len(q.get("high", [])) else None
                                l = q["low"][i] if i < len(q.get("low", [])) else None
                                c = q["close"][i] if i < len(q.get("close", [])) else None
                                v = q["volume"][i] if i < len(q.get("volume", [])) else 0
                                if None in (o, h, l, c):
                                    continue
                                dt = datetime.fromtimestamp(int(ts_val), tz=timezone.utc).astimezone(IST_TZ).replace(tzinfo=None)
                                rows.append({
                                    "timestamp": dt,
                                    "open": round(float(o), 2),
                                    "high": round(float(h), 2),
                                    "low": round(float(l), 2),
                                    "close": round(float(c), 2),
                                    "volume": int(v) if v is not None else 0,
                                })
                            df = pd.DataFrame(rows)
                            if not df.empty:
                                df = df.sort_values("timestamp").reset_index(drop=True)
                            return tk, df
                        except Exception:
                            return tk, pd.DataFrame()

                    with ThreadPoolExecutor(max_workers=24) as pool:
                        for tk, df in pool.map(_fetch_one, all_tickers):
                            if not df.empty and len(df) >= 30:
                                fetched[tk] = df

                if fetched:
                    is_live = True
                    with _GMS_LOCK:
                        _GMS_CACHE[cache_key] = (now, {k: v.copy() for k, v in fetched.items()})
                    try:
                        _DISK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                        with open(_DISK_CACHE_PATH, "wb") as f:
                            pickle.dump(fetched, f)
                    except Exception:
                        pass
            except Exception:
                pass

        idx_map: dict[str, pd.DataFrame] = {}
        for name, (tk, base_p) in GMS_INDICES.items():
            idx_map[name] = fetched[tk] if tk in fetched else cls._synthetic_series(name, base_p, 360)

        stk_map: dict[str, pd.DataFrame] = {}
        for sym in universe_meta:
            tk = _YF_SYMBOL_ALIASES.get(sym, f"{sym}.NS")
            if tk in fetched:
                stk_map[sym] = fetched[tk]
            elif not is_live:
                stk_map[sym] = cls._synthetic_series(sym, DEFAULT_MOCK_PRICES.get(sym, 850.0), 360)

        return idx_map, stk_map, is_live

    @staticmethod
    def _synthetic_series(symbol: str, base_price: float, days: int = 360) -> pd.DataFrame:
        seed = abs(hash(symbol)) % 50000
        rng = np.random.default_rng(seed)
        rets = rng.normal(0.0005, 0.017, days)
        closes = base_price * np.exp(np.cumsum(rets))
        closes = closes * (base_price / closes[-1])
        dates = [datetime.now() - timedelta(days=days - i) for i in range(days)]
        opens = np.roll(closes, 1)
        opens[0] = closes[0] * 0.995
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.015, days))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.015, days))
        vols = rng.integers(250_000, 3_200_000, days)
        return pd.DataFrame({
            "timestamp": dates,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": vols,
        })

    @staticmethod
    def _compute_weighted_rs_ranks(
        stock_histories: dict[str, pd.DataFrame],
        lookback_offset: int = 0,
    ) -> dict[str, int]:
        """Compute 1-99 IBD-style RS Rating across universe (optionally shifted N days back)."""
        scores: dict[str, float] = {}
        for sym, df in stock_histories.items():
            if df is None or len(df) <= lookback_offset + 25:
                continue
            end_idx = len(df) - lookback_offset
            c_arr = df["close"].to_numpy(dtype=np.float64)[:end_idx]
            n = len(c_arr)
            c_last = float(c_arr[-1])

            def _r(lb: int) -> float:
                idx = max(0, n - 1 - lb)
                b = float(c_arr[idx])
                return ((c_last - b) / b) * 100.0 if b > 0 else 0.0

            scores[sym] = 0.4 * _r(63) + 0.2 * _r(126) + 0.2 * _r(189) + 0.2 * _r(252)

        if not scores:
            return {}
        ordered = sorted(scores.keys(), key=lambda s: scores[s])
        total = len(ordered)
        ranks: dict[str, int] = {}
        for idx, sym in enumerate(ordered):
            pct = 1.0 + (idx / max(1, total - 1)) * 98.0 if total > 1 else 50.0
            ranks[sym] = int(round(pct))
        return ranks

    @staticmethod
    def _evaluate_trend_template(closes: pd.Series | np.ndarray, highs: pd.Series | np.ndarray, lows: pd.Series | np.ndarray) -> int:
        """Score Minervini 8-point Trend Template (0..8)."""
        c_arr = closes.to_numpy(dtype=np.float64) if isinstance(closes, pd.Series) else np.asarray(closes, dtype=np.float64)
        h_arr = highs.to_numpy(dtype=np.float64) if isinstance(highs, pd.Series) else np.asarray(highs, dtype=np.float64)
        l_arr = lows.to_numpy(dtype=np.float64) if isinstance(lows, pd.Series) else np.asarray(lows, dtype=np.float64)
        n = len(c_arr)
        c = float(c_arr[-1])
        s50 = float(c_arr[max(0, n - 50):].mean())
        s150 = float(c_arr[max(0, n - 150):].mean())
        s200 = float(c_arr[max(0, n - 200):].mean())
        prev_end = max(1, n - 20)
        s200_prev = float(c_arr[max(0, prev_end - 200):prev_end].mean())
        high_52w = float(h_arr[max(0, n - 252):].max())
        low_52w = float(l_arr[max(0, n - 252):].min())

        checks = (
            c > s150,
            c > s200,
            s150 > s200,
            s200 > s200_prev,
            s50 > s150,
            s50 > s200,
            c >= low_52w * 1.30,
            c >= high_52w * 0.75,
        )
        return sum(1 for ok in checks if ok)

    @staticmethod
    def _classify_stage(closes: pd.Series | np.ndarray, rs_rating: int) -> tuple[WeinsteinStage, bool]:
        """Assign Weinstein Stage 1-4 and check if Stage 2 started within last 5 sessions."""
        c_arr = closes.to_numpy(dtype=np.float64) if isinstance(closes, pd.Series) else np.asarray(closes, dtype=np.float64)
        n = len(c_arr)

        def _stage_at(idx: int) -> WeinsteinStage:
            end = idx + 1
            c = float(c_arr[idx])
            s150 = float(c_arr[max(0, end - 150):end].mean())
            s200 = float(c_arr[max(0, end - 200):end].mean())
            prev_end = max(1, end - 20)
            s200_prev = float(c_arr[max(0, prev_end - 200):prev_end].mean())
            if c > s150 and c > s200 and s200 >= s200_prev * 0.995:
                return WeinsteinStage.STAGE_2
            if c < s150 and c < s200 and s200 <= s200_prev * 1.002:
                return WeinsteinStage.STAGE_4
            if c >= s150 * 0.96 and rs_rating >= 45:
                return WeinsteinStage.STAGE_1
            return WeinsteinStage.STAGE_3

        curr_stage = _stage_at(n - 1)
        just_entered = False
        if curr_stage == WeinsteinStage.STAGE_2 and n > 6:
            prior_stage = _stage_at(n - 6)
            just_entered = prior_stage != WeinsteinStage.STAGE_2
        return curr_stage, just_entered

    def analyze_market(
        self,
        index_histories: dict[str, pd.DataFrame],
        stock_histories: dict[str, pd.DataFrame],
        meta_map: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Compute complete GetMarket Strength state:
        - Index cards
        - Market breadth snapshot
        - Stock strength table
        - 8 Scan Board presets
        - Sector Rotation cards with 3-week RRG tails
        """
        meta = meta_map or load_nifty500_meta()
        nifty_df = index_histories.get("Nifty 50")
        nifty_closes = nifty_df["close"].astype(float).reset_index(drop=True) if nifty_df is not None and not nifty_df.empty else None
        nifty_arr = nifty_df["close"].to_numpy(dtype=np.float64) if nifty_df is not None and not nifty_df.empty else None

        # 1. Index Cards
        index_cards: list[IndexQuoteCard] = []
        for idx_name, (tk, fallback_p) in GMS_INDICES.items():
            df_i = index_histories.get(idx_name)
            if df_i is not None and len(df_i) >= 2:
                c_now = float(df_i["close"].iloc[-1])
                c_prev = float(df_i["close"].iloc[-2])
                chg = round(((c_now - c_prev) / max(1e-6, c_prev)) * 100.0, 2)
                index_cards.append(IndexQuoteCard(name=idx_name, ticker=tk, price=round(c_now, 2), change_1d_pct=chg))
            else:
                index_cards.append(IndexQuoteCard(name=idx_name, ticker=tk, price=fallback_p, change_1d_pct=0.0))

        # 2. RS Ranks now & 5 sessions ago
        rs_now = self._compute_weighted_rs_ranks(stock_histories, lookback_offset=0)
        rs_5d_ago = self._compute_weighted_rs_ranks(stock_histories, lookback_offset=5)

        stocks: list[StockStrengthRow] = []
        above_50_cnt = 0
        above_200_cnt = 0
        adv_cnt = 0
        dec_cnt = 0
        new_52h_cnt = 0
        new_52l_cnt = 0
        latest_date_str = datetime.now().strftime("%d %b %Y")
        parsed_date = False

        for sym, df in stock_histories.items():
            if df is None or len(df) < 30:
                continue
            closes = df["close"].to_numpy(dtype=np.float64)
            opens = df["open"].to_numpy(dtype=np.float64)
            highs = df["high"].to_numpy(dtype=np.float64)
            lows = df["low"].to_numpy(dtype=np.float64)
            volumes = df["volume"].to_numpy(dtype=np.float64)
            n = len(closes)

            if not parsed_date and "timestamp" in df.columns:
                latest_date_str = pd.Timestamp(df["timestamp"].iloc[-1]).strftime("%d %b %Y")
                parsed_date = True

            ltp = float(closes[-1])
            prev_c = float(closes[-2])
            c_1m = float(closes[max(0, n - 22)])
            c_3m = float(closes[max(0, n - 64)])
            chg_1d = round(((ltp - prev_c) / max(1e-6, prev_c)) * 100.0, 2)
            ret_1m = round(((ltp - c_1m) / max(1e-6, c_1m)) * 100.0, 2)
            ret_3m = round(((ltp - c_3m) / max(1e-6, c_3m)) * 100.0, 2)

            sma50 = float(closes[max(0, n - 50):].mean())
            sma200 = float(closes[max(0, n - 200):].mean())
            if ltp > sma50:
                above_50_cnt += 1
            if ltp > sma200:
                above_200_cnt += 1
            if chg_1d > 0:
                adv_cnt += 1
            elif chg_1d < 0:
                dec_cnt += 1

            high_52w = float(highs[max(0, n - 252):].max())
            low_52w = float(lows[max(0, n - 252):].min())
            from_high = round(((ltp - high_52w) / max(1e-6, high_52w)) * 100.0, 2)
            if float(highs[-1]) >= high_52w * 0.998:
                new_52h_cnt += 1
            if float(lows[-1]) <= low_52w * 1.002:
                new_52l_cnt += 1

            rs_val = rs_now.get(sym, 50)
            rs_delta = rs_val - rs_5d_ago.get(sym, rs_val)
            stage, just_st2 = self._classify_stage(closes, rs_val)
            tt_score = self._evaluate_trend_template(closes, highs, lows)

            # RS Line New High check vs Nifty 50 (NumPy aligned tail)
            rs_line_new_high = False
            if nifty_arr is not None and len(nifty_arr) >= 30:
                k = min(n, len(nifty_arr))
                if k >= 30:
                    b_slice = nifty_arr[-k:]
                    s_slice = closes[-k:]
                    valid = b_slice > 0
                    if int(valid.sum()) >= 30:
                        rs_line = s_slice[valid] / b_slice[valid]
                        rs_52h = float(rs_line[max(0, len(rs_line) - 252):-5].max()) if len(rs_line) > 10 else float(rs_line.max())
                        rs_line_new_high = bool(float(rs_line[-5:].max()) > rs_52h)

            # Scan signals
            # 1) Pocket Pivot: up day on volume exceeding max down-day volume in last 10 bars
            pocket_pivot = False
            if n >= 12 and chg_1d > 0:
                down_mask = closes[-11:-1] < opens[-11:-1]
                if np.any(down_mask):
                    max_down_vol = float(volumes[-11:-1][down_mask].max())
                    if max_down_vol > 0 and float(volumes[-1]) > max_down_vol and ltp >= sma50 * 0.97:
                        pocket_pivot = True

            # 2) Darvas Box Breakout: tight 20d box broken in last 3 bars on above-median vol
            box_high = float(highs[max(0, n - 25):-3].max()) if n > 25 else float(highs[:-1].max())
            box_low = float(lows[max(0, n - 25):-3].min()) if n > 25 else float(lows[:-1].min())
            box_depth = ((box_high - box_low) / max(1e-6, box_high)) * 100.0
            med_vol = float(np.median(volumes[max(0, n - 21):-1])) if n > 2 else float(volumes[-1])
            darvas_box = bool(
                rs_val >= 70
                and box_depth <= 18.0
                and ltp > box_high
                and float(volumes[-3:].max()) >= med_vol * 1.2
            )

            # 3) VCP setup: contracting ATR in 2nd half of recent 35 bars
            start_tr = max(0, n - 35)
            h_tr = highs[start_tr:]
            l_tr = lows[start_tr:]
            c_tr = closes[start_tr:]
            prev_c_tr = closes[max(0, start_tr - 1):n - 1]
            if len(prev_c_tr) < len(c_tr):
                prev_c_tr = np.concatenate(([c_tr[0]], prev_c_tr))
            tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - prev_c_tr), np.abs(l_tr - prev_c_tr)))
            tr_pct = (tr / np.maximum(1e-6, c_tr)) * 100.0
            half = max(3, len(tr_pct) // 2)
            atr_ratio = float(tr_pct[half:].mean()) / max(1e-4, float(tr_pct[:half].mean()))
            vcp_setup = bool(rs_val >= 70 and ltp > sma50 and atr_ratio <= 0.88 and from_high >= -22.0)

            # 4) Cup with handle: mid pullback 10-35% from 120d high, tight right side (<12%)
            cup_high = float(highs[max(0, n - 120):-15].max()) if n > 40 else high_52w
            cup_low = float(lows[max(0, n - 90):-10].min()) if n > 40 else low_52w
            cup_depth = ((cup_high - cup_low) / max(1e-6, cup_high)) * 100.0
            handle_high = float(highs[-15:-1].max()) if n > 15 else ltp
            handle_low = float(lows[-15:-1].min()) if n > 15 else ltp
            handle_depth = ((handle_high - handle_low) / max(1e-6, handle_high)) * 100.0
            cup_with_handle = bool(
                rs_val >= 60
                and 10.0 <= cup_depth <= 38.0
                and handle_depth <= 12.0
                and ltp >= handle_high * 0.96
            )

            # 5) Near breakout: within 3.5% below 30-day high
            hi_30 = float(highs[max(0, n - 31):-1].max())
            near_breakout = bool(rs_val >= 80 and -3.5 <= ((ltp - hi_30) / max(1e-6, hi_30)) * 100.0 <= 0.5)

            near_52w_flag = from_high >= -5.0
            flags: list[str] = []
            if rs_line_new_high:
                flags.append("RS↑")
            if pocket_pivot:
                flags.append("PP")
            if darvas_box:
                flags.append("Box")
            if near_52w_flag:
                flags.append("52W")
            if tt_score == 8:
                flags.append("TT 8")

            # Normalize 6-month (~126 trading days) sparkline
            sp = closes[max(0, n - 126):]
            comp_name, sector_name = meta.get(sym, (sym, "NSE Equities"))

            stocks.append(
                StockStrengthRow(
                    symbol=sym,
                    company_name=comp_name,
                    sector=sector_name,
                    close=round(ltp, 2),
                    change_1d_pct=chg_1d,
                    return_1m_pct=ret_1m,
                    return_3m_pct=ret_3m,
                    from_52w_high_pct=from_high,
                    rs_rating=rs_val,
                    rs_delta=rs_delta,
                    stage=stage,
                    trend_template_score=tt_score,
                    rs_line_new_high=rs_line_new_high,
                    pocket_pivot=pocket_pivot,
                    darvas_box=darvas_box,
                    vcp_setup=vcp_setup,
                    cup_with_handle=cup_with_handle,
                    near_breakout=near_breakout,
                    just_entered_stage_2=just_st2,
                    near_52w_high_flag=near_52w_flag,
                    flags=flags,
                    sparkline_6m=[round(float(x), 2) for x in sp],
                )
            )

        stocks.sort(key=lambda s: s.rs_rating, reverse=True)
        total_n = max(1, len(stocks))
        pct_50 = round((above_50_cnt / total_n) * 100.0, 1)
        pct_200 = round((above_200_cnt / total_n) * 100.0, 1)
        regime = "Bullish" if pct_50 >= 60.0 else ("Bearish" if pct_50 < 40.0 else "Neutral")

        breadth = MarketPulseBreadth(
            stocks_ranked=len(stocks),
            advancing=adv_cnt,
            declining=dec_cnt,
            pct_above_50dma=pct_50,
            pct_above_200dma=pct_200,
            new_52w_highs=new_52h_cnt,
            new_52w_lows=new_52l_cnt,
            regime_label=regime,
            as_of_date=latest_date_str,
        )

        scan_board = self._build_scan_board(stocks)
        sectors = self._compute_sector_cards(stocks, stock_histories, nifty_closes)

        return {
            "indices": index_cards,
            "breadth": breadth,
            "stocks": stocks,
            "scan_board": scan_board,
            "sectors": sectors,
        }

    @staticmethod
    def _build_scan_board(stocks: list[StockStrengthRow]) -> list[ScanBoardCard]:
        """Build the 8 ready-made scans matching getmarketstrength.com Today's Scan Board."""
        defs = [
            ("Darvas box breakouts", "Breakout", "RS ≥ 70", "Price clearing a tight multi-week consolidation box on expanding volume.", lambda s: s.darvas_box and s.rs_rating >= 70),
            ("VCP setups", "Breakout", "RS ≥ 70", "Mark Minervini Volatility Contraction Pattern with tightening ATR.", lambda s: s.vcp_setup and s.rs_rating >= 70),
            ("Cup with handle", "Breakout", "RS ≥ 60", "Rounded intermediate base with shallow tight handle near highs.", lambda s: s.cup_with_handle and s.rs_rating >= 60),
            ("Pocket pivots", "Breakout", "RS ≥ 70", "Accumulation day whose volume exceeds prior 10-day down-day peaks.", lambda s: s.pocket_pivot and s.rs_rating >= 70),
            ("Near breakout", "Breakout", "RS ≥ 80", "Top-RS leaders coiled within 3.5% of their 30-day breakout lid.", lambda s: s.near_breakout and s.rs_rating >= 80),
            ("RS line new highs", "Trend", "RS ≥ 70", "Relative Strength line vs Nifty 50 hitting a new 52-week peak.", lambda s: s.rs_line_new_high and s.rs_rating >= 70),
            ("Trend template leaders", "Trend", "RS ≥ 80", "Passing all 8/8 Minervini Trend Template moving-average checks.", lambda s: s.trend_template_score == 8 and s.rs_rating >= 80),
            ("Just entered Stage 2", "Trend", "RS ≥ 50", "Newly advancing above rising 150-SMA & 200-SMA in last 5 sessions.", lambda s: s.just_entered_stage_2 and s.rs_rating >= 50),
        ]
        cards: list[ScanBoardCard] = []
        for name, cat, rule, desc, pred in defs:
            matched = [s for s in stocks if pred(s)]
            matched.sort(key=lambda x: x.rs_rating, reverse=True)
            cards.append(
                ScanBoardCard(
                    name=name,
                    category=cat,
                    filter_rule=rule,
                    description=desc,
                    match_count=len(matched),
                    matching_symbols=[m.symbol for m in matched],
                    top_rs_symbols=[m.symbol for m in matched[:3]],
                )
            )
        return cards

    @staticmethod
    def _compute_sector_cards(
        stocks: list[StockStrengthRow],
        stock_histories: dict[str, pd.DataFrame],
        nifty_closes: pd.Series | None,
    ) -> list[SectorStrengthCard]:
        """Group universe by sector and compute RRG coordinates + 9-week trailing tails."""
        by_sector: dict[str, list[StockStrengthRow]] = {}
        for s in stocks:
            by_sector.setdefault(s.sector, []).append(s)

        cards: list[SectorStrengthCard] = []
        for sec, members in by_sector.items():
            avg_rs = int(round(float(np.mean([m.rs_rating for m in members]))))
            st2_pct = round((sum(1 for m in members if m.stage == WeinsteinStage.STAGE_2) / len(members)) * 100.0, 1)
            ret_3m = round(float(np.mean([m.return_3m_pct for m in members])), 2)
            top_sym = max(members, key=lambda m: m.rs_rating).symbol

            # Build normalized composite sector close series for RRG & 9-week trail
            sec_series = []
            for m in members:
                df_m = stock_histories.get(m.symbol)
                if df_m is not None and len(df_m) >= 60:
                    c = df_m["close"].astype(float).reset_index(drop=True)
                    sec_series.append(c / max(1e-6, float(c.iloc[0])))

            trail: list[dict[str, float]] = []
            rs_ratio = 100.0
            rs_mom = 100.0

            if sec_series:
                comp = pd.concat(sec_series, axis=1).mean(axis=1)
                if nifty_closes is not None and len(nifty_closes) >= 60:
                    aligned = pd.concat([comp.rename("s"), nifty_closes.rename("b")], axis=1).dropna()
                    rel = aligned["s"] / aligned["b"].replace(0, np.nan) if len(aligned) >= 40 else comp
                else:
                    rel = comp
                rel = rel.dropna().reset_index(drop=True)
                ma_long = rel.rolling(min(100, len(rel)), min_periods=10).mean()
                rs_raw = ((rel / ma_long.replace(0, np.nan)) * 100.0).dropna().reset_index(drop=True)
                mom_ma = rs_raw.rolling(min(20, len(rs_raw)), min_periods=5).mean()

                # Record 10 weekly snapshots (0 = latest, up to 9 weeks ago)
                for w in range(9, -1, -1):
                    idx = max(0, len(rs_raw) - 1 - (w * 5))
                    r_val = round(float(rs_raw.iloc[idx]), 2)
                    m_base = float(mom_ma.iloc[idx]) if idx < len(mom_ma) and not np.isnan(mom_ma.iloc[idx]) else r_val
                    m_val = round((r_val / max(1e-6, m_base)) * 100.0, 2)
                    trail.append({"weeks_ago": w, "rs_ratio": r_val, "rs_momentum": m_val})

                rs_ratio = trail[-1]["rs_ratio"]
                rs_mom = trail[-1]["rs_momentum"]

            if rs_ratio >= 100.0 and rs_mom >= 100.0:
                quad = RotationQuadrant.LEADING
            elif rs_ratio < 100.0 and rs_mom >= 100.0:
                quad = RotationQuadrant.IMPROVING
            elif rs_ratio >= 100.0 and rs_mom < 100.0:
                quad = RotationQuadrant.WEAKENING
            else:
                quad = RotationQuadrant.LAGGING

            cards.append(
                SectorStrengthCard(
                    sector=sec,
                    rs_rating=avg_rs,
                    stage_2_pct=st2_pct,
                    quadrant=quad,
                    rs_ratio=rs_ratio,
                    rs_momentum=rs_mom,
                    return_3m_pct=ret_3m,
                    top_stock=top_sym,
                    stock_count=len(members),
                    trail_points=trail,
                )
            )

        cards.sort(key=lambda c: c.rs_rating, reverse=True)
        return cards

    @staticmethod
    def run_strategy_backtest(
        strategy_name: str,
        stock_histories: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
        cost_pct: float = 0.5,
    ) -> StrategyBacktestReport:
        """
        Point-in-time backtest of one of GetMarket Strength's 4 systematic strategies:
        - Trend pullback
        - Breakout
        - Early leader
        - Momentum
        """
        strategy_meta = {
            "Trend pullback": (
                "Buy Stage-2 leaders pulling back to rising 20-SMA without breaking trend.",
                [
                    "Price above rising 50-SMA & 200-SMA (Stage 2 uptrend)",
                    "3M relative performance in top tier; pulls back to touch 20-SMA",
                    "Enter on bullish bounce close back above 20-SMA",
                    "Hard 7% stop loss or trailing close below 50-SMA; 0.5% trade cost",
                ],
            ),
            "Breakout": (
                "Enter high-RS Stage-2 leaders clearing a 30-day consolidation lid on heavy volume.",
                [
                    "Price above 50-SMA & 200-SMA",
                    "Close breaks above prior 30-day high on ≥ 1.3x 20-day median volume",
                    "Hard 8% stop loss or trailing exit below 20-SMA after 5 days",
                    "0.5% round-trip slippage & brokerage cost deducted",
                ],
            ),
            "Early leader": (
                "Catch stocks newly entering Stage 2 above rising 150-SMA with accumulation volume.",
                [
                    "Crosses above rising 150-SMA / 200-SMA from multi-week base",
                    "Volume expansion ≥ 1.25x 20-day median on breakout bar",
                    "Hard 8% protective stop or exit on close below 50-SMA",
                    "0.5% round-trip slippage & brokerage cost deducted",
                ],
            ),
            "Momentum": (
                "Hold strongest trailing 3-month momentum names above rising 50-SMA.",
                [
                    "Trailing 63-day return > +12% while price > 50-SMA > 200-SMA",
                    "Enter on short 5-day consolidation break",
                    "Trail stop under 20-SMA or +25% target / -8% hard stop",
                    "0.5% round-trip slippage & brokerage cost deducted",
                ],
            ),
        }

        desc, rules = strategy_meta.get(strategy_name, strategy_meta["Breakout"])
        trades: list[dict[str, Any]] = []

        for sym, df in stock_histories.items():
            if df is None or len(df) < 160:
                continue
            closes_s = df["close"].astype(float).reset_index(drop=True)
            c_arr = closes_s.to_numpy(dtype=np.float64)
            h_arr = df["high"].to_numpy(dtype=np.float64)
            l_arr = df["low"].to_numpy(dtype=np.float64)
            v_arr = df["volume"].to_numpy(dtype=np.float64)
            ts_s = pd.to_datetime(df["timestamp"]).reset_index(drop=True)
            ts_years = ts_s.dt.year.to_numpy(dtype=np.int32)
            ts_strs = ts_s.dt.strftime("%Y-%m-%d").to_numpy()

            s20_arr = closes_s.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
            s50_arr = closes_s.rolling(50, min_periods=20).mean().to_numpy(dtype=np.float64)
            s150_arr = closes_s.rolling(150, min_periods=50).mean().to_numpy(dtype=np.float64)
            s200_arr = closes_s.rolling(200, min_periods=60).mean().to_numpy(dtype=np.float64)
            mv_arr = df["volume"].astype(float).rolling(20, min_periods=5).median().to_numpy(dtype=np.float64)

            is_tp = strategy_name == "Trend pullback"
            is_bo = strategy_name == "Breakout"
            is_el = strategy_name == "Early leader"
            use_sma50_trail = is_tp or is_el

            i = 155
            n = len(c_arr)
            while i < n - 3:
                c = float(c_arr[i])
                c_prev = float(c_arr[i - 1])
                s20 = float(s20_arr[i])
                s50 = float(s50_arr[i])
                s150 = float(s150_arr[i])
                s200 = float(s200_arr[i])
                mv_prev = float(mv_arr[i - 1])
                r_vol = float(v_arr[i]) / (mv_prev if mv_prev > 1.0 else 1.0)
                c_63 = float(c_arr[i - 63])
                ret_3m = ((c - c_63) / (c_63 if c_63 > 1e-6 else 1e-6)) * 100.0

                trigger = False
                if is_tp:
                    trigger = (
                        c > s50 > s200
                        and ret_3m > 8.0
                        and float(l_arr[i - 1]) <= float(s20_arr[i - 1]) * 1.01
                        and c > s20
                        and c > c_prev
                    )
                elif is_bo:
                    piv = float(h_arr[i - 30:i].max())
                    trigger = c > s50 > s200 and c_prev <= piv and c > piv and r_vol >= 1.3
                elif is_el:
                    trigger = (
                        c > s150
                        and c_prev <= float(s150_arr[i - 1])
                        and c > s200 * 0.98
                        and r_vol >= 1.25
                    )
                else:  # Momentum
                    piv5 = float(h_arr[i - 5:i].max())
                    trigger = ret_3m >= 12.0 and c > s50 > s200 and c > piv5 and c_prev <= piv5

                if trigger:
                    entry_p = c
                    stop_p = entry_p * 0.92
                    tgt_p = entry_p * 1.25
                    exit_idx = n - 1
                    exit_p = float(c_arr[-1])
                    trail_arr = s50_arr if use_sma50_trail else s20_arr
                    for j in range(i + 1, n):
                        if float(l_arr[j]) <= stop_p:
                            exit_idx, exit_p = j, stop_p
                            break
                        if float(h_arr[j]) >= tgt_p:
                            exit_idx, exit_p = j, tgt_p
                            break
                        if j - i >= 5 and float(c_arr[j]) < float(trail_arr[j]):
                            exit_idx, exit_p = j, float(c_arr[j])
                            break

                    net_ret = (((exit_p - entry_p) / max(1e-6, entry_p)) * 100.0) - cost_pct
                    trades.append({
                        "year": int(ts_years[i]),
                        "entry_date": str(ts_strs[i]),
                        "exit_date": str(ts_strs[exit_idx]),
                        "ret_pct": round(net_ret, 2),
                        "days": max(1, exit_idx - i),
                    })
                    i = exit_idx + 4
                else:
                    i += 1

        # Compute benchmark CAGR
        nifty_cagr = 12.4
        nifty_yearly: dict[int, float] = {}
        if benchmark_df is not None and len(benchmark_df) >= 30:
            bc = benchmark_df["close"].astype(float).reset_index(drop=True)
            bt = pd.to_datetime(benchmark_df["timestamp"]).reset_index(drop=True)
            yrs = max(0.25, (bt.iloc[-1] - bt.iloc[0]).days / 365.25)
            nifty_cagr = round((((float(bc.iloc[-1]) / max(1e-6, float(bc.iloc[0]))) ** (1.0 / yrs)) - 1.0) * 100.0, 1)
            bdf = pd.DataFrame({"year": bt.dt.year, "close": bc})
            for yr, grp in bdf.groupby("year"):
                nifty_yearly[int(yr)] = round(((float(grp["close"].iloc[-1]) / max(1e-6, float(grp["close"].iloc[0]))) - 1.0) * 100.0, 1)

        if not trades:
            return StrategyBacktestReport(
                strategy_name=strategy_name,
                description=desc,
                rules=rules,
                total_trades=0,
                cagr_pct=0.0,
                nifty_cagr_pct=nifty_cagr,
                win_rate_pct=0.0,
                profit_factor=0.0,
                max_drawdown_pct=0.0,
                avg_return_pct=0.0,
                avg_holding_days=0.0,
                total_return_pct=0.0,
                equity_curve=[],
                yearly_comparison=[],
            )

        trades.sort(key=lambda t: t["entry_date"])
        rets = [t["ret_pct"] for t in trades]
        wins = [r for r in rets if r > 0]
        losses = [abs(r) for r in rets if r < 0]

        eq = 100.0
        peak = 100.0
        max_dd = 0.0
        eq_curve: list[dict[str, Any]] = [{"trade": 0, "date": trades[0]["entry_date"], "equity": 100.0}]
        for idx_t, t in enumerate(trades, start=1):
            eq *= (1.0 + (t["ret_pct"] / 100.0) * 0.25)
            peak = max(peak, eq)
            max_dd = max(max_dd, ((peak - eq) / peak) * 100.0)
            eq_curve.append({"trade": idx_t, "date": t["exit_date"], "equity": round(eq, 2)})

        first_dt = datetime.strptime(trades[0]["entry_date"], "%Y-%m-%d")
        last_dt = datetime.strptime(trades[-1]["exit_date"], "%Y-%m-%d")
        span_yrs = max(0.5, (last_dt - first_dt).days / 365.25)
        cagr = round((((eq / 100.0) ** (1.0 / span_yrs)) - 1.0) * 100.0, 1)
        pf = round(sum(wins) / sum(losses), 2) if losses else (9.99 if wins else 0.0)

        # Year-by-year comparison
        by_yr: dict[int, list[float]] = {}
        for t in trades:
            by_yr.setdefault(t["year"], []).append(t["ret_pct"])
        yearly = []
        for yr in sorted(by_yr.keys()):
            yr_eq = 100.0
            for r in by_yr[yr]:
                yr_eq *= (1.0 + (r / 100.0) * 0.25)
            yearly.append({
                "year": str(yr),
                "strategy_pct": round(yr_eq - 100.0, 1),
                "nifty_pct": nifty_yearly.get(yr, 0.0),
            })

        return StrategyBacktestReport(
            strategy_name=strategy_name,
            description=desc,
            rules=rules,
            total_trades=len(trades),
            cagr_pct=cagr,
            nifty_cagr_pct=nifty_cagr,
            win_rate_pct=round((len(wins) / len(rets)) * 100.0, 1),
            profit_factor=pf,
            max_drawdown_pct=round(max_dd, 2),
            avg_return_pct=round(float(np.mean(rets)), 2),
            avg_holding_days=round(float(np.mean([t["days"] for t in trades])), 1),
            total_return_pct=round(eq - 100.0, 1),
            equity_curve=eq_curve,
            yearly_comparison=yearly,
        )

    @staticmethod
    def build_trade_proposal(row: StockStrengthRow, max_risk: float = 2500.0) -> TradeProposal:
        """Create a risk-sized CNC TradeProposal for any GetMarket Strength leader."""
        now = datetime.now()
        entry = round(row.close, 2)
        stop = round(entry * 0.94, 2)
        risk_ps = max(1.0, entry - stop)
        qty = max(1, int(max_risk // risk_ps))
        target = round(entry + 2.5 * risk_ps, 2)

        return TradeProposal(
            id="gms_" + generate_id(),
            symbol=row.symbol,
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=entry,
            stop_loss=stop,
            target_price=target,
            quantity=qty,
            risk_amount=round(qty * risk_ps, 2),
            risk_reward_ratio=2.5,
            confidence=min(0.95, max(0.60, round(0.55 + row.rs_rating / 250.0, 2))),
            reasoning=(
                f"GetMarket Strength leader: {row.symbol} ({row.sector}) | RS {row.rs_rating}/99 | "
                f"{row.stage.value} | Trend Template {row.trend_template_score}/8 | "
                f"Flags: {', '.join(row.flags) or 'Leader'}."
            ),
            invalidation_conditions=[
                f"Daily close below protective stop ₹{stop:,.2f}",
                "Loss of Stage 2 trend structure / break below 50-DMA on heavy volume",
            ],
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=15,
            proposed_at=now,
            expires_at=now + timedelta(seconds=300),
            product=Product.CNC,
        )
