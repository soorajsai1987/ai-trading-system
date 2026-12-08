"""
BananaPatterns-Inspired Pattern Screens, Market Breadth, Sector Rotation (RRG),
and Historical Breakout Backtesting Engine for NSE Equities.

Supports:
- 4 Core Pattern Presets: VCP, Blue Sky, Multi-Year Breakouts, IPO Base (+ Multi-Screen combine)
- 4 Lifecycle Stages: Forming, Fresh Breakout, Climbing, Played Out
- BananaPatterns Metrics: RS Rating (1-99), ATR Contraction Ratio, Volume Dry-Up,
  Pivot Distance, Squat / Failed Poke Flags, Quadrant (Powering up / Cooling off / Building / Lagging)
- Market Health & Breadth (% > 50-SMA, % > 200-SMA, % near 52W High)
- Sector Rotation (RRG coordinates for NSE Sectoral Indices vs NIFTY 50)
- Historical Screen & Stock Breakout Backtester
- One-Click TradeProposal generation for the Human Approval Gate
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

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


class PatternPreset(str, Enum):
    """Core chart pattern screen presets."""
    VCP = "VCP"
    BLUE_SKY = "Blue Sky"
    MULTI_YEAR = "Multi-Year Breakouts"
    IPO_BASE = "IPO Base"


class SetupStage(str, Enum):
    """Four-stage lifecycle of a pattern breakout."""
    FORMING = "Forming"
    FRESH_BREAKOUT = "Fresh Breakout"
    CLIMBING = "Climbing"
    PLAYED_OUT = "Played Out"


class QuadrantState(str, Enum):
    """Relative strength momentum quadrant."""
    POWERING_UP = "Powering up"
    COOLING_OFF = "Cooling off"
    BUILDING = "Building"
    LAGGING = "Lagging"


class PatternScanResult(BaseModel):
    """Detailed pattern & technical scan card for a single NSE stock."""
    symbol: str
    sector: str
    ltp: float
    change_1d_pct: float
    change_1m_pct: float
    preset_matches: list[PatternPreset]
    primary_preset: PatternPreset
    stage: SetupStage
    quadrant: QuadrantState
    rs_rating: float = Field(ge=1.0, le=99.0)
    rs_ratio: float
    rs_momentum: float
    pivot_price: float
    base_low: float = 0.0
    base_start_date: str = ""
    base_end_date: str = ""
    now_vs_pivot_pct: float
    base_age_weeks: int
    base_depth_pct: float
    atr_contraction_ratio: float
    volume_dry_up_ratio: float
    breakout_rel_vol: float
    last_open: float = 0.0
    last_high: float = 0.0
    last_low: float = 0.0
    last_volume: int = 0
    last_rel_vol: float = 1.0
    breakout_date: str | None = None
    days_since_breakout: int | None = None
    price_vs_50ma_pct: float
    price_vs_200ma_pct: float
    from_52w_high_pct: float
    squat_flag: bool = False
    failed_poke_flag: bool = False
    suggested_entry: float
    suggested_stop: float
    suggested_target: float
    risk_reward_ratio: float
    last_bar_date: str
    description: str


class MarketBreadthSnapshot(BaseModel):
    """Universe-wide market breadth metrics."""
    universe_size: int
    pct_above_50ma: float
    pct_above_200ma: float
    pct_near_52w_high: float
    advances: int
    declines: int
    powering_up_count: int
    cooling_off_count: int
    building_count: int
    lagging_count: int


class SectorRotationPoint(BaseModel):
    """Relative Rotation Graph (RRG) data point for a sectoral index."""
    sector_name: str
    rs_ratio: float
    rs_momentum: float
    quadrant: QuadrantState
    return_1m_pct: float
    return_3m_pct: float
    above_50ma: bool


class BacktestTradeRecord(BaseModel):
    """Single simulated breakout trade in pattern backtest."""
    symbol: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    return_pct: float
    holding_days: int
    exit_reason: str


class PatternBacktestSummary(BaseModel):
    """Aggregated summary of historical breakout replay."""
    total_trades: int
    win_rate_pct: float
    avg_return_pct: float
    profit_factor: float
    max_drawdown_pct: float
    cumulative_return_pct: float
    trades: list[BacktestTradeRecord] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)


# Rich liquid NSE universe mapped to sectors for Pattern Screens
PATTERN_UNIVERSE_SECTORS: dict[str, str] = {
    "RELIANCE": "Energy & Petrochemicals",
    "TCS": "IT Services",
    "HDFCBANK": "Banking & Finance",
    "ICICIBANK": "Banking & Finance",
    "BHARTIARTL": "Telecommunications",
    "SBIN": "Banking & Finance",
    "INFY": "IT Services",
    "LT": "Capital Goods & Infra",
    "AXISBANK": "Banking & Finance",
    "KOTAKBANK": "Banking & Finance",
    "BAJFINANCE": "NBFC & Financials",
    "MARUTI": "Automobile",
    "HINDUNILVR": "FMCG",
    "ITC": "FMCG",
    "SUNPHARMA": "Pharmaceuticals",
    "TITAN": "Consumer Discretionary",
    "ULTRACEMCO": "Cement & Materials",
    "ASIANPAINT": "Consumer Discretionary",
    "NESTLEIND": "FMCG",
    "WIPRO": "IT Services",
    "DRREDDY": "Pharmaceuticals",
    "TRENT": "Retail & Discretionary",
    "BEL": "Defence & Capital Goods",
    "HAL": "Defence & Capital Goods",
    "ETERNAL": "New-Age Consumer Tech",
    "NTPC": "Power & Utilities",
    "POWERGRID": "Power & Utilities",
    "M&M": "Automobile",
    "BAJAJ-AUTO": "Automobile",
    "INDIGO": "Aviation & Logistics",
    "DIXON": "Electronics Manufacturing",
    "PERSISTENT": "IT Services",
    "POLYCAB": "Capital Goods & Infra",
    "SWIGGY": "New-Age Consumer Tech",
    "HYUNDAI": "Automobile",
    "WAAREEENER": "Renewable Energy",
}

SECTOR_INDICES_MAP: dict[str, str] = {
    "NIFTY BANK": "Banking",
    "NIFTY IT": "IT Services",
    "NIFTY AUTO": "Auto",
    "NIFTY PHARMA": "Pharma",
    "NIFTY FMCG": "FMCG",
    "NIFTY METAL": "Metals",
    "NIFTY REALTY": "Realty",
    "NIFTY ENERGY": "Energy",
    "NIFTY INFRA": "Infra",
}


def load_pattern_nifty500_sectors() -> dict[str, str]:
    """
    Build symbol -> sector mapping for all Nifty 500 constituents,
    overlaying curated PATTERN_UNIVERSE_SECTORS labels where defined.
    """
    try:
        from strategies.equity.market_strength_engine import load_nifty500_meta
        meta = load_nifty500_meta()
        merged = {sym: sec for sym, (_comp, sec) in meta.items()}
    except Exception:
        merged = {}
    merged.update(PATTERN_UNIVERSE_SECTORS)
    return merged


class PatternScanner:
    """
    Quantitative chart-pattern screener & backtesting engine.

    Analyzes daily NSE OHLCV history to classify stocks across BananaPatterns-style
    setups (VCP, Blue Sky, Multi-Year, IPO Base) and lifecycle stages.
    """

    def __init__(
        self,
        max_risk_per_trade: float = 2500.0,
        played_out_extension_pct: float = 28.0,
    ) -> None:
        self.max_risk_per_trade = max_risk_per_trade
        self.played_out_extension_pct = played_out_extension_pct

    @staticmethod
    def _classify_quadrant(rs_ratio: float, rs_momentum: float) -> QuadrantState:
        """Assign RRG-style strength quadrant from RS-Ratio and RS-Momentum."""
        if rs_ratio >= 100.0 and rs_momentum >= 100.0:
            return QuadrantState.POWERING_UP
        if rs_ratio >= 100.0 and rs_momentum < 100.0:
            return QuadrantState.COOLING_OFF
        if rs_ratio < 100.0 and rs_momentum >= 100.0:
            return QuadrantState.BUILDING
        return QuadrantState.LAGGING

    @staticmethod
    def _compute_rrg_metrics(close: pd.Series | np.ndarray, bench_close: pd.Series | np.ndarray | None) -> tuple[float, float]:
        """
        Compute normalized RS-Ratio and RS-Momentum (centered at 100.0).
        """
        c_arr = close.to_numpy(dtype=np.float64) if isinstance(close, pd.Series) else np.asarray(close, dtype=np.float64)
        if len(c_arr) < 30:
            return 100.0, 100.0

        if bench_close is not None and len(bench_close) >= 30:
            b_arr = bench_close.to_numpy(dtype=np.float64) if isinstance(bench_close, pd.Series) else np.asarray(bench_close, dtype=np.float64)
            k = min(len(c_arr), len(b_arr))
            if k >= 30:
                b_sl = b_arr[-k:]
                valid = b_sl > 0
                rel = (c_arr[-k:][valid] / b_sl[valid]) if int(valid.sum()) >= 30 else c_arr
            else:
                rel = c_arr
        else:
            rel = c_arr

        if len(rel) < 10:
            return 100.0, 100.0

        win = min(100, len(rel))
        rel_s = pd.Series(rel)
        ma_long = rel_s.rolling(window=win, min_periods=10).mean()
        rs_raw = ((rel_s / ma_long.replace(0, np.nan)) * 100.0).dropna().to_numpy(dtype=np.float64)
        if len(rs_raw) == 0:
            return 100.0, 100.0

        rs_ratio = float(rs_raw[-1])
        mom_win = min(20, len(rs_raw))
        mom_ma = float(rs_raw[-mom_win:].mean())
        rs_momentum = float((rs_ratio / max(1e-6, mom_ma)) * 100.0)
        return round(rs_ratio, 2), round(rs_momentum, 2)

    def compute_universe_rs(
        self,
        history_map: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
    ) -> dict[str, tuple[float, float, float]]:
        """
        Compute IBD/BananaPatterns-style 1-99 RS Rating and RRG metrics for all stocks.
        Returns dict: symbol -> (rs_rating, rs_ratio, rs_momentum).
        """
        raw_scores: dict[str, float] = {}
        rrg_map: dict[str, tuple[float, float]] = {}

        bench_arr = None
        if benchmark_df is not None and not benchmark_df.empty and "close" in benchmark_df.columns:
            bench_arr = benchmark_df["close"].to_numpy(dtype=np.float64)

        for sym, df in history_map.items():
            if df is None or len(df) < 25:
                continue
            c_arr = df["close"].to_numpy(dtype=np.float64)
            n_c = len(c_arr)
            c_last = float(c_arr[-1])

            def _ret(lookback: int) -> float:
                idx = max(0, n_c - 1 - lookback)
                base = float(c_arr[idx])
                return ((c_last - base) / base) * 100.0 if base > 0 else 0.0

            weighted_ret = 0.4 * _ret(63) + 0.3 * _ret(126) + 0.3 * _ret(252)
            raw_scores[sym] = weighted_ret
            rrg_map[sym] = self._compute_rrg_metrics(c_arr, bench_arr)

        if not raw_scores:
            return {}

        sorted_syms = sorted(raw_scores.keys(), key=lambda s: raw_scores[s])
        n = len(sorted_syms)
        results: dict[str, tuple[float, float, float]] = {}
        for rank_idx, sym in enumerate(sorted_syms):
            pct = 1.0 + (rank_idx / max(1, n - 1)) * 98.0 if n > 1 else 50.0
            ratio, mom = rrg_map.get(sym, (100.0, 100.0))
            results[sym] = (round(pct, 1), ratio, mom)
        return results

    @staticmethod
    def _detect_base_and_stage(
        df: pd.DataFrame,
        played_out_extension_pct: float = 28.0,
    ) -> dict[str, Any]:
        """
        Identify consolidation base bounds, contraction ratios, pivot price,
        and lifecycle stage (Forming, Fresh Breakout, Climbing, Played Out).
        """
        closes = df["close"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        volumes = df["volume"].to_numpy(dtype=np.float64)
        timestamps = pd.to_datetime(df["timestamp"]).to_numpy()

        n = len(closes)
        curr_close = float(closes[-1])
        sma50 = float(closes[max(0, n - 50):].mean())
        sma200 = float(closes[max(0, n - 200):].mean())

        # Identify first genuine breakout from prior consolidation ceiling within last 45 sessions
        roll_win = min(35, max(10, n // 3))
        scan_from = max(roll_win + 1, n - 45)
        breakout_idx: int | None = None
        for idx in range(scan_from, n):
            local_pivot = float(highs[idx - roll_win:idx].max())
            if float(closes[idx]) > local_pivot and float(closes[idx - 1]) <= local_pivot:
                held_above = curr_close > local_pivot and float(closes[idx:].min()) >= local_pivot * 0.985
                failed_after_gain = float(closes[idx:min(n, idx + 15)].max()) > local_pivot * 1.04
                if idx == n - 1 or held_above or failed_after_gain:
                    breakout_idx = idx
                    break

        if breakout_idx is not None:
            base_end = breakout_idx
            base_start = max(0, base_end - 40)
        else:
            # Exclude only final bar if checking forming squat so a single intraday poke doesn't hide base
            base_end = n - 1 if n > 20 else n
            base_start = max(0, base_end - 40)

        base_slice_h = highs[base_start:base_end]
        base_slice_l = lows[base_start:base_end]
        base_slice_c = closes[base_start:base_end]
        base_slice_v = volumes[base_start:base_end]

        pivot_price = float(base_slice_h.max())
        highest_base_close = float(base_slice_c.max())
        base_low = float(base_slice_l.min())
        base_depth_pct = round(((pivot_price - base_low) / max(1e-6, pivot_price)) * 100.0, 2)
        base_age_weeks = max(1, round((base_end - base_start) / 5.0))

        # Split base into two halves for ATR% contraction & volume dry-up (NumPy slice)
        b_h = highs[base_start:base_end]
        b_l = lows[base_start:base_end]
        b_c = closes[base_start:base_end]
        if base_start > 0:
            b_prev = closes[base_start - 1:base_end - 1]
        else:
            b_prev = np.concatenate(([b_c[0]], b_c[:-1]))
        b_tr = np.maximum(b_h - b_l, np.maximum(np.abs(b_h - b_prev), np.abs(b_l - b_prev)))
        base_atr = np.where(b_c > 0, (b_tr / np.maximum(1e-6, b_c)) * 100.0, 0.0)

        half = max(3, len(base_atr) // 2)
        atr_first = float(base_atr[:half].mean())
        atr_second = float(base_atr[half:].mean())
        atr_contraction = round(atr_second / max(1e-4, atr_first), 2)

        vol_first = float(base_slice_v[:half].mean())
        vol_second = float(base_slice_v[half:].mean())
        vol_dry_up = round(vol_second / max(1.0, vol_first), 2)

        med_vol_20 = float(np.median(volumes[max(0, n - 21):-1])) if n > 2 else float(volumes[-1])
        curr_rel_vol = round(float(volumes[-1]) / max(1.0, med_vol_20), 2)

        # Detect squat / failed poke in recent 10 bars
        recent_start = max(0, n - 10)
        squat_flag = bool(
            np.any(highs[recent_start:] > pivot_price) and curr_close <= pivot_price
        )
        failed_poke_flag = bool(
            np.any(closes[recent_start:-1] > highest_base_close)
            and not np.any(closes[recent_start:-1] > pivot_price)
            and curr_close < highest_base_close
        )

        now_vs_pivot_pct = round(((curr_close - pivot_price) / max(1e-6, pivot_price)) * 100.0, 2)
        breakout_date: str | None = None
        days_since_breakout: int | None = None
        breakout_rel_vol = curr_rel_vol

        if breakout_idx is not None:
            days_since_breakout = (n - 1) - breakout_idx
            breakout_date = pd.Timestamp(timestamps[breakout_idx]).strftime("%Y-%m-%d")
            bo_med = float(np.median(volumes[max(0, breakout_idx - 20):breakout_idx])) if breakout_idx > 2 else med_vol_20
            breakout_rel_vol = round(float(volumes[breakout_idx]) / max(1.0, bo_med), 2)

            if curr_close < pivot_price * 0.96 or curr_close < sma50 * 0.98 or now_vs_pivot_pct >= played_out_extension_pct:
                stage = SetupStage.PLAYED_OUT
            elif days_since_breakout <= 5:
                stage = SetupStage.FRESH_BREAKOUT
            else:
                stage = SetupStage.CLIMBING
        else:
            high_52w = float(highs[max(0, n - 252):].max())
            from_high = ((curr_close - high_52w) / max(1e-6, high_52w)) * 100.0
            if from_high < -25.0 or (curr_close < sma50 * 0.94 and curr_close < sma200 * 0.95):
                stage = SetupStage.PLAYED_OUT
            else:
                stage = SetupStage.FORMING

        base_start_dt = pd.Timestamp(timestamps[base_start]).strftime("%Y-%m-%d")
        base_end_dt = pd.Timestamp(timestamps[max(0, base_end - 1)]).strftime("%Y-%m-%d")

        return {
            "stage": stage,
            "ltp": round(curr_close, 2),
            "sma50": sma50,
            "sma200": sma200,
            "pivot_price": round(pivot_price, 2),
            "base_low": round(base_low, 2),
            "base_start_date": base_start_dt,
            "base_end_date": base_end_dt,
            "now_vs_pivot_pct": now_vs_pivot_pct,
            "base_age_weeks": base_age_weeks,
            "base_depth_pct": base_depth_pct,
            "atr_contraction_ratio": atr_contraction,
            "volume_dry_up_ratio": vol_dry_up,
            "breakout_rel_vol": breakout_rel_vol,
            "last_rel_vol": curr_rel_vol,
            "breakout_date": breakout_date,
            "days_since_breakout": days_since_breakout,
            "squat_flag": squat_flag,
            "failed_poke_flag": failed_poke_flag,
        }

    def scan_universe(
        self,
        history_map: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
        sector_map: dict[str, str] | None = None,
        min_rs_vcp: float = 60.0,
        max_base_depth: float = 38.0,
    ) -> list[PatternScanResult]:
        """
        Scan an entire universe of daily NSE histories across all 4 pattern presets
        and lifecycle stages.
        """
        sectors = sector_map or load_pattern_nifty500_sectors()
        rs_scores = self.compute_universe_rs(history_map, benchmark_df=benchmark_df)
        results: list[PatternScanResult] = []

        for sym, df in history_map.items():
            if df is None or len(df) < 30:
                continue

            closes = df["close"].astype(float).reset_index(drop=True)
            highs = df["high"].astype(float).reset_index(drop=True)
            timestamps = pd.to_datetime(df["timestamp"]).reset_index(drop=True)
            n = len(df)

            base_info = self._detect_base_and_stage(
                df,
                played_out_extension_pct=self.played_out_extension_pct,
            )

            rs_rating, rs_ratio, rs_momentum = rs_scores.get(sym, (50.0, 100.0, 100.0))
            quadrant = self._classify_quadrant(rs_ratio, rs_momentum)

            ltp = base_info["ltp"]
            prev_c = float(closes.iloc[-2]) if n >= 2 else ltp
            c_1m = float(closes.iloc[max(0, n - 22)])
            change_1d = round(((ltp - prev_c) / max(1e-6, prev_c)) * 100.0, 2)
            change_1m = round(((ltp - c_1m) / max(1e-6, c_1m)) * 100.0, 2)

            sma50 = base_info["sma50"]
            sma200 = base_info["sma200"]
            vs_50ma = round(((ltp - sma50) / max(1e-6, sma50)) * 100.0, 2)
            vs_200ma = round(((ltp - sma200) / max(1e-6, sma200)) * 100.0, 2)

            high_52w = float(highs.iloc[max(0, n - 252):].max())
            ath_high = float(highs.max())
            from_52w = round(((ltp - high_52w) / max(1e-6, high_52w)) * 100.0, 2)
            from_ath = round(((ltp - ath_high) / max(1e-6, ath_high)) * 100.0, 2)

            # Evaluate matching BananaPatterns Presets
            presets: list[PatternPreset] = []

            # 1. VCP: tight coil, above 50/200 MA (or near while forming), RS >= min_rs, depth <= max_depth
            if (
                rs_rating >= min_rs_vcp
                and base_info["base_age_weeks"] >= 3
                and base_info["base_depth_pct"] <= max_base_depth
                and from_52w >= -30.0
                and vs_50ma >= -5.0
                and (base_info["atr_contraction_ratio"] <= 1.05 or base_info["volume_dry_up_ratio"] <= 1.05)
            ):
                presets.append(PatternPreset.VCP)

            # 2. Blue Sky: basing near all-time / multi-year high (within 18%), minimal overhead resistance
            if from_ath >= -18.0 and rs_rating >= 60.0 and vs_50ma >= -5.0:
                presets.append(PatternPreset.BLUE_SKY)

            # 3. Multi-Year Breakouts: reclaiming 200-MA or clearing long consolidation
            if n >= 250:
                prior_year_high = float(highs.iloc[max(0, n - 500):max(1, n - 30)].max())
                vs_multiyear = ((ltp - prior_year_high) / max(1e-6, prior_year_high)) * 100.0
                if vs_multiyear >= -18.0 and vs_200ma >= -4.0 and rs_rating >= 55.0:
                    presets.append(PatternPreset.MULTI_YEAR)

            # 4. IPO Base: young listing (< 275 bars) or early consolidation base
            if (n <= 275 or sym in ("SWIGGY", "HYUNDAI", "WAAREEENER", "ETERNAL")) and base_info["base_depth_pct"] <= 40.0 and vs_50ma >= -6.0:
                presets.append(PatternPreset.IPO_BASE)

            if not presets:
                # Assign nearest structural tag so every universe stock stays inspectable
                presets = [PatternPreset.VCP]

            primary_preset = presets[0]
            pivot = base_info["pivot_price"]
            entry = round(ltp if base_info["stage"] != SetupStage.FORMING else max(ltp, pivot * 1.002), 2)
            # Protective stop just under recent swing/base floor (capped at 8%)
            raw_stop = max(base_info["base_low"], entry * 0.92)
            stop = round(min(raw_stop, entry * 0.96), 2)
            if stop >= entry:
                stop = round(entry * 0.95, 2)
            risk_ps = max(1.0, entry - stop)
            target = round(entry + 2.5 * risk_ps, 2)
            rr = round((target - entry) / risk_ps, 2)

            last_dt = timestamps.iloc[-1].strftime("%Y-%m-%d")
            desc = (
                f"{primary_preset.value} ({base_info['stage'].value}) | "
                f"RS {rs_rating:.0f} | Pivot ₹{pivot:,.2f} ({base_info['now_vs_pivot_pct']:+.1f}%) | "
                f"ATR ratio {base_info['atr_contraction_ratio']:.2f}x"
            )

            last_open = round(float(df["open"].iloc[-1]), 2)
            last_high = round(float(highs.iloc[-1]), 2)
            last_low = round(float(df["low"].iloc[-1]), 2)
            last_vol = int(df["volume"].iloc[-1])

            results.append(
                PatternScanResult(
                    symbol=sym,
                    sector=sectors.get(sym, "NSE Equities"),
                    ltp=ltp,
                    change_1d_pct=change_1d,
                    change_1m_pct=change_1m,
                    preset_matches=presets,
                    primary_preset=primary_preset,
                    stage=base_info["stage"],
                    quadrant=quadrant,
                    rs_rating=rs_rating,
                    rs_ratio=rs_ratio,
                    rs_momentum=rs_momentum,
                    pivot_price=pivot,
                    base_low=base_info["base_low"],
                    base_start_date=base_info["base_start_date"],
                    base_end_date=base_info["base_end_date"],
                    now_vs_pivot_pct=base_info["now_vs_pivot_pct"],
                    base_age_weeks=base_info["base_age_weeks"],
                    base_depth_pct=base_info["base_depth_pct"],
                    atr_contraction_ratio=base_info["atr_contraction_ratio"],
                    volume_dry_up_ratio=base_info["volume_dry_up_ratio"],
                    breakout_rel_vol=base_info["breakout_rel_vol"],
                    last_open=last_open,
                    last_high=last_high,
                    last_low=last_low,
                    last_volume=last_vol,
                    last_rel_vol=base_info["last_rel_vol"],
                    breakout_date=base_info["breakout_date"],
                    days_since_breakout=base_info["days_since_breakout"],
                    price_vs_50ma_pct=vs_50ma,
                    price_vs_200ma_pct=vs_200ma,
                    from_52w_high_pct=from_52w,
                    squat_flag=base_info["squat_flag"],
                    failed_poke_flag=base_info["failed_poke_flag"],
                    suggested_entry=entry,
                    suggested_stop=stop,
                    suggested_target=target,
                    risk_reward_ratio=rr,
                    last_bar_date=last_dt,
                    description=desc,
                )
            )

        results.sort(key=lambda r: r.rs_rating, reverse=True)
        return results

    @staticmethod
    def compute_market_breadth(scan_results: list[PatternScanResult]) -> MarketBreadthSnapshot:
        """Compute universe-wide market breadth and quadrant distribution."""
        total = len(scan_results)
        if total == 0:
            return MarketBreadthSnapshot(
                universe_size=0,
                pct_above_50ma=0.0,
                pct_above_200ma=0.0,
                pct_near_52w_high=0.0,
                advances=0,
                declines=0,
                powering_up_count=0,
                cooling_off_count=0,
                building_count=0,
                lagging_count=0,
            )

        above_50 = sum(1 for r in scan_results if r.price_vs_50ma_pct > 0)
        above_200 = sum(1 for r in scan_results if r.price_vs_200ma_pct > 0)
        near_high = sum(1 for r in scan_results if r.from_52w_high_pct >= -15.0)
        adv = sum(1 for r in scan_results if r.change_1d_pct > 0)
        dec = sum(1 for r in scan_results if r.change_1d_pct < 0)

        return MarketBreadthSnapshot(
            universe_size=total,
            pct_above_50ma=round((above_50 / total) * 100.0, 1),
            pct_above_200ma=round((above_200 / total) * 100.0, 1),
            pct_near_52w_high=round((near_high / total) * 100.0, 1),
            advances=adv,
            declines=dec,
            powering_up_count=sum(1 for r in scan_results if r.quadrant == QuadrantState.POWERING_UP),
            cooling_off_count=sum(1 for r in scan_results if r.quadrant == QuadrantState.COOLING_OFF),
            building_count=sum(1 for r in scan_results if r.quadrant == QuadrantState.BUILDING),
            lagging_count=sum(1 for r in scan_results if r.quadrant == QuadrantState.LAGGING),
        )

    @staticmethod
    def compute_historical_breadth(
        history_map: dict[str, pd.DataFrame],
        lookback_days: int = 120,
    ) -> pd.DataFrame:
        """Compute daily % of universe above 50-SMA and 200-SMA over trailing sessions."""
        frames_50: list[pd.Series] = []
        frames_200: list[pd.Series] = []

        for df in history_map.values():
            if df is None or len(df) < 50:
                continue
            ts = pd.to_datetime(df["timestamp"]).dt.normalize()
            c = df["close"].astype(float)
            sma50 = c.rolling(50, min_periods=50).mean()
            sma200 = c.rolling(200, min_periods=200).mean()
            above50 = (c > sma50).astype(float).where(sma50.notna())
            above200 = (c > sma200).astype(float).where(sma200.notna())
            above50.index = ts
            above200.index = ts
            frames_50.append(above50[~above50.index.duplicated(keep="last")].tail(lookback_days + 5))
            frames_200.append(above200[~above200.index.duplicated(keep="last")].tail(lookback_days + 5))

        if not frames_50:
            return pd.DataFrame(columns=["date", "pct_above_50ma", "pct_above_200ma"])

        df50 = pd.concat(frames_50, axis=1)
        df200 = pd.concat(frames_200, axis=1)
        pct50 = pd.to_numeric(df50.mean(axis=1), errors="coerce").mul(100.0).round(1)
        pct200 = pd.to_numeric(df200.mean(axis=1), errors="coerce").mul(100.0).round(1)

        out = pd.DataFrame({
            "date": pct50.index,
            "pct_above_50ma": pct50.values,
            "pct_above_200ma": pct200.reindex(pct50.index).values,
        }).dropna(subset=["pct_above_50ma"]).tail(lookback_days).reset_index(drop=True)
        return out

    def compute_sector_rotation(
        self,
        sector_history_map: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
    ) -> list[SectorRotationPoint]:
        """Compute RRG (RS-Ratio, RS-Momentum) coordinates for NSE sectoral indices."""
        bench_close = (
            benchmark_df["close"].astype(float).reset_index(drop=True)
            if benchmark_df is not None and not benchmark_df.empty and "close" in benchmark_df.columns
            else None
        )
        points: list[SectorRotationPoint] = []
        for idx_sym, display_name in SECTOR_INDICES_MAP.items():
            df = sector_history_map.get(idx_sym)
            if df is None or len(df) < 30:
                continue
            closes = df["close"].astype(float).reset_index(drop=True)
            n = len(closes)
            ratio, mom = self._compute_rrg_metrics(closes, bench_close)
            quadrant = self._classify_quadrant(ratio, mom)
            c_1m = float(closes.iloc[max(0, n - 22)])
            c_3m = float(closes.iloc[max(0, n - 64)])
            sma50 = float(closes.rolling(window=min(50, n), min_periods=1).mean().iloc[-1])
            points.append(
                SectorRotationPoint(
                    sector_name=display_name,
                    rs_ratio=ratio,
                    rs_momentum=mom,
                    quadrant=quadrant,
                    return_1m_pct=round(((float(closes.iloc[-1]) - c_1m) / max(1e-6, c_1m)) * 100.0, 2),
                    return_3m_pct=round(((float(closes.iloc[-1]) - c_3m) / max(1e-6, c_3m)) * 100.0, 2),
                    above_50ma=bool(float(closes.iloc[-1]) > sma50),
                )
            )
        return points

    @staticmethod
    def backtest_pattern_breakouts(
        history_map: dict[str, pd.DataFrame],
        target_symbol: str | None = None,
        stop_loss_pct: float = 7.0,
        take_profit_pct: float = 22.0,
        min_rel_vol: float = 1.2,
    ) -> PatternBacktestSummary:
        """
        Replay historical consolidation-pivot breakouts across daily OHLCV bars.
        Simulates entry on close above prior 30-day high while above 50-SMA with volume surge,
        and exit on hard stop, 20-SMA close breach, or target hit.
        """
        symbols = [target_symbol] if target_symbol and target_symbol in history_map else list(history_map.keys())
        trades: list[BacktestTradeRecord] = []

        for sym in symbols:
            df = history_map.get(sym)
            if df is None or len(df) < 70:
                continue

            closes_s = df["close"].astype(float).reset_index(drop=True)
            c_arr = closes_s.to_numpy(dtype=np.float64)
            h_arr = df["high"].to_numpy(dtype=np.float64)
            l_arr = df["low"].to_numpy(dtype=np.float64)
            v_arr = df["volume"].to_numpy(dtype=np.float64)
            ts_strs = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").to_numpy()

            s50_arr = closes_s.rolling(50, min_periods=20).mean().to_numpy(dtype=np.float64)
            s20_arr = closes_s.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
            mv_arr = df["volume"].astype(float).rolling(20, min_periods=5).median().to_numpy(dtype=np.float64)

            i = 50
            n = len(c_arr)
            while i < n - 2:
                pivot = float(h_arr[i - 30:i].max())
                prev_close = float(c_arr[i - 1])
                curr_close = float(c_arr[i])
                mv_prev = float(mv_arr[i - 1])
                rel_vol = float(v_arr[i]) / (mv_prev if mv_prev > 1.0 else 1.0)

                if (
                    prev_close <= pivot
                    and curr_close > pivot
                    and curr_close > float(s50_arr[i])
                    and rel_vol >= min_rel_vol
                ):
                    entry_p = curr_close
                    stop_p = entry_p * (1.0 - stop_loss_pct / 100.0)
                    tgt_p = entry_p * (1.0 + take_profit_pct / 100.0)
                    exit_idx = n - 1
                    exit_p = float(c_arr[-1])
                    reason = "Open / End of Sample"

                    for j in range(i + 1, n):
                        if float(l_arr[j]) <= stop_p:
                            exit_idx = j
                            exit_p = stop_p
                            reason = f"Stop Loss (-{stop_loss_pct:.0f}%)"
                            break
                        if float(h_arr[j]) >= tgt_p:
                            exit_idx = j
                            exit_p = tgt_p
                            reason = f"Target (+{take_profit_pct:.0f}%)"
                            break
                        if j - i >= 5 and float(c_arr[j]) < float(s20_arr[j]):
                            exit_idx = j
                            exit_p = float(c_arr[j])
                            reason = "Trailing 20-SMA Exit"
                            break

                    ret_pct = round(((exit_p - entry_p) / max(1e-6, entry_p)) * 100.0, 2)
                    trades.append(
                        BacktestTradeRecord(
                            symbol=sym,
                            entry_date=str(ts_strs[i]),
                            exit_date=str(ts_strs[exit_idx]),
                            entry_price=round(entry_p, 2),
                            exit_price=round(exit_p, 2),
                            return_pct=ret_pct,
                            holding_days=max(1, exit_idx - i),
                            exit_reason=reason,
                        )
                    )
                    i = exit_idx + 3
                else:
                    i += 1

        if not trades:
            return PatternBacktestSummary(
                total_trades=0,
                win_rate_pct=0.0,
                avg_return_pct=0.0,
                profit_factor=0.0,
                max_drawdown_pct=0.0,
                cumulative_return_pct=0.0,
                trades=[],
            )

        trades.sort(key=lambda t: t.entry_date)
        rets = [t.return_pct for t in trades]
        wins = [r for r in rets if r > 0]
        losses = [abs(r) for r in rets if r < 0]

        win_rate = round((len(wins) / len(rets)) * 100.0, 1)
        avg_ret = round(float(np.mean(rets)), 2)
        gross_win = sum(wins)
        gross_loss = sum(losses)
        profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)

        # Compounded equity curve (25% portfolio weight per breakout trade)
        eq = 100.0
        peak = 100.0
        max_dd = 0.0
        eq_curve: list[dict[str, Any]] = [{"trade_num": 0, "date": trades[0].entry_date, "equity": 100.0}]
        for idx_t, t in enumerate(trades, start=1):
            eq *= (1.0 + (t.return_pct / 100.0) * 0.25)
            peak = max(peak, eq)
            dd = ((peak - eq) / peak) * 100.0
            max_dd = max(max_dd, dd)
            eq_curve.append({"trade_num": idx_t, "date": t.exit_date, "equity": round(eq, 2)})

        return PatternBacktestSummary(
            total_trades=len(trades),
            win_rate_pct=win_rate,
            avg_return_pct=avg_ret,
            profit_factor=profit_factor,
            max_drawdown_pct=round(max_dd, 2),
            cumulative_return_pct=round(eq - 100.0, 2),
            trades=list(reversed(trades)),
            equity_curve=eq_curve,
        )

    def generate_pattern_proposal(self, result: PatternScanResult) -> TradeProposal:
        """
        Convert a PatternScanResult into a risk-sized TradeProposal
        for the Human Approval Gate.
        """
        now = datetime.now()
        risk_per_share = max(1.0, abs(result.suggested_entry - result.suggested_stop))
        qty = max(1, math.floor(self.max_risk_per_trade / risk_per_share))
        planned_risk = round(qty * risk_per_share, 2)

        invalidation = [
            f"Daily close below stop loss ₹{result.suggested_stop:,.2f} (Base low / protective stop)",
            f"Failed breakout / squat if price closes back below pivot ₹{result.pivot_price:,.2f}",
            "Breakdown below 50-day moving average on expanding volume",
        ]

        confidence = min(0.95, max(0.55, round(0.55 + (result.rs_rating / 250.0), 2)))

        return TradeProposal(
            id="pat_" + generate_id(),
            symbol=result.symbol,
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=result.suggested_entry,
            stop_loss=result.suggested_stop,
            target_price=result.suggested_target,
            quantity=qty,
            risk_amount=planned_risk,
            risk_reward_ratio=result.risk_reward_ratio,
            confidence=confidence,
            reasoning=(
                f"{result.primary_preset.value} setup ({result.stage.value}) on {result.symbol} ({result.sector}). "
                f"RS Rating: {result.rs_rating:.0f}/99 ({result.quadrant.value}). "
                f"Base age: {result.base_age_weeks}w, Depth: {result.base_depth_pct:.1f}%, "
                f"ATR contraction: {result.atr_contraction_ratio:.2f}x, Pivot: ₹{result.pivot_price:,.2f} "
                f"({result.now_vs_pivot_pct:+.1f}% from pivot)."
            ),
            invalidation_conditions=invalidation,
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=15,
            proposed_at=now,
            expires_at=now + timedelta(seconds=300),
            product=Product.CNC,
        )
