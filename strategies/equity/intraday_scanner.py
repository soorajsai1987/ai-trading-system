"""
Intraday Stock Scanner Strategy Engine.

Detects high-probability intraday setups on NSE equities:
1. Volume Weighted Average Price (VWAP) Crossovers & Pullbacks
2. Opening Range Breakout (ORB - 15 minute)
3. Relative Volume (RVOL >= 2.0x) Surge Detector
4. Day High / Low Momentum Breakouts

Enforces strict intraday risk rules (MIS product type, 3:15 PM auto square-off).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, time
from enum import Enum
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field

from core.models import (
    Exchange,
    Product,
    StrategySource,
    TradeDirection,
    TradeProposal,
    generate_id,
)


INTRADAY_UNIVERSE_SYMBOLS: list[str] = [
    "SBIN",
    "RELIANCE",
    "BHARTIARTL",
    "AXISBANK",
    "ICICIBANK",
    "INFY",
    "TCS",
    "HDFCBANK",
    "KOTAKBANK",
    "LT",
    "BAJFINANCE",
    "MARUTI",
]

_NIFTY500_CSV_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "nifty500_constituents.csv"


def load_intraday_nifty500_meta() -> dict[str, tuple[str, str]]:
    """
    Load full Nifty 500 constituents (symbol -> (company_name, industry))
    from data/nifty500_constituents.csv, falling back to INTRADAY_UNIVERSE_SYMBOLS.
    """
    if _NIFTY500_CSV_PATH.exists():
        try:
            df = pd.read_csv(_NIFTY500_CSV_PATH)
            meta: dict[str, tuple[str, str]] = {}
            for _, row in df.iterrows():
                sym = str(row.get("Symbol", "")).strip().upper()
                if not sym or sym.startswith("DUMMY"):
                    continue
                comp = str(row.get("Company Name", sym)).strip()
                ind = str(row.get("Industry", "NSE Equities")).strip()
                meta[sym] = (comp, ind)
            if meta:
                return meta
        except Exception as exc:
            logger.warning(f"Failed to read Nifty 500 CSV for intraday scanner: {exc}")

    return {sym: (sym, "NSE Equities") for sym in INTRADAY_UNIVERSE_SYMBOLS}


def generate_synthetic_intraday_bars(
    symbol: str,
    base_price: float,
    num_bars: int = 45,
) -> pd.DataFrame:
    """Fallback generator for 5-minute intraday bars starting from 09:15 AM IST."""
    seed = abs(hash(symbol)) % 10000
    rng = np.random.default_rng(seed)

    start_dt = datetime.now().replace(hour=9, minute=15, second=0, microsecond=0)
    timestamps = [start_dt + timedelta(minutes=5 * i) for i in range(num_bars)]

    returns = rng.normal(0.0002, 0.0025, num_bars)
    close_prices = base_price * np.exp(np.cumsum(returns))
    open_prices = np.roll(close_prices, 1)
    open_prices[0] = base_price

    high_prices = np.maximum(open_prices, close_prices) + rng.uniform(0.0005, 0.003, num_bars) * close_prices
    low_prices = np.minimum(open_prices, close_prices) - rng.uniform(0.0005, 0.003, num_bars) * close_prices

    base_vol = rng.integers(15000, 65000, num_bars)
    u_curve = np.linspace(-1, 1, num_bars) ** 2 + 0.5
    volumes = (base_vol * u_curve * rng.uniform(0.8, 2.5, num_bars)).astype(int)

    if symbol in ("ICICIBANK", "INFY", "BHARTIARTL", "SBIN"):
        volumes[-3:] = (volumes[-3:] * 2.8).astype(int)
        close_prices[-1] = high_prices[-1] * 0.999

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": np.round(open_prices, 2),
        "high": np.round(high_prices, 2),
        "low": np.round(low_prices, 2),
        "close": np.round(close_prices, 2),
        "volume": volumes,
    })


class IntradaySignalType(str, Enum):
    """Categorization of intraday setup types."""
    VWAP_BULLISH_CROSS = "VWAP_BULLISH_CROSS"
    VWAP_BEARISH_CROSS = "VWAP_BEARISH_CROSS"
    ORB_BULLISH_BREAKOUT = "ORB_BULLISH_BREAKOUT"
    ORB_BEARISH_BREAKOUT = "ORB_BEARISH_BREAKOUT"
    DAY_HIGH_BREAKOUT = "DAY_HIGH_BREAKOUT"
    DAY_LOW_BREAKDOWN = "DAY_LOW_BREAKDOWN"


class IntradayScanResult(BaseModel):
    """Container for an individual stock's intraday scan output."""
    symbol: str
    ltp: float
    vwap: float
    change_pct: float
    rvol: float
    orb_high: float
    orb_low: float
    day_high: float
    day_low: float
    signal_type: IntradaySignalType
    direction: TradeDirection
    quality_score: float = Field(ge=0.0, le=100.0)
    suggested_entry: float
    suggested_stop: float
    suggested_target: float
    risk_reward_ratio: float
    atr: float
    timestamp: datetime = Field(default_factory=datetime.now)
    description: str


class IntradayBacktestTrade(BaseModel):
    """Single historical VWAP + ORB trade simulated by the backtest engine."""
    symbol: str
    trade_date: str
    direction: str  # "BUY" or "SELL"
    signal_time: str
    exit_time: str
    entry_price: float
    stop_loss: float
    target_price: float
    exit_price: float
    qty: int
    pnl_inr: float
    r_multiple: float
    exit_reason: str


class IntradayBacktestSummary(BaseModel):
    """Aggregated performance summary for VWAP + ORB historical backtest."""
    year_label: str
    data_resolution: str
    orb_window: str
    universe_label: str
    stocks_tested: int
    total_trades: int
    buy_trades: int
    sell_trades: int
    win_rate_pct: float
    buy_win_rate_pct: float
    sell_win_rate_pct: float
    profit_factor: float
    total_pnl_inr: float
    avg_r_multiple: float
    max_drawdown_inr: float
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    period_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    stock_leaderboard: list[dict[str, Any]] = Field(default_factory=list)
    trades: list[IntradayBacktestTrade] = Field(default_factory=list)


class IntradayScanner:
    """
    Intraday scanning and trade proposal generation engine.
    Processes 5-minute / 15-minute intraday bars to detect momentum candidates.
    """

    _SUPPORTS_SIGNAL_TIME = True
    _SUPPORTS_CUSTOM_ORB_WINDOW = True
    _SUPPORTS_BACKTEST = True
    _SUPPORTS_MOMENTUM_TRADING = True
    _SUPPORTS_REVERSAL_TRADING = True
    _SUPPORTS_GAP_AND_GO = True
    _SUPPORTS_EMA_CROSSOVER = True

    def __init__(
        self,
        orb_minutes: int = 15,
        rvol_threshold: float = 1.5,
        max_risk_per_trade: float = 2500.0,
    ) -> None:
        self.orb_minutes = orb_minutes
        self.rvol_threshold = rvol_threshold
        self.max_risk_per_trade = max_risk_per_trade

    @staticmethod
    def _split_latest_session(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Separate the latest trading session from prior days if df spans multiple dates.
        Returns (today_df, prior_df).
        """
        if df.empty:
            return df, pd.DataFrame()

        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else None)
        if ts_col is None:
            return df.reset_index(drop=True), pd.DataFrame()

        ts = pd.to_datetime(df[ts_col])
        dates = ts.dt.date
        unique_dates = dates.unique()
        if len(unique_dates) <= 1:
            return df.reset_index(drop=True), pd.DataFrame()

        latest_date = max(unique_dates)
        today_df = df[dates == latest_date].reset_index(drop=True)
        prior_df = df[dates < latest_date].reset_index(drop=True)
        return today_df, prior_df

    @staticmethod
    def calculate_vwap(df: pd.DataFrame) -> pd.Series:
        """
        Calculate Volume Weighted Average Price (VWAP) for intraday data.
        VWAP = Cumulative(Typical_Price * Volume) / Cumulative(Volume)
        """
        if df.empty or "volume" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"]
        low = df["low"]
        close = df["close"]
        volume = df["volume"].replace(0, 1)

        typical_price = (high + low + close) / 3.0
        pv = typical_price * volume
        cum_pv = pv.cumsum()
        cum_vol = volume.cumsum()

        vwap = cum_pv / cum_vol
        return vwap

    @staticmethod
    def calculate_orb(df: pd.DataFrame, minutes: int = 15) -> tuple[float, float]:
        """
        Calculate the Opening Range High and Low over the first N minutes of the session.
        Assumes data starts at 09:15 AM IST.
        """
        if df.empty:
            return 0.0, 0.0

        # Estimate bars in opening range (assuming 5-min bars: 15m = 3 bars)
        num_bars = max(1, minutes // 5)
        orb_slice = df.iloc[:num_bars]

        orb_high = float(orb_slice["high"].max())
        orb_low = float(orb_slice["low"].min())
        return orb_high, orb_low

    @staticmethod
    def _parse_hhmm(hhmm: str, default_h: int = 9, default_m: int = 15) -> time:
        """Parse 'HH:MM' into datetime.time safely."""
        try:
            parts = str(hhmm).strip().split(":")
            return time(int(parts[0]), int(parts[1]))
        except Exception:
            return time(default_h, default_m)

    @classmethod
    def calculate_orb_window(
        cls,
        df: pd.DataFrame,
        orb_start: str = "09:15",
        orb_end: str = "09:30",
    ) -> tuple[float, float, int, int, int]:
        """
        Calculate ORB High/Low for an arbitrary [orb_start, orb_end) IST window.
        Returns (orb_high, orb_low, start_idx, end_idx, duration_minutes).
        """
        if df.empty:
            return 0.0, 0.0, 0, 0, 15

        start_t = cls._parse_hhmm(orb_start, 9, 15)
        end_t = cls._parse_hhmm(orb_end, 9, 30)
        start_mins = start_t.hour * 60 + start_t.minute
        end_mins = end_t.hour * 60 + end_t.minute
        dur_mins = max(5, end_mins - start_mins)

        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else None)
        if ts_col is not None:
            ts_series = pd.to_datetime(df[ts_col], errors="coerce")
            t_vals = ts_series.dt.time
            mask = (t_vals >= start_t) & (t_vals < end_t)
            matched_idx = np.flatnonzero(mask.fillna(False).to_numpy())
            if len(matched_idx) > 0:
                s_idx = int(matched_idx[0])
                e_idx = int(matched_idx[-1])
                orb_slice = df.iloc[s_idx : e_idx + 1]
                return float(orb_slice["high"].max()), float(orb_slice["low"].min()), s_idx, e_idx, dur_mins

        num_bars = max(1, min(len(df), dur_mins // 5))
        orb_slice = df.iloc[:num_bars]
        return float(orb_slice["high"].max()), float(orb_slice["low"].min()), 0, num_bars - 1, dur_mins

    @staticmethod
    def calculate_rvol(
        df: pd.DataFrame,
        lookback_bars: int = 10,
        prior_df: pd.DataFrame | None = None,
    ) -> float:
        """
        Calculate Relative Volume (RVOL) = current bar volume / average baseline volume.
        """
        if len(df) < 2 or "volume" not in df.columns:
            return 1.0

        # Use latest non-zero volume bar if the very last auction tick had 0 volume
        nonzero_curr = df["volume"][df["volume"] > 0]
        if nonzero_curr.empty:
            return 1.0
        current_vol = float(df["volume"].iloc[-1])
        if current_vol <= 0:
            current_vol = float(nonzero_curr.iloc[-1])

        if prior_df is not None and not prior_df.empty and "volume" in prior_df.columns:
            prior_nz = prior_df["volume"][prior_df["volume"] > 0]
            if not prior_nz.empty:
                avg_vol = float(prior_nz.mean())
                if avg_vol > 0:
                    return round(current_vol / avg_vol, 2)

        prior_vol = df["volume"].iloc[:-1]
        window = min(lookback_bars, len(prior_vol))
        prior_slice = prior_vol.iloc[-window:]
        if (prior_slice == 0).any() and (prior_slice > 0).any():
            prior_slice = prior_slice[prior_slice > 0]
        avg_vol = float(prior_slice.mean())

        if avg_vol <= 0:
            return 1.0
        return round(current_vol / avg_vol, 2)

    @staticmethod
    def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range on intraday bars."""
        if len(df) < 2:
            return float(df["high"].iloc[-1] - df["low"].iloc[-1]) if not df.empty else 1.0

        high = df["high"]
        low = df["low"]
        close = df["close"]
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_series = tr.rolling(window=min(period, len(df)), min_periods=1).mean()
        return round(float(atr_series.iloc[-1]), 2)

    def get_session_metrics(self, symbol: str, df: pd.DataFrame) -> dict[str, Any] | None:
        """Compute live intraday session telemetry (LTP, VWAP, ORB, RVOL, Change%) for any stock."""
        today_df, prior_df = self._split_latest_session(df)
        if today_df.empty or len(today_df) < 3:
            return None

        vwap_series = self.calculate_vwap(today_df)
        curr_vwap = float(vwap_series.iloc[-1])
        orb_high, orb_low = self.calculate_orb(today_df, minutes=self.orb_minutes)
        rvol = self.calculate_rvol(today_df, prior_df=prior_df)
        atr = max(0.5, self.calculate_atr(today_df))

        curr_close = float(today_df["close"].iloc[-1])
        day_open = float(today_df["open"].iloc[0])
        ref_close = float(prior_df["close"].iloc[-1]) if not prior_df.empty else day_open
        day_high = float(today_df["high"].max())
        day_low = float(today_df["low"].min())
        change_pct = round(((curr_close - ref_close) / ref_close) * 100.0, 2) if ref_close > 0 else 0.0

        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        last_ts = today_df[ts_col].iloc[-1] if ts_col else datetime.now()

        return {
            "symbol": symbol,
            "today_df": today_df,
            "vwap_series": vwap_series,
            "ltp": round(curr_close, 2),
            "vwap": round(curr_vwap, 2),
            "orb_high": round(orb_high, 2),
            "orb_low": round(orb_low, 2),
            "rvol": rvol,
            "atr": atr,
            "day_open": round(day_open, 2),
            "ref_close": round(ref_close, 2),
            "day_high": round(day_high, 2),
            "day_low": round(day_low, 2),
            "change_pct": change_pct,
            "last_timestamp": last_ts,
        }

    def scan_stock(self, symbol: str, df: pd.DataFrame) -> IntradayScanResult | None:
        """
        Scan a single stock's intraday price history for momentum signals.
        Returns IntradayScanResult if a valid setup triggers, else None.
        """
        metrics = self.get_session_metrics(symbol, df)
        if not metrics:
            return None

        today_df = metrics["today_df"]
        vwap_series = metrics["vwap_series"]
        curr_vwap = metrics["vwap"]
        orb_high = metrics["orb_high"]
        orb_low = metrics["orb_low"]
        rvol = metrics["rvol"]
        atr = metrics["atr"]
        curr_close = metrics["ltp"]
        day_high = metrics["day_high"]
        day_low = metrics["day_low"]
        change_pct = metrics["change_pct"]

        prev_close = float(today_df["close"].iloc[-2]) if len(today_df) >= 2 else curr_close
        prev_vwap = float(vwap_series.iloc[-2]) if len(vwap_series) >= 2 else curr_vwap

        # ── Check Setups ──
        signal_type: IntradaySignalType | None = None
        direction: TradeDirection | None = None
        quality_score = 50.0
        desc = ""

        # Setup 1: 15-Minute ORB Breakout (Bullish)
        if curr_close > orb_high and prev_close <= orb_high:
            signal_type = IntradaySignalType.ORB_BULLISH_BREAKOUT
            direction = TradeDirection.BUY
            quality_score = 85.0 if rvol >= self.rvol_threshold else 72.0
            desc = f"15-minute Opening Range Breakout above ₹{orb_high:.2f} with {rvol:.1f}x RVOL."

        # Setup 2: VWAP Bullish Crossover
        elif curr_close > curr_vwap and prev_close <= prev_vwap:
            signal_type = IntradaySignalType.VWAP_BULLISH_CROSS
            direction = TradeDirection.BUY
            quality_score = 80.0 if rvol >= self.rvol_threshold else 68.0
            desc = f"Crossed above VWAP (₹{curr_vwap:.2f}) with expanding volume ({rvol:.1f}x RVOL)."

        # Setup 3: Day High Breakout with Volume
        elif curr_close >= (day_high * 0.998) and curr_close > curr_vwap:
            signal_type = IntradaySignalType.DAY_HIGH_BREAKOUT
            direction = TradeDirection.BUY
            quality_score = 82.0 if rvol >= self.rvol_threshold else 70.0
            desc = f"Testing Day High (₹{day_high:.2f}) holding firmly above rising VWAP."

        # Setup 4: ORB Bearish Breakdown
        elif curr_close < orb_low and prev_close >= orb_low:
            signal_type = IntradaySignalType.ORB_BEARISH_BREAKOUT
            direction = TradeDirection.SELL
            quality_score = 82.0 if rvol >= self.rvol_threshold else 68.0
            desc = f"15-minute Opening Range Breakdown below ₹{orb_low:.2f} with {rvol:.1f}x RVOL."

        # Setup 5: VWAP Bearish Breakdown
        elif curr_close < curr_vwap and prev_close >= prev_vwap:
            signal_type = IntradaySignalType.VWAP_BEARISH_CROSS
            direction = TradeDirection.SELL
            quality_score = 78.0 if rvol >= self.rvol_threshold else 65.0
            desc = f"Crossed below VWAP (₹{curr_vwap:.2f}) with sell pressure ({rvol:.1f}x RVOL)."

        # Setup 6: Sustained Bullish ORB / VWAP Trend
        elif curr_close > curr_vwap and curr_close > orb_high and (change_pct >= 0.75 or rvol >= self.rvol_threshold):
            signal_type = IntradaySignalType.ORB_BULLISH_BREAKOUT
            direction = TradeDirection.BUY
            quality_score = 78.0 if rvol >= self.rvol_threshold else 70.0
            desc = f"Sustained ORB breakout (+{change_pct:.2f}%) holding above VWAP (₹{curr_vwap:.2f}) and 15m ORB High (₹{orb_high:.2f})."

        # Setup 7: Sustained Bearish ORB / VWAP Trend
        elif curr_close < curr_vwap and curr_close < orb_low and (change_pct <= -0.75 or rvol >= self.rvol_threshold):
            signal_type = IntradaySignalType.ORB_BEARISH_BREAKOUT
            direction = TradeDirection.SELL
            quality_score = 76.0 if rvol >= self.rvol_threshold else 68.0
            desc = f"Sustained bearish breakdown ({change_pct:.2f}%) below VWAP (₹{curr_vwap:.2f}) and 15m ORB Low (₹{orb_low:.2f})."

        # Setup 8: Day Low Breakdown
        elif curr_close <= (day_low * 1.002) and curr_close < curr_vwap:
            signal_type = IntradaySignalType.DAY_LOW_BREAKDOWN
            direction = TradeDirection.SELL
            quality_score = 79.0 if rvol >= self.rvol_threshold else 67.0
            desc = f"Testing Day Low (₹{day_low:.2f}) with bearish pressure below VWAP."

        # Fallback continuation setup: Strong trend above VWAP with high RVOL
        elif curr_close > curr_vwap and rvol >= self.rvol_threshold and change_pct > 1.0:
            signal_type = IntradaySignalType.VWAP_BULLISH_CROSS
            direction = TradeDirection.BUY
            quality_score = 75.0
            desc = f"Strong intraday trend (+{change_pct}%) sustaining above VWAP with {rvol:.1f}x RVOL."

        if not signal_type or not direction:
            return None

        # Sizing & levels calculation (ATR-based)
        if direction == TradeDirection.BUY:
            entry = curr_close
            stop = round(max(day_low, entry - 1.5 * atr), 2)
            if stop >= entry:
                stop = round(entry - max(1.0, atr), 2)
            risk_per_share = max(1.0, entry - stop)
            target = round(entry + 2.5 * risk_per_share, 2)
        else:
            entry = curr_close
            stop = round(min(day_high, entry + 1.5 * atr), 2)
            if stop <= entry:
                stop = round(entry + max(1.0, atr), 2)
            risk_per_share = max(1.0, stop - entry)
            target = round(entry - 2.5 * risk_per_share, 2)

        rr_ratio = round(abs(target - entry) / risk_per_share, 2)

        return IntradayScanResult(
            symbol=symbol,
            ltp=curr_close,
            vwap=round(curr_vwap, 2),
            change_pct=change_pct,
            rvol=rvol,
            orb_high=round(orb_high, 2),
            orb_low=round(orb_low, 2),
            day_high=round(day_high, 2),
            day_low=round(day_low, 2),
            signal_type=signal_type,
            direction=direction,
            quality_score=quality_score,
            suggested_entry=round(entry, 2),
            suggested_stop=round(stop, 2),
            suggested_target=round(target, 2),
            risk_reward_ratio=rr_ratio,
            atr=atr,
            description=desc,
        )

    def generate_intraday_proposal(self, result: IntradayScanResult) -> TradeProposal:
        """
        Convert an IntradayScanResult into a fully validated TradeProposal
        configured for MIS intraday execution with a 120-second approval timer.
        """
        now = datetime.now()
        risk_per_share = max(0.5, abs(result.suggested_entry - result.suggested_stop))
        qty = max(1, math.floor(self.max_risk_per_trade / risk_per_share))
        planned_risk = round(qty * risk_per_share, 2)

        invalidation = [
            f"Price crosses back through VWAP at ₹{result.vwap:.2f}",
            "Mandatory intraday square-off triggers at 3:15 PM IST",
            "Intraday bar volume drops below 0.8x 5-minute rolling average",
        ]

        return TradeProposal(
            id="intra_" + generate_id(),
            symbol=result.symbol,
            exchange=Exchange.NSE,
            direction=result.direction,
            entry_price=result.suggested_entry,
            stop_loss=result.suggested_stop,
            target_price=result.suggested_target,
            quantity=qty,
            risk_amount=planned_risk,
            risk_reward_ratio=result.risk_reward_ratio,
            confidence=round(result.quality_score / 100.0, 2),
            reasoning=(
                f"Intraday {result.signal_type.value} on {result.symbol}. "
                f"{result.description} VWAP at ₹{result.vwap:.2f}, Day Range: ₹{result.day_low:.2f} - ₹{result.day_high:.2f}. "
                f"RVOL: {result.rvol:.1f}x. Product: MIS with mandatory 3:15 PM square-off."
            ),
            invalidation_conditions=invalidation,
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=0,
            proposed_at=now,
            expires_at=now + timedelta(seconds=120),  # 2-minute fast expiry for intraday
            product=Product.MIS,
        )

    def evaluate_vwap_orb_rules(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_above_vwap: bool | None = None,
        orb_start: str = "09:15",
        orb_end: str = "09:30",
    ) -> dict[str, Any] | None:
        """
        Evaluate exact VWAP + Opening Range Breakout (5m candle) Buy/Sell rules
        for a configurable [orb_start, orb_end) IST window:
        - VWAP pressure check
        - Opening Range High / Low breakout with 5m candle close after orb_end
        - Volume > 1.5x average of previous 20 non-zero candles
        - NIFTY 50 vs VWAP trend alignment (preferred)
        - Breakout candle Low/High SL & 1:2 minimum Risk-Reward target
        """
        today_df, prior_df = self._split_latest_session(df)
        if today_df.empty or len(today_df) < 3:
            return None

        vwap_s = self.calculate_vwap(today_df)
        orb_high, orb_low, orb_start_idx, orb_end_idx, orb_mins = self.calculate_orb_window(
            today_df, orb_start=orb_start, orb_end=orb_end
        )

        last_bar = today_df.iloc[-1]
        ltp = round(float(last_bar["close"]), 2)
        bar_high = round(float(last_bar["high"]), 2)
        bar_low = round(float(last_bar["low"]), 2)
        vwap = round(float(vwap_s.iloc[-1]), 2)
        orb_finished = (len(today_df) - 1) > orb_end_idx

        # Previous 20 non-zero candle average volume (combining prior session tail if needed)
        hist_vols_parts: list[pd.Series] = []
        if prior_df is not None and not prior_df.empty and "volume" in prior_df.columns:
            hist_vols_parts.append(prior_df["volume"].astype(float))
        if len(today_df) > 1:
            hist_vols_parts.append(today_df["volume"].iloc[:-1].astype(float))

        if hist_vols_parts:
            all_prev_vols = pd.concat(hist_vols_parts, ignore_index=True)
            nz_prev = all_prev_vols[all_prev_vols > 0].tail(20)
            avg_vol_20 = float(nz_prev.mean()) if not nz_prev.empty else 1.0
        else:
            avg_vol_20 = 1.0

        curr_vol = float(last_bar["volume"])
        if curr_vol <= 0 and len(today_df) >= 2:
            nz_curr = today_df["volume"][today_df["volume"] > 0]
            curr_vol = float(nz_curr.iloc[-1]) if not nz_curr.empty else 0.0
        vol_ratio_20 = round(curr_vol / max(1.0, avg_vol_20), 2)

        vol_ok = bool(vol_ratio_20 > 1.5)
        buy_checks = {
            "above_vwap": bool(ltp > vwap),
            "breaks_orb_high": bool(orb_finished and ltp > orb_high and orb_high > 0),
            "candle_close": bool(orb_finished and ltp > orb_high),
            "vol_1_5x": vol_ok,
            "nifty_trend": True if nifty_above_vwap is True else (None if nifty_above_vwap is None else False),
        }
        sell_checks = {
            "below_vwap": bool(ltp < vwap),
            "breaks_orb_low": bool(orb_finished and ltp < orb_low and orb_low > 0),
            "candle_close": bool(orb_finished and ltp < orb_low),
            "vol_1_5x": vol_ok,
            "nifty_trend": True if nifty_above_vwap is False else (None if nifty_above_vwap is None else False),
        }

        buy_core_pass = buy_checks["above_vwap"] and buy_checks["breaks_orb_high"] and buy_checks["vol_1_5x"]
        sell_core_pass = sell_checks["below_vwap"] and sell_checks["breaks_orb_low"] and sell_checks["vol_1_5x"]

        if buy_core_pass:
            signal_side = "BUY"
            entry = ltp
            stop = round(min(bar_low, entry * 0.996), 2)
            risk_ps = max(0.5, entry - stop)
            target = round(entry + 2.0 * risk_ps, 2)
        elif sell_core_pass:
            signal_side = "SELL"
            entry = ltp
            stop = round(max(bar_high, entry * 1.004), 2)
            risk_ps = max(0.5, stop - entry)
            target = round(entry - 2.0 * risk_ps, 2)
        else:
            # Show nearest side plan for educational inspection
            is_bull_bias = ltp >= vwap
            signal_side = "WATCH (LONG)" if is_bull_bias else "WATCH (SHORT)"
            entry = round(max(orb_high, ltp) if is_bull_bias else min(orb_low, ltp), 2)
            stop = round(min(bar_low, entry * 0.995) if is_bull_bias else max(bar_high, entry * 1.005), 2)
            risk_ps = max(0.5, abs(entry - stop))
            target = round(entry + 2.0 * risk_ps if is_bull_bias else entry - 2.0 * risk_ps, 2)

        buy_score = sum(1 for k in ("above_vwap", "breaks_orb_high", "candle_close", "vol_1_5x") if buy_checks[k]) + (1 if buy_checks["nifty_trend"] is True else 0)
        sell_score = sum(1 for k in ("below_vwap", "breaks_orb_low", "candle_close", "vol_1_5x") if sell_checks[k]) + (1 if sell_checks["nifty_trend"] is True else 0)

        # Extract exact IST bar clock time & locate confirmed breakout bar timestamp
        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        bar_time = "—"
        bar_date = ""
        signal_time = ""
        signal_bar_idx: int | None = None

        if ts_col is not None:
            ts_series = pd.to_datetime(today_df[ts_col], errors="coerce")
            last_ts = ts_series.iloc[-1]
            if pd.notna(last_ts):
                bar_time = last_ts.strftime("%H:%M")
                bar_date = last_ts.strftime("%d %b %Y")

            if signal_side in ("BUY", "SELL"):
                prior_nz_list: list[float] = []
                if prior_df is not None and not prior_df.empty and "volume" in prior_df.columns:
                    pv = prior_df["volume"].astype(float)
                    prior_nz_list = pv[pv > 0].tail(20).tolist()

                closes_arr = today_df["close"].astype(float).tolist()
                vols_arr = today_df["volume"].astype(float).tolist()
                vwaps_arr = vwap_s.astype(float).tolist()
                rolling_nz = list(prior_nz_list)

                for idx_b in range(len(today_df)):
                    v_b = vols_arr[idx_b]
                    if idx_b > orb_end_idx and len(rolling_nz) > 0:
                        avg_20_b = sum(rolling_nz[-20:]) / len(rolling_nz[-20:])
                        c_b = closes_arr[idx_b]
                        vw_b = vwaps_arr[idx_b]
                        vol_b_eff = v_b if v_b > 0 else (rolling_nz[-1] if rolling_nz else 0.0)
                        if vol_b_eff > 1.5 * max(1.0, avg_20_b):
                            matched = (
                                (signal_side == "BUY" and c_b > vw_b and c_b > orb_high and orb_high > 0)
                                or (signal_side == "SELL" and c_b < vw_b and c_b < orb_low and orb_low > 0)
                            )
                            if matched:
                                ts_b = ts_series.iloc[idx_b]
                                signal_bar_idx = idx_b
                                signal_time = ts_b.strftime("%H:%M") if pd.notna(ts_b) else bar_time
                                break
                    if v_b > 0:
                        rolling_nz.append(v_b)

                if not signal_time:
                    signal_bar_idx = len(today_df) - 1
                    signal_time = bar_time

        return {
            "symbol": symbol,
            "today_df": today_df,
            "vwap_series": vwap_s,
            "ltp": ltp,
            "vwap": vwap,
            "orb_high": round(orb_high, 2),
            "orb_low": round(orb_low, 2),
            "orb_start": orb_start,
            "orb_end": orb_end,
            "orb_minutes": orb_mins,
            "orb_start_idx": orb_start_idx,
            "orb_end_idx": orb_end_idx,
            "bar_high": bar_high,
            "bar_low": bar_low,
            "curr_vol": int(curr_vol),
            "avg_vol_20": round(avg_vol_20, 1),
            "vol_ratio_20": vol_ratio_20,
            "signal_side": signal_side,
            "bar_time": bar_time,
            "bar_date": bar_date,
            "signal_time": signal_time,
            "signal_bar_idx": signal_bar_idx,
            "buy_checks": buy_checks,
            "sell_checks": sell_checks,
            "buy_score": buy_score,
            "sell_score": sell_score,
            "entry": entry,
            "stop": stop,
            "target": target,
            "rr_ratio": 2.0,
        }

    @staticmethod
    def _build_nifty_bias_map(nifty_df: pd.DataFrame | None) -> tuple[dict[Any, bool], dict[Any, bool]]:
        """Precompute NIFTY 50 vs VWAP (intraday) or vs 20-SMA (daily) directional maps."""
        bar_map: dict[Any, bool] = {}
        day_map: dict[Any, bool] = {}
        if nifty_df is None or nifty_df.empty:
            return bar_map, day_map

        ts_col = "timestamp" if "timestamp" in nifty_df.columns else ("date" if "date" in nifty_df.columns else None)
        if ts_col is None:
            return bar_map, day_map

        work = nifty_df.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if work.empty:
            return bar_map, day_map

        work["_d"] = work["_ts"].dt.date
        bars_per_day = float(work.groupby("_d").size().median())
        if bars_per_day >= 2:
            tp = (work["high"].astype(float) + work["low"].astype(float) + work["close"].astype(float)) / 3.0
            vol = work["volume"].astype(float).replace(0, 1.0)
            vwap_s = (tp * vol).groupby(work["_d"]).cumsum() / vol.groupby(work["_d"]).cumsum()
            above = work["close"].astype(float) > vwap_s
            for ts_v, ab in zip(work["_ts"], above):
                bar_map[ts_v] = bool(ab)
            last_day = work.groupby("_d").last()
            last_ab = (last_day["close"].astype(float) > vwap_s.groupby(work["_d"]).last())
            for d_v, ab in last_ab.items():
                day_map[d_v] = bool(ab)
        else:
            sma20 = work["close"].astype(float).rolling(20, min_periods=1).mean()
            above = work["close"].astype(float) > sma20
            for d_v, ab in zip(work["_d"], above):
                day_map[d_v] = bool(ab)
        return bar_map, day_map

    def backtest_symbol_intraday(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_df: pd.DataFrame | None = None,
        year: int | None = None,
        orb_start: str = "09:15",
        orb_end: str = "09:30",
        direction_filter: str = "BOTH",
        rvol_threshold: float = 1.5,
        rr_ratio: float = 2.0,
        risk_per_trade: float = 2500.0,
        use_nifty_bias: bool = True,
    ) -> list[IntradayBacktestTrade]:
        """
        Simulate VWAP + ORB trades on historical intraday (5m / 60m) or daily (1d) bars.
        Optionally filters output trades to a specific calendar year while keeping prior
        bars for rolling 20-candle volume warmup.
        """
        if df is None or df.empty:
            return []

        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else None)
        if ts_col is None:
            return []

        work = df.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 4:
            return []

        work["_date"] = work["_ts"].dt.date
        median_bpd = float(work.groupby("_date").size().median())
        nifty_bar_bias, nifty_day_bias = self._build_nifty_bias_map(nifty_df) if use_nifty_bias else ({}, {})
        trades: list[IntradayBacktestTrade] = []

        if median_bpd >= 2:
            rolling_nz: list[float] = []
            for trade_date, day_df in work.groupby("_date", sort=True):
                day_df = day_df.reset_index(drop=True)
                vols_arr = day_df["volume"].astype(float).tolist()

                if (year is not None and trade_date.year != year) or len(day_df) < 3:
                    for v_b in vols_arr:
                        if v_b > 0:
                            rolling_nz.append(v_b)
                    continue

                vwap_s = self.calculate_vwap(day_df)
                orb_high, orb_low, _, orb_end_idx, _ = self.calculate_orb_window(
                    day_df, orb_start=orb_start, orb_end=orb_end
                )
                opens_arr = day_df["open"].astype(float).tolist()
                highs_arr = day_df["high"].astype(float).tolist()
                lows_arr = day_df["low"].astype(float).tolist()
                closes_arr = day_df["close"].astype(float).tolist()
                vwaps_arr = vwap_s.astype(float).tolist()
                ts_list = day_df["_ts"].tolist()

                entered_today = False
                for idx_b in range(len(day_df)):
                    v_b = vols_arr[idx_b]
                    if (
                        not entered_today
                        and orb_end_idx < idx_b < len(day_df) - 1
                        and len(rolling_nz) >= 5
                    ):
                        win_vols = rolling_nz[-20:]
                        avg_20 = sum(win_vols) / len(win_vols)
                        vol_eff = v_b if v_b > 0 else rolling_nz[-1]
                        if vol_eff > rvol_threshold * max(1.0, avg_20):
                            c_b = closes_arr[idx_b]
                            vw_b = vwaps_arr[idx_b]
                            n_bias = nifty_bar_bias.get(ts_list[idx_b], nifty_day_bias.get(trade_date)) if use_nifty_bias else None

                            can_buy = (
                                direction_filter in ("BOTH", "BUY")
                                and orb_high > 0
                                and c_b > vw_b
                                and c_b > orb_high
                                and (n_bias is None or n_bias is True)
                            )
                            can_sell = (
                                direction_filter in ("BOTH", "SELL")
                                and orb_low > 0
                                and c_b < vw_b
                                and c_b < orb_low
                                and (n_bias is None or n_bias is False)
                            )

                            if can_buy or can_sell:
                                is_buy = can_buy
                                side_str = "BUY" if is_buy else "SELL"
                                entry_p = round(c_b, 2)
                                stop_p = round(min(lows_arr[idx_b], entry_p * 0.996) if is_buy else max(highs_arr[idx_b], entry_p * 1.004), 2)
                                risk_ps = max(0.5, abs(entry_p - stop_p))
                                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                                qty = max(1, math.floor(risk_per_trade / risk_ps))

                                exit_p = closes_arr[-1]
                                exit_t = ts_list[-1].strftime("%H:%M")
                                reason = "EOD Square-Off"
                                for j in range(idx_b + 1, len(day_df)):
                                    t_j = ts_list[j]
                                    if is_buy:
                                        if lows_arr[j] <= stop_p:
                                            exit_p = stop_p
                                            exit_t = t_j.strftime("%H:%M")
                                            reason = "Stop Loss"
                                            break
                                        if highs_arr[j] >= target_p:
                                            exit_p = target_p
                                            exit_t = t_j.strftime("%H:%M")
                                            reason = f"Target (1:{rr_ratio:g})"
                                            break
                                    else:
                                        if highs_arr[j] >= stop_p:
                                            exit_p = stop_p
                                            exit_t = t_j.strftime("%H:%M")
                                            reason = "Stop Loss"
                                            break
                                        if lows_arr[j] <= target_p:
                                            exit_p = target_p
                                            exit_t = t_j.strftime("%H:%M")
                                            reason = f"Target (1:{rr_ratio:g})"
                                            break
                                    if t_j.hour == 15 and t_j.minute >= 15:
                                        exit_p = closes_arr[j]
                                        exit_t = t_j.strftime("%H:%M")
                                        reason = "15:15 Square-Off"
                                        break

                                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                                trades.append(
                                    IntradayBacktestTrade(
                                        symbol=symbol,
                                        trade_date=trade_date.strftime("%Y-%m-%d"),
                                        direction=side_str,
                                        signal_time=ts_list[idx_b].strftime("%H:%M"),
                                        exit_time=exit_t,
                                        entry_price=entry_p,
                                        stop_loss=stop_p,
                                        target_price=target_p,
                                        exit_price=round(exit_p, 2),
                                        qty=qty,
                                        pnl_inr=pnl_inr,
                                        r_multiple=r_mult,
                                        exit_reason=reason,
                                    )
                                )
                                entered_today = True

                    if v_b > 0:
                        rolling_nz.append(v_b)
        else:
            # Daily historical multi-year simulation proxy (1D candles for 2021-2023 / multi-year)
            opens_arr = work["open"].astype(float).tolist()
            highs_arr = work["high"].astype(float).tolist()
            lows_arr = work["low"].astype(float).tolist()
            closes_arr = work["close"].astype(float).tolist()
            vols_arr = work["volume"].astype(float).tolist()
            tp_s = (work["high"].astype(float) + work["low"].astype(float) + work["close"].astype(float)) / 3.0
            vwap20_s = ((tp_s * work["volume"].astype(float)).rolling(20, min_periods=1).sum() / work["volume"].astype(float).replace(0, 1).rolling(20, min_periods=1).sum()).tolist()
            dates_list = work["_date"].tolist()

            for i in range(21, len(work)):
                d_i = dates_list[i]
                if year is not None and d_i.year != year:
                    continue
                prev_vols = [v for v in vols_arr[max(0, i - 20):i] if v > 0]
                if not prev_vols:
                    continue
                avg_20 = sum(prev_vols) / len(prev_vols)
                if vols_arr[i] <= rvol_threshold * max(1.0, avg_20):
                    continue

                prev_hi = highs_arr[i - 1]
                prev_lo = lows_arr[i - 1]
                c_i = closes_arr[i]
                vw_i = vwap20_s[i]
                n_bias = nifty_day_bias.get(d_i) if use_nifty_bias else None

                can_buy = (
                    direction_filter in ("BOTH", "BUY")
                    and opens_arr[i] > 0
                    and c_i > vw_i
                    and c_i > prev_hi
                    and (n_bias is None or n_bias is True)
                )
                can_sell = (
                    direction_filter in ("BOTH", "SELL")
                    and opens_arr[i] > 0
                    and c_i < vw_i
                    and c_i < prev_lo
                    and (n_bias is None or n_bias is False)
                )
                if not (can_buy or can_sell):
                    continue

                is_buy = can_buy
                entry_p = round(c_i, 2)
                stop_p = round(min(lows_arr[i], entry_p * 0.99) if is_buy else max(highs_arr[i], entry_p * 1.01), 2)
                risk_ps = max(0.5, abs(entry_p - stop_p))
                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                qty = max(1, math.floor(risk_per_trade / risk_ps))

                if i + 1 < len(work):
                    nh, nl, nc = highs_arr[i + 1], lows_arr[i + 1], closes_arr[i + 1]
                    if is_buy:
                        if nl <= stop_p:
                            exit_p, reason = stop_p, "Stop Loss"
                        elif nh >= target_p:
                            exit_p, reason = target_p, f"Target (1:{rr_ratio:g})"
                        else:
                            exit_p, reason = nc, "Next Close Exit"
                    else:
                        if nh >= stop_p:
                            exit_p, reason = stop_p, "Stop Loss"
                        elif nl <= target_p:
                            exit_p, reason = target_p, f"Target (1:{rr_ratio:g})"
                        else:
                            exit_p, reason = nc, "Next Close Exit"
                else:
                    exit_p, reason = c_i, "End of Sample"

                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                trades.append(
                    IntradayBacktestTrade(
                        symbol=symbol,
                        trade_date=d_i.strftime("%Y-%m-%d"),
                        direction="BUY" if is_buy else "SELL",
                        signal_time="Daily Close",
                        exit_time="Next Session",
                        entry_price=entry_p,
                        stop_loss=stop_p,
                        target_price=target_p,
                        exit_price=round(exit_p, 2),
                        qty=qty,
                        pnl_inr=pnl_inr,
                        r_multiple=r_mult,
                        exit_reason=reason,
                    )
                )

        return trades

    @staticmethod
    def aggregate_backtest(
        trades: list[IntradayBacktestTrade],
        year_label: str,
        data_resolution: str,
        orb_window: str,
        universe_label: str,
        stocks_tested: int,
        group_by_year: bool = False,
    ) -> IntradayBacktestSummary:
        """Aggregate simulated trades into metrics, equity curve, period table & stock leaderboard."""
        if not trades:
            return IntradayBacktestSummary(
                year_label=year_label,
                data_resolution=data_resolution,
                orb_window=orb_window,
                universe_label=universe_label,
                stocks_tested=stocks_tested,
                total_trades=0,
                buy_trades=0,
                sell_trades=0,
                win_rate_pct=0.0,
                buy_win_rate_pct=0.0,
                sell_win_rate_pct=0.0,
                profit_factor=0.0,
                total_pnl_inr=0.0,
                avg_r_multiple=0.0,
                max_drawdown_inr=0.0,
            )

        ordered = sorted(trades, key=lambda t: (t.trade_date, t.signal_time, t.symbol))
        buy_list = [t for t in ordered if t.direction == "BUY"]
        sell_list = [t for t in ordered if t.direction == "SELL"]
        wins = [t.pnl_inr for t in ordered if t.pnl_inr > 0]
        losses = [abs(t.pnl_inr) for t in ordered if t.pnl_inr < 0]

        win_rate = round(len(wins) / len(ordered) * 100.0, 1)
        buy_wr = round(sum(1 for t in buy_list if t.pnl_inr > 0) / len(buy_list) * 100.0, 1) if buy_list else 0.0
        sell_wr = round(sum(1 for t in sell_list if t.pnl_inr > 0) / len(sell_list) * 100.0, 1) if sell_list else 0.0
        gross_win = sum(wins)
        gross_loss = sum(losses)
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
        total_pnl = round(sum(t.pnl_inr for t in ordered), 2)
        avg_r = round(float(np.mean([t.r_multiple for t in ordered])), 2)

        # Daily aggregated equity curve & max drawdown
        daily_pnl: dict[str, float] = {}
        for t in ordered:
            daily_pnl[t.trade_date] = daily_pnl.get(t.trade_date, 0.0) + t.pnl_inr

        cum_pnl = 0.0
        peak_pnl = 0.0
        max_dd = 0.0
        eq_curve: list[dict[str, Any]] = []
        for d_str in sorted(daily_pnl.keys()):
            cum_pnl = round(cum_pnl + daily_pnl[d_str], 2)
            peak_pnl = max(peak_pnl, cum_pnl)
            dd = round(peak_pnl - cum_pnl, 2)
            max_dd = max(max_dd, dd)
            eq_curve.append({"date": d_str, "daily_pnl_inr": round(daily_pnl[d_str], 2), "cum_pnl_inr": cum_pnl, "drawdown_inr": -dd})

        # Monthly or Yearly breakdown
        buckets: dict[str, list[IntradayBacktestTrade]] = {}
        for t in ordered:
            p_key = t.trade_date[:4] if group_by_year else t.trade_date[:7]
            buckets.setdefault(p_key, []).append(t)

        period_rows: list[dict[str, Any]] = []
        for p_key in sorted(buckets.keys()):
            b_trades = buckets[p_key]
            b_wins = sum(1 for t in b_trades if t.pnl_inr > 0)
            b_pnl = round(sum(t.pnl_inr for t in b_trades), 2)
            b_avg_r = round(float(np.mean([t.r_multiple for t in b_trades])), 2)
            period_rows.append({
                "Period": p_key,
                "Trades": len(b_trades),
                "BUY": sum(1 for t in b_trades if t.direction == "BUY"),
                "SELL": sum(1 for t in b_trades if t.direction == "SELL"),
                "Win Rate %": round(b_wins / len(b_trades) * 100.0, 1),
                "Net P&L (₹)": b_pnl,
                "Avg R": b_avg_r,
            })

        # Per-stock leaderboard
        sym_buckets: dict[str, list[IntradayBacktestTrade]] = {}
        for t in ordered:
            sym_buckets.setdefault(t.symbol, []).append(t)

        lb_rows: list[dict[str, Any]] = []
        for sym, s_trades in sym_buckets.items():
            s_wins = [t.pnl_inr for t in s_trades if t.pnl_inr > 0]
            s_loss = [abs(t.pnl_inr) for t in s_trades if t.pnl_inr < 0]
            s_pf = round(sum(s_wins) / sum(s_loss), 2) if sum(s_loss) > 0 else (9.99 if sum(s_wins) > 0 else 0.0)
            lb_rows.append({
                "Symbol": sym,
                "Trades": len(s_trades),
                "Win Rate %": round(len(s_wins) / len(s_trades) * 100.0, 1),
                "Profit Factor": s_pf,
                "Net P&L (₹)": round(sum(t.pnl_inr for t in s_trades), 2),
                "Avg R": round(float(np.mean([t.r_multiple for t in s_trades])), 2),
            })
        lb_rows.sort(key=lambda r: r["Net P&L (₹)"], reverse=True)

        return IntradayBacktestSummary(
            year_label=year_label,
            data_resolution=data_resolution,
            orb_window=orb_window,
            universe_label=universe_label,
            stocks_tested=stocks_tested,
            total_trades=len(ordered),
            buy_trades=len(buy_list),
            sell_trades=len(sell_list),
            win_rate_pct=win_rate,
            buy_win_rate_pct=buy_wr,
            sell_win_rate_pct=sell_wr,
            profit_factor=pf,
            total_pnl_inr=total_pnl,
            avg_r_multiple=avg_r,
            max_drawdown_inr=round(max_dd, 2),
            equity_curve=eq_curve,
            period_breakdown=period_rows,
            stock_leaderboard=lb_rows,
            trades=list(reversed(ordered)),
        )

    @staticmethod
    def resample_ohlcv(df: pd.DataFrame, timeframe: str = "5m") -> pd.DataFrame:
        """Resample 5-minute OHLCV candles to 15m (or 60m) aligned to NSE 09:15 IST."""
        if df is None or df.empty or timeframe == "5m":
            return df

        ts_col = "timestamp" if "timestamp" in df.columns else ("date" if "date" in df.columns else None)
        if ts_col is None:
            return df

        rule_map = {"15m": "15min", "60m": "60min", "1h": "60min"}
        rule = rule_map.get(timeframe.lower())
        if not rule:
            return df

        work = df.copy()
        work[ts_col] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=[ts_col]).sort_values(ts_col)
        if work.empty:
            return df

        work["_date"] = work[ts_col].dt.date
        parts = []
        for _, grp in work.groupby("_date", sort=True):
            g = grp.set_index(ts_col)
            agg = (
                g[["open", "high", "low", "close", "volume"]]
                .resample(rule, origin="start")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["open", "high", "low", "close"])
                .reset_index()
                .rename(columns={ts_col: "timestamp"})
            )
            parts.append(agg)
        return pd.concat(parts, ignore_index=True) if parts else df

    @staticmethod
    def calculate_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
        """Compute RSI(14) on price series without lookahead."""
        if closes is None or closes.empty:
            return pd.Series(dtype=float)
        c = closes.astype(float)
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / max(1, period), adjust=False, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / max(1, period), adjust=False, min_periods=1).mean()
        rs = gain / loss.replace(0.0, 1e-6)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0).clip(0.0, 100.0)

    def evaluate_momentum_rules(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "5m",
        rsi_buy_threshold: float = 60.0,
        rsi_sell_threshold: float = 40.0,
        rvol_threshold: float = 1.5,
        stop_loss_pct: float = 0.75,
        morning_start: str = "09:15",
        morning_end: str = "10:00",
        swing_lookback: int = 8,
    ) -> dict[str, Any] | None:
        """
        Evaluate Intraday Momentum Trading rules on 5m or 15m NSE candles:
        1. Early morning strength (9:15 AM - 10:00 AM move % & gap vs prior close)
        2. Recent Swing High / Low breakout
        3. RSI(14) > 60 (bullish) or < 40 (bearish)
        4. Volume surge (> 1.5x 20-candle average) & volume exhaustion / slowdown exit check
        5. Strict 0.5%-1.0% Stop-Loss & 1:2 target
        """
        if df is None or df.empty:
            return None

        work = self.resample_ohlcv(df, timeframe=timeframe)
        today_df, prior_df = self._split_latest_session(work)
        if today_df.empty or len(today_df) < 3:
            return None

        # Seed RSI across prior + today so 09:30 candles have real 14-period RSI
        if prior_df is not None and not prior_df.empty:
            prior_tail = prior_df.tail(40)
            combined_closes = pd.concat([prior_tail["close"], today_df["close"]], ignore_index=True)
            full_rsi = self.calculate_rsi(combined_closes, period=14)
            rsi_today = full_rsi.iloc[len(prior_tail):].reset_index(drop=True)
            prior_close = float(prior_df["close"].iloc[-1])
        else:
            rsi_today = self.calculate_rsi(today_df["close"], period=14).reset_index(drop=True)
            prior_close = float(today_df["open"].iloc[0])

        last_bar = today_df.iloc[-1]
        ltp = round(float(last_bar["close"]), 2)
        rsi_val = round(float(rsi_today.iloc[-1]), 1)
        day_change_pct = round(((ltp - prior_close) / max(1e-6, prior_close)) * 100.0, 2)
        open_gap_pct = round(((float(today_df["open"].iloc[0]) - prior_close) / max(1e-6, prior_close)) * 100.0, 2)

        # Early morning move (09:15 - 10:00 IST)
        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        m_start_t = self._parse_hhmm(morning_start, 9, 15)
        m_end_t = self._parse_hhmm(morning_end, 10, 0)
        morning_move_pct = day_change_pct
        bar_time = "—"
        bar_date = ""
        ts_series = None

        if ts_col is not None:
            ts_series = pd.to_datetime(today_df[ts_col], errors="coerce")
            last_ts = ts_series.iloc[-1]
            if pd.notna(last_ts):
                bar_time = last_ts.strftime("%H:%M")
                bar_date = last_ts.strftime("%d %b %Y")
            t_vals = ts_series.dt.time
            m_mask = (t_vals >= m_start_t) & (t_vals < m_end_t)
            m_bars = today_df[m_mask.fillna(False)]
            if not m_bars.empty:
                m_open = float(m_bars["open"].iloc[0])
                m_close = float(m_bars["close"].iloc[-1])
                morning_move_pct = round(((m_close - m_open) / max(1e-6, m_open)) * 100.0, 2)

        # Recent swing high / low (excluding current candle)
        lb = max(3, min(swing_lookback, len(today_df) - 1))
        prev_slice = today_df.iloc[-(lb + 1):-1]
        recent_high = round(float(prev_slice["high"].max()), 2)
        recent_low = round(float(prev_slice["low"].min()), 2)

        # Rolling prev 20 non-zero volume average & latest ratio
        hist_parts: list[pd.Series] = []
        if prior_df is not None and not prior_df.empty and "volume" in prior_df.columns:
            hist_parts.append(prior_df["volume"].astype(float))
        if len(today_df) > 1:
            hist_parts.append(today_df["volume"].iloc[:-1].astype(float))

        if hist_parts:
            all_prev = pd.concat(hist_parts, ignore_index=True)
            nz = all_prev[all_prev > 0].tail(20)
            avg_vol_20 = float(nz.mean()) if not nz.empty else 1.0
        else:
            avg_vol_20 = 1.0

        curr_vol = float(last_bar["volume"])
        if curr_vol <= 0 and len(today_df) >= 2:
            nz_c = today_df["volume"][today_df["volume"] > 0]
            curr_vol = float(nz_c.iloc[-1]) if not nz_c.empty else 0.0
        vol_ratio_20 = round(curr_vol / max(1.0, avg_vol_20), 2)

        # Momentum slowdown / stall detection (volume drops < 0.75x 20-avg or small narrow stall bar after surge)
        bar_range = max(1e-6, float(last_bar["high"]) - float(last_bar["low"]))
        prev_bar_range = max(1e-6, float(today_df["high"].iloc[-2]) - float(today_df["low"].iloc[-2])) if len(today_df) >= 2 else bar_range
        is_slowing = bool(vol_ratio_20 < 0.75 or (vol_ratio_20 < 1.0 and bar_range < 0.6 * prev_bar_range))
        momentum_status = "⚠️ Slowing (Exit Cue)" if is_slowing else ("🔥 Riding Wave" if vol_ratio_20 >= rvol_threshold else "➡️ Steady")

        bull_break = ltp > recent_high and recent_high > 0
        bear_break = ltp < recent_low and recent_low > 0
        rsi_bull = rsi_val >= rsi_buy_threshold
        rsi_bear = rsi_val <= rsi_sell_threshold
        vol_ok = vol_ratio_20 >= rvol_threshold

        sl_pct = max(0.5, min(1.0, float(stop_loss_pct)))
        if bull_break and rsi_bull and vol_ok:
            signal_side = "BUY"
            entry = ltp
            stop = round(entry * (1.0 - sl_pct / 100.0), 2)
            risk_ps = max(0.5, entry - stop)
            target = round(entry + 2.0 * risk_ps, 2)
        elif bear_break and rsi_bear and vol_ok:
            signal_side = "SELL"
            entry = ltp
            stop = round(entry * (1.0 + sl_pct / 100.0), 2)
            risk_ps = max(0.5, stop - entry)
            target = round(entry - 2.0 * risk_ps, 2)
        else:
            is_bull = rsi_val >= 50.0 or morning_move_pct >= 0.0
            signal_side = "WATCH (LONG)" if is_bull else "WATCH (SHORT)"
            entry = round(max(recent_high, ltp) if is_bull else min(recent_low, ltp), 2)
            stop = round(entry * (1.0 - sl_pct / 100.0) if is_bull else entry * (1.0 + sl_pct / 100.0), 2)
            risk_ps = max(0.5, abs(entry - stop))
            target = round(entry + 2.0 * risk_ps if is_bull else entry - 2.0 * risk_ps, 2)

        # Signal trigger timestamp in current session
        signal_time = ""
        signal_bar_idx: int | None = None
        if signal_side in ("BUY", "SELL") and ts_series is not None:
            prior_nz_list = prior_df["volume"].astype(float)[prior_df["volume"].astype(float) > 0].tail(20).tolist() if (prior_df is not None and not prior_df.empty) else []
            rolling_nz = list(prior_nz_list)
            highs_l = today_df["high"].astype(float).tolist()
            lows_l = today_df["low"].astype(float).tolist()
            closes_l = today_df["close"].astype(float).tolist()
            vols_l = today_df["volume"].astype(float).tolist()
            rsi_l = rsi_today.astype(float).tolist()

            for idx_b in range(len(today_df)):
                v_b = vols_l[idx_b]
                if idx_b >= 3 and len(rolling_nz) > 0:
                    avg_20_b = sum(rolling_nz[-20:]) / len(rolling_nz[-20:])
                    v_eff = v_b if v_b > 0 else rolling_nz[-1]
                    if v_eff >= rvol_threshold * max(1.0, avg_20_b):
                        w_s = max(0, idx_b - lb)
                        rec_hi_b = max(highs_l[w_s:idx_b])
                        rec_lo_b = min(lows_l[w_s:idx_b])
                        matched = (
                            (signal_side == "BUY" and closes_l[idx_b] > rec_hi_b and rsi_l[idx_b] >= rsi_buy_threshold)
                            or (signal_side == "SELL" and closes_l[idx_b] < rec_lo_b and rsi_l[idx_b] <= rsi_sell_threshold)
                        )
                        if matched:
                            signal_bar_idx = idx_b
                            ts_b = ts_series.iloc[idx_b]
                            signal_time = ts_b.strftime("%H:%M") if pd.notna(ts_b) else bar_time
                            break
                if v_b > 0:
                    rolling_nz.append(v_b)
            if not signal_time:
                signal_bar_idx = len(today_df) - 1
                signal_time = bar_time

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "today_df": today_df,
            "rsi_series": rsi_today,
            "ltp": ltp,
            "rsi14": rsi_val,
            "day_change_pct": day_change_pct,
            "open_gap_pct": open_gap_pct,
            "morning_move_pct": morning_move_pct,
            "recent_high": recent_high,
            "recent_low": recent_low,
            "curr_vol": int(curr_vol),
            "avg_vol_20": round(avg_vol_20, 1),
            "vol_ratio_20": vol_ratio_20,
            "is_slowing": is_slowing,
            "momentum_status": momentum_status,
            "signal_side": signal_side,
            "bar_time": bar_time,
            "bar_date": bar_date,
            "signal_time": signal_time,
            "signal_bar_idx": signal_bar_idx,
            "stop_loss_pct": sl_pct,
            "checks": {
                "morning_mover": abs(morning_move_pct) >= 0.8 or abs(day_change_pct) >= 1.0,
                "recent_break": bull_break if signal_side != "SELL" and signal_side != "WATCH (SHORT)" else bear_break,
                "rsi_aligned": rsi_bull if signal_side != "SELL" and signal_side != "WATCH (SHORT)" else rsi_bear,
                "vol_surge": vol_ok,
            },
            "entry": entry,
            "stop": stop,
            "target": target,
            "rr_ratio": 2.0,
        }

    def backtest_symbol_momentum(
        self,
        symbol: str,
        df: pd.DataFrame,
        year: int | None = None,
        timeframe: str = "5m",
        rsi_buy_threshold: float = 60.0,
        rsi_sell_threshold: float = 40.0,
        rvol_threshold: float = 1.5,
        stop_loss_pct: float = 0.75,
        rr_ratio: float = 2.0,
        risk_per_trade: float = 2500.0,
        direction_filter: str = "BOTH",
        exit_on_volume_drop: bool = True,
    ) -> list[IntradayBacktestTrade]:
        """Simulate Momentum Trading rules (Recent High/Low + RSI > 60 + Vol Surge + 0.5-1% SL + Stall Exit)."""
        if df is None or df.empty:
            return []

        work = self.resample_ohlcv(df, timeframe=timeframe)
        ts_col = "timestamp" if "timestamp" in work.columns else ("date" if "date" in work.columns else None)
        if ts_col is None:
            return []

        work = work.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 10:
            return []

        work["_date"] = work["_ts"].dt.date
        work["_rsi"] = self.calculate_rsi(work["close"], period=14)
        median_bpd = float(work.groupby("_date").size().median())
        sl_frac = max(0.5, min(1.0, float(stop_loss_pct))) / 100.0
        trades: list[IntradayBacktestTrade] = []

        if median_bpd >= 2:
            rolling_nz: list[float] = []
            for trade_date, day_df in work.groupby("_date", sort=True):
                day_df = day_df.reset_index(drop=True)
                vols_arr = day_df["volume"].astype(float).tolist()
                if (year is not None and trade_date.year != year) or len(day_df) < 5:
                    for v_b in vols_arr:
                        if v_b > 0:
                            rolling_nz.append(v_b)
                    continue

                highs_arr = day_df["high"].astype(float).tolist()
                lows_arr = day_df["low"].astype(float).tolist()
                closes_arr = day_df["close"].astype(float).tolist()
                rsi_arr = day_df["_rsi"].astype(float).tolist()
                ts_list = day_df["_ts"].tolist()

                entered_today = False
                for idx_b in range(len(day_df)):
                    v_b = vols_arr[idx_b]
                    if (
                        not entered_today
                        and 3 <= idx_b < len(day_df) - 1
                        and (ts_list[idx_b].hour < 15 or (ts_list[idx_b].hour == 15 and ts_list[idx_b].minute < 15))
                        and len(rolling_nz) >= 5
                    ):
                        avg_20 = sum(rolling_nz[-20:]) / len(rolling_nz[-20:])
                        if v_b > 0 and v_b >= rvol_threshold * max(1.0, avg_20):
                            w_s = max(0, idx_b - 8)
                            rec_hi = max(highs_arr[w_s:idx_b])
                            rec_lo = min(lows_arr[w_s:idx_b])
                            c_b = closes_arr[idx_b]
                            r_b = rsi_arr[idx_b]

                            can_buy = direction_filter in ("BOTH", "BUY") and c_b > rec_hi and r_b >= rsi_buy_threshold
                            can_sell = direction_filter in ("BOTH", "SELL") and c_b < rec_lo and r_b <= rsi_sell_threshold

                            if can_buy or can_sell:
                                is_buy = can_buy
                                entry_p = round(c_b, 2)
                                stop_p = round(entry_p * (1.0 - sl_frac) if is_buy else entry_p * (1.0 + sl_frac), 2)
                                risk_ps = max(0.5, abs(entry_p - stop_p))
                                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                                qty = max(1, math.floor(risk_per_trade / risk_ps))

                                exit_p = closes_arr[-1]
                                exit_t = ts_list[-1].strftime("%H:%M")
                                reason = "EOD Square-Off"
                                for j in range(idx_b + 1, len(day_df)):
                                    t_j = ts_list[j]
                                    if is_buy:
                                        if lows_arr[j] <= stop_p:
                                            exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Stop Loss"
                                            break
                                        if highs_arr[j] >= target_p:
                                            exit_p, exit_t, reason = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g})"
                                            break
                                        if exit_on_volume_drop and j >= idx_b + 2 and vols_arr[j] > 0 and vols_arr[j] < 0.65 * avg_20 and closes_arr[j] < closes_arr[j - 1]:
                                            exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "Momentum Slowdown"
                                            break
                                    else:
                                        if highs_arr[j] >= stop_p:
                                            exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Stop Loss"
                                            break
                                        if lows_arr[j] <= target_p:
                                            exit_p, exit_t, reason = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g})"
                                            break
                                        if exit_on_volume_drop and j >= idx_b + 2 and vols_arr[j] > 0 and vols_arr[j] < 0.65 * avg_20 and closes_arr[j] > closes_arr[j - 1]:
                                            exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "Momentum Slowdown"
                                            break
                                    if t_j.hour == 15 and t_j.minute >= 15:
                                        exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "15:15 Square-Off"
                                        break

                                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                                trades.append(
                                    IntradayBacktestTrade(
                                        symbol=symbol,
                                        trade_date=trade_date.strftime("%Y-%m-%d"),
                                        direction="BUY" if is_buy else "SELL",
                                        signal_time=ts_list[idx_b].strftime("%H:%M"),
                                        exit_time=exit_t,
                                        entry_price=entry_p,
                                        stop_loss=stop_p,
                                        target_price=target_p,
                                        exit_price=round(exit_p, 2),
                                        qty=qty,
                                        pnl_inr=pnl_inr,
                                        r_multiple=r_mult,
                                        exit_reason=reason,
                                    )
                                )
                                entered_today = True
                    if v_b > 0:
                        rolling_nz.append(v_b)
        else:
            highs_arr = work["high"].astype(float).tolist()
            lows_arr = work["low"].astype(float).tolist()
            closes_arr = work["close"].astype(float).tolist()
            vols_arr = work["volume"].astype(float).tolist()
            rsi_arr = work["_rsi"].astype(float).tolist()
            dates_list = work["_date"].tolist()

            for i in range(21, len(work)):
                d_i = dates_list[i]
                if year is not None and d_i.year != year:
                    continue
                prev_vols = [v for v in vols_arr[max(0, i - 20):i] if v > 0]
                if not prev_vols:
                    continue
                avg_20 = sum(prev_vols) / len(prev_vols)
                if vols_arr[i] < rvol_threshold * max(1.0, avg_20):
                    continue
                rec_hi = max(highs_arr[max(0, i - 5):i])
                rec_lo = min(lows_arr[max(0, i - 5):i])
                c_i = closes_arr[i]
                r_i = rsi_arr[i]

                can_buy = direction_filter in ("BOTH", "BUY") and c_i > rec_hi and r_i >= rsi_buy_threshold
                can_sell = direction_filter in ("BOTH", "SELL") and c_i < rec_lo and r_i <= rsi_sell_threshold
                if not (can_buy or can_sell):
                    continue

                is_buy = can_buy
                entry_p = round(c_i, 2)
                stop_p = round(entry_p * (1.0 - sl_frac) if is_buy else entry_p * (1.0 + sl_frac), 2)
                risk_ps = max(0.5, abs(entry_p - stop_p))
                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                qty = max(1, math.floor(risk_per_trade / risk_ps))

                if i + 1 < len(work):
                    nh, nl, nc = highs_arr[i + 1], lows_arr[i + 1], closes_arr[i + 1]
                    if is_buy:
                        exit_p, reason = (stop_p, "Stop Loss") if nl <= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if nh >= target_p else (nc, "Next Close Exit"))
                    else:
                        exit_p, reason = (stop_p, "Stop Loss") if nh >= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if nl <= target_p else (nc, "Next Close Exit"))
                else:
                    exit_p, reason = c_i, "End of Sample"

                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                trades.append(
                    IntradayBacktestTrade(
                        symbol=symbol,
                        trade_date=d_i.strftime("%Y-%m-%d"),
                        direction="BUY" if is_buy else "SELL",
                        signal_time="Daily Close",
                        exit_time="Next Session",
                        entry_price=entry_p,
                        stop_loss=stop_p,
                        target_price=target_p,
                        exit_price=round(exit_p, 2),
                        qty=qty,
                        pnl_inr=pnl_inr,
                        r_multiple=r_mult,
                        exit_reason=reason,
                    )
                )

        return trades

    @staticmethod
    def detect_candlestick_reversal(day_df: pd.DataFrame, idx: int = -1) -> tuple[str, bool, bool]:
        """
        Detect classic exhaustion / reversal candlestick patterns at bar `idx`.
        Returns (pattern_label, is_bearish_reversal_candle, is_bullish_reversal_candle).
        """
        if day_df is None or day_df.empty:
            return "None", False, False
        pos = idx if idx >= 0 else len(day_df) + idx
        if pos < 0 or pos >= len(day_df):
            return "None", False, False

        row = day_df.iloc[pos]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        rng = max(1e-6, h - l)
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        is_bearish = False
        is_bullish = False
        labels: list[str] = []

        # Bearish / Bullish Engulfing
        if pos >= 1:
            prev = day_df.iloc[pos - 1]
            po, pc = float(prev["open"]), float(prev["close"])
            if pc > po and c < o and o >= pc and c <= po:
                labels.append("Bearish Engulfing")
                is_bearish = True
            elif pc < po and c > o and o <= pc and c >= po:
                labels.append("Bullish Engulfing")
                is_bullish = True

        # Shooting Star / Long Upper Wick exhaustion
        if upper_wick >= max(2.0 * max(1e-6, body), 0.45 * rng):
            labels.append("Shooting Star / Upper Wick")
            is_bearish = True

        # Hammer / Long Lower Wick exhaustion
        if lower_wick >= max(2.0 * max(1e-6, body), 0.45 * rng):
            labels.append("Hammer / Lower Wick")
            is_bullish = True

        # Doji exhaustion
        if body <= 0.15 * rng and rng > 0:
            labels.append("Doji")
            is_bearish = True
            is_bullish = True

        return (", ".join(dict.fromkeys(labels)) if labels else "None"), is_bearish, is_bullish

    def evaluate_reversal_rules(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "5m",
        rsi_overbought: float = 80.0,
        rsi_oversold: float = 20.0,
        max_sl_pct: float = 0.60,
        sharp_move_pct: float = 1.5,
    ) -> dict[str, Any] | None:
        """
        Evaluate Intraday Reversal Trading (Mean Reversion) rules:
        - Very sharp move + exhaustion (RSI >= 75-80 overbought / <= 20-25 oversold)
        - Candlestick reversal clues (Shooting Star, Hammer, Doji, Engulfing, long wick)
        - Falling volume after big move
        - Counter-trend entry with tight Stop-Loss targeting VWAP / Opening Price
        """
        if df is None or df.empty:
            return None

        work = self.resample_ohlcv(df, timeframe=timeframe)
        today_df, prior_df = self._split_latest_session(work)
        if today_df.empty or len(today_df) < 3:
            return None

        if prior_df is not None and not prior_df.empty:
            prior_tail = prior_df.tail(40)
            combined = pd.concat([prior_tail["close"], today_df["close"]], ignore_index=True)
            rsi_today = self.calculate_rsi(combined, period=14).iloc[len(prior_tail):].reset_index(drop=True)
            prior_close = float(prior_df["close"].iloc[-1])
        else:
            rsi_today = self.calculate_rsi(today_df["close"], period=14).reset_index(drop=True)
            prior_close = float(today_df["open"].iloc[0])

        vwap_s = self.calculate_vwap(today_df)
        last_bar = today_df.iloc[-1]
        ltp = round(float(last_bar["close"]), 2)
        bar_high = round(float(last_bar["high"]), 2)
        bar_low = round(float(last_bar["low"]), 2)
        open_price = round(float(today_df["open"].iloc[0]), 2)
        vwap = round(float(vwap_s.iloc[-1]), 2)
        rsi_val = round(float(rsi_today.iloc[-1]), 1)

        day_change_pct = round(((ltp - prior_close) / max(1e-6, prior_close)) * 100.0, 2)
        dist_vwap_pct = round(((ltp - vwap) / max(1e-6, vwap)) * 100.0, 2)

        # Falling volume check after sharp move
        nz_vols = today_df["volume"].astype(float)
        prior_nz = nz_vols.iloc[:-1][nz_vols.iloc[:-1] > 0]
        curr_vol = float(last_bar["volume"])
        if curr_vol <= 0 and not nz_vols[nz_vols > 0].empty:
            curr_vol = float(nz_vols[nz_vols > 0].iloc[-1])
        recent_peak_vol = float(prior_nz.tail(6).max()) if not prior_nz.empty else max(1.0, curr_vol)
        vol_fade_ratio = round(curr_vol / max(1.0, recent_peak_vol), 2)
        vol_falling = bool(vol_fade_ratio < 0.78)

        pattern_lbl, bear_candle, bull_candle = self.detect_candlestick_reversal(today_df, idx=-1)

        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        bar_time, bar_date, ts_series = "—", "", None
        if ts_col is not None:
            ts_series = pd.to_datetime(today_df[ts_col], errors="coerce")
            last_ts = ts_series.iloc[-1]
            if pd.notna(last_ts):
                bar_time = last_ts.strftime("%H:%M")
                bar_date = last_ts.strftime("%d %b %Y")

        sharp_up = day_change_pct >= sharp_move_pct or dist_vwap_pct >= 0.9
        sharp_down = day_change_pct <= -sharp_move_pct or dist_vwap_pct <= -0.9
        overbought = rsi_val >= rsi_overbought
        oversold = rsi_val <= rsi_oversold

        sl_cap_frac = max(0.25, min(1.5, float(max_sl_pct))) / 100.0

        # Counter-trend signal: SELL on Overbought Exhaustion, BUY on Oversold Exhaustion
        sell_confirm = overbought and (bear_candle or vol_falling or sharp_up)
        buy_confirm = oversold and (bull_candle or vol_falling or sharp_down)

        if sell_confirm and ltp >= vwap:
            signal_side = "SELL"
            entry = ltp
            raw_stop = max(bar_high, entry * 1.002)
            stop = round(min(raw_stop, entry * (1.0 + sl_cap_frac)), 2)
            risk_ps = max(0.5, stop - entry)
            # VWAP or Open mean-reversion target if reasonable, else 1:2 minimum
            mean_tgt = round(min(vwap, (entry + open_price) / 2.0) if open_price < entry else vwap, 2)
            target = round(min(mean_tgt, entry - 1.5 * risk_ps) if mean_tgt < entry - risk_ps else entry - 2.0 * risk_ps, 2)
        elif buy_confirm and ltp <= vwap:
            signal_side = "BUY"
            entry = ltp
            raw_stop = min(bar_low, entry * 0.998)
            stop = round(max(raw_stop, entry * (1.0 - sl_cap_frac)), 2)
            risk_ps = max(0.5, entry - stop)
            mean_tgt = round(max(vwap, (entry + open_price) / 2.0) if open_price > entry else vwap, 2)
            target = round(max(mean_tgt, entry + 1.5 * risk_ps) if mean_tgt > entry + risk_ps else entry + 2.0 * risk_ps, 2)
        else:
            # Watchlist: bias opposite to current stretch
            is_stretched_up = dist_vwap_pct >= 0.0
            signal_side = "WATCH (SHORT)" if is_stretched_up else "WATCH (LONG)"
            entry = ltp
            if is_stretched_up:
                stop = round(min(max(bar_high, entry * 1.002), entry * (1.0 + sl_cap_frac)), 2)
                risk_ps = max(0.5, stop - entry)
                target = round(min(vwap, entry - 1.5 * risk_ps) if vwap < entry - 0.5 * risk_ps else entry - 2.0 * risk_ps, 2)
            else:
                stop = round(max(min(bar_low, entry * 0.998), entry * (1.0 - sl_cap_frac)), 2)
                risk_ps = max(0.5, entry - stop)
                target = round(max(vwap, entry + 1.5 * risk_ps) if vwap > entry + 0.5 * risk_ps else entry + 2.0 * risk_ps, 2)

        signal_time = bar_time if signal_side in ("BUY", "SELL") else ""
        signal_bar_idx = (len(today_df) - 1) if signal_side in ("BUY", "SELL") else None
        if signal_side in ("BUY", "SELL") and ts_series is not None:
            rsi_list = rsi_today.astype(float).tolist()
            closes_l = today_df["close"].astype(float).tolist()
            vw_l = vwap_s.astype(float).tolist()
            for idx_b in range(3, len(today_df)):
                _, bc_b, lc_b = self.detect_candlestick_reversal(today_df, idx=idx_b)
                matched = (
                    (signal_side == "SELL" and rsi_list[idx_b] >= rsi_overbought and closes_l[idx_b] >= vw_l[idx_b] and (bc_b or idx_b == len(today_df) - 1))
                    or (signal_side == "BUY" and rsi_list[idx_b] <= rsi_oversold and closes_l[idx_b] <= vw_l[idx_b] and (lc_b or idx_b == len(today_df) - 1))
                )
                if matched:
                    signal_bar_idx = idx_b
                    ts_b = ts_series.iloc[idx_b]
                    signal_time = ts_b.strftime("%H:%M") if pd.notna(ts_b) else bar_time
                    break

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "today_df": today_df,
            "vwap_series": vwap_s,
            "rsi_series": rsi_today,
            "ltp": ltp,
            "vwap": vwap,
            "open_price": open_price,
            "rsi14": rsi_val,
            "day_change_pct": day_change_pct,
            "dist_vwap_pct": dist_vwap_pct,
            "vol_fade_ratio": vol_fade_ratio,
            "vol_falling": vol_falling,
            "candle_pattern": pattern_lbl,
            "signal_side": signal_side,
            "bar_time": bar_time,
            "bar_date": bar_date,
            "signal_time": signal_time,
            "signal_bar_idx": signal_bar_idx,
            "max_sl_pct": float(max_sl_pct),
            "checks": {
                "sharp_move": sharp_up if signal_side in ("SELL", "WATCH (SHORT)") else sharp_down,
                "extreme_rsi": overbought if signal_side in ("SELL", "WATCH (SHORT)") else oversold,
                "exhaustion_candle": bear_candle if signal_side in ("SELL", "WATCH (SHORT)") else bull_candle,
                "vol_falling": vol_falling,
            },
            "entry": entry,
            "stop": stop,
            "target": target,
            "rr_ratio": round(abs(target - entry) / max(0.5, abs(entry - stop)), 2),
        }

    def backtest_symbol_reversal(
        self,
        symbol: str,
        df: pd.DataFrame,
        year: int | None = None,
        timeframe: str = "5m",
        rsi_overbought: float = 80.0,
        rsi_oversold: float = 20.0,
        max_sl_pct: float = 0.60,
        target_mode: str = "VWAP Mean Target",
        risk_per_trade: float = 2500.0,
        direction_filter: str = "BOTH",
    ) -> list[IntradayBacktestTrade]:
        """Simulate Mean-Reversion Reversal trades (RSI >80/<20 + exhaustion + tight SL -> VWAP/Open target)."""
        if df is None or df.empty:
            return []

        work = self.resample_ohlcv(df, timeframe=timeframe)
        ts_col = "timestamp" if "timestamp" in work.columns else ("date" if "date" in work.columns else None)
        if ts_col is None:
            return []

        work = work.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 10:
            return []

        work["_date"] = work["_ts"].dt.date
        work["_rsi"] = self.calculate_rsi(work["close"], period=14)
        median_bpd = float(work.groupby("_date").size().median())
        sl_frac = max(0.25, min(1.5, float(max_sl_pct))) / 100.0
        trades: list[IntradayBacktestTrade] = []

        if median_bpd >= 2:
            for trade_date, day_df in work.groupby("_date", sort=True):
                if (year is not None and trade_date.year != year) or len(day_df) < 5:
                    continue
                day_df = day_df.reset_index(drop=True)
                vwap_s = self.calculate_vwap(day_df)
                highs_arr = day_df["high"].astype(float).tolist()
                lows_arr = day_df["low"].astype(float).tolist()
                closes_arr = day_df["close"].astype(float).tolist()
                vols_arr = day_df["volume"].astype(float).tolist()
                rsi_arr = day_df["_rsi"].astype(float).tolist()
                vw_arr = vwap_s.astype(float).tolist()
                ts_list = day_df["_ts"].tolist()

                entered_today = False
                for idx_b in range(3, len(day_df) - 1):
                    if entered_today:
                        break
                    t_cur = ts_list[idx_b]
                    if t_cur.hour > 15 or (t_cur.hour == 15 and t_cur.minute >= 10):
                        break

                    c_b = closes_arr[idx_b]
                    r_b = rsi_arr[idx_b]
                    vw_b = vw_arr[idx_b]
                    prev_max_vol = max([v for v in vols_arr[max(0, idx_b - 5):idx_b] if v > 0], default=1.0)
                    vol_fading = vols_arr[idx_b] > 0 and vols_arr[idx_b] < 0.85 * prev_max_vol
                    _, bear_c, bull_c = self.detect_candlestick_reversal(day_df, idx=idx_b)

                    can_sell = (
                        direction_filter in ("BOTH", "SELL")
                        and r_b >= rsi_overbought
                        and c_b > vw_b
                        and (bear_c or vol_fading)
                    )
                    can_buy = (
                        direction_filter in ("BOTH", "BUY")
                        and r_b <= rsi_oversold
                        and c_b < vw_b
                        and (bull_c or vol_fading)
                    )
                    if not (can_sell or can_buy):
                        continue

                    is_buy = can_buy
                    entry_p = round(c_b, 2)
                    if is_buy:
                        stop_p = round(max(min(lows_arr[idx_b], entry_p * 0.998), entry_p * (1.0 - sl_frac)), 2)
                        risk_ps = max(0.5, entry_p - stop_p)
                        target_p = round(max(vw_b, entry_p + 1.5 * risk_ps) if target_mode == "VWAP Mean Target" else entry_p + 2.0 * risk_ps, 2)
                    else:
                        stop_p = round(min(max(highs_arr[idx_b], entry_p * 1.002), entry_p * (1.0 + sl_frac)), 2)
                        risk_ps = max(0.5, stop_p - entry_p)
                        target_p = round(min(vw_b, entry_p - 1.5 * risk_ps) if target_mode == "VWAP Mean Target" else entry_p - 2.0 * risk_ps, 2)

                    qty = max(1, math.floor(risk_per_trade / risk_ps))
                    exit_p, exit_t, reason = closes_arr[-1], ts_list[-1].strftime("%H:%M"), "EOD Square-Off"
                    for j in range(idx_b + 1, len(day_df)):
                        t_j = ts_list[j]
                        if is_buy:
                            if lows_arr[j] <= stop_p:
                                exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Stop Loss"
                                break
                            if highs_arr[j] >= target_p or (target_mode == "VWAP Mean Target" and highs_arr[j] >= vw_arr[j] and j >= idx_b + 1 and vw_arr[j] > entry_p):
                                hit_p = max(target_p, vw_arr[j]) if highs_arr[j] >= vw_arr[j] else target_p
                                exit_p, exit_t, reason = min(highs_arr[j], hit_p), t_j.strftime("%H:%M"), "VWAP Mean Target"
                                break
                        else:
                            if highs_arr[j] >= stop_p:
                                exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Stop Loss"
                                break
                            if lows_arr[j] <= target_p or (target_mode == "VWAP Mean Target" and lows_arr[j] <= vw_arr[j] and j >= idx_b + 1 and vw_arr[j] < entry_p):
                                hit_p = min(target_p, vw_arr[j]) if lows_arr[j] <= vw_arr[j] else target_p
                                exit_p, exit_t, reason = max(lows_arr[j], hit_p), t_j.strftime("%H:%M"), "VWAP Mean Target"
                                break
                        if t_j.hour == 15 and t_j.minute >= 15:
                            exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "15:15 Square-Off"
                            break

                    pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                    r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                    trades.append(
                        IntradayBacktestTrade(
                            symbol=symbol,
                            trade_date=trade_date.strftime("%Y-%m-%d"),
                            direction="BUY" if is_buy else "SELL",
                            signal_time=t_cur.strftime("%H:%M"),
                            exit_time=exit_t,
                            entry_price=entry_p,
                            stop_loss=stop_p,
                            target_price=target_p,
                            exit_price=round(exit_p, 2),
                            qty=qty,
                            pnl_inr=pnl_inr,
                            r_multiple=r_mult,
                            exit_reason=reason,
                        )
                    )
                    entered_today = True
        else:
            highs_arr = work["high"].astype(float).tolist()
            lows_arr = work["low"].astype(float).tolist()
            closes_arr = work["close"].astype(float).tolist()
            rsi_arr = work["_rsi"].astype(float).tolist()
            dates_list = work["_date"].tolist()
            sma10 = pd.Series(closes_arr).rolling(10, min_periods=1).mean().tolist()

            for i in range(15, len(work)):
                d_i = dates_list[i]
                if year is not None and d_i.year != year:
                    continue
                c_i, r_i, mean_i = closes_arr[i], rsi_arr[i], sma10[i]
                _, bear_c, bull_c = self.detect_candlestick_reversal(work, idx=i)
                can_sell = direction_filter in ("BOTH", "SELL") and r_i >= rsi_overbought and c_i > mean_i and bear_c
                can_buy = direction_filter in ("BOTH", "BUY") and r_i <= rsi_oversold and c_i < mean_i and bull_c
                if not (can_sell or can_buy):
                    continue

                is_buy = can_buy
                entry_p = round(c_i, 2)
                stop_p = round(entry_p * (1.0 - sl_frac) if is_buy else entry_p * (1.0 + sl_frac), 2)
                risk_ps = max(0.5, abs(entry_p - stop_p))
                target_p = round(max(mean_i, entry_p + 1.5 * risk_ps) if is_buy else min(mean_i, entry_p - 1.5 * risk_ps), 2)
                qty = max(1, math.floor(risk_per_trade / risk_ps))

                if i + 1 < len(work):
                    nh, nl, nc = highs_arr[i + 1], lows_arr[i + 1], closes_arr[i + 1]
                    if is_buy:
                        exit_p, reason = (stop_p, "Stop Loss") if nl <= stop_p else ((target_p, "Mean Target") if nh >= target_p else (nc, "Next Close Exit"))
                    else:
                        exit_p, reason = (stop_p, "Stop Loss") if nh >= stop_p else ((target_p, "Mean Target") if nl <= target_p else (nc, "Next Close Exit"))
                else:
                    exit_p, reason = c_i, "End of Sample"

                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                trades.append(
                    IntradayBacktestTrade(
                        symbol=symbol,
                        trade_date=d_i.strftime("%Y-%m-%d"),
                        direction="BUY" if is_buy else "SELL",
                        signal_time="Daily Close",
                        exit_time="Next Session",
                        entry_price=entry_p,
                        stop_loss=stop_p,
                        target_price=target_p,
                        exit_price=round(exit_p, 2),
                        qty=qty,
                        pnl_inr=pnl_inr,
                        r_multiple=r_mult,
                        exit_reason=reason,
                    )
                )

        return trades

    # ------------------------------------------------------------------
    # Strategy 4: Gap and Go (Pre-Market Gap Hold + 5m/15m Continuation)
    # ------------------------------------------------------------------

    def evaluate_gap_and_go_rules(
        self,
        symbol: str,
        df: pd.DataFrame,
        wait_minutes: int = 15,
        min_gap_pct: float = 1.5,
        rvol_threshold: float = 1.5,
        max_sl_pct: float = 1.0,
    ) -> dict[str, Any] | None:
        """
        Evaluate Gap and Go Strategy rules on 5m NSE bars:
        - Significant gap up/down vs prior day's closing price (>= min_gap_pct)
        - Wait first 5-15 minutes (09:15 to wait_end) to confirm the gap holds without filling
        - Strong volume participation (>= rvol_threshold vs 20-bar average)
        - Buy on continuation above opening wait high (Gap Up), Short Sell below wait low (Gap Down)
        - Track gap-fill warning if price reverses back toward previous day close
        """
        if df is None or df.empty:
            return None

        work = self.resample_ohlcv(df, timeframe="5m")
        today_df, prior_df = self._split_latest_session(work)
        if today_df.empty or len(today_df) < 2:
            return None

        prev_close = round(float(prior_df["close"].iloc[-1]), 2) if (prior_df is not None and not prior_df.empty) else round(float(today_df["open"].iloc[0]), 2)
        open_price = round(float(today_df["open"].iloc[0]), 2)
        gap_inr = round(open_price - prev_close, 2)
        gap_pct = round(((open_price - prev_close) / max(1e-6, prev_close)) * 100.0, 2)

        wait_m = max(5, min(15, int(wait_minutes)))
        wait_end = f"09:{15 + wait_m:02d}"
        wait_high, wait_low, wait_start_idx, wait_end_idx, _ = self.calculate_orb_window(
            today_df, orb_start="09:15", orb_end=wait_end
        )

        vwap_s = self.calculate_vwap(today_df)
        last_bar = today_df.iloc[-1]
        ltp = round(float(last_bar["close"]), 2)
        bar_high = round(float(last_bar["high"]), 2)
        bar_low = round(float(last_bar["low"]), 2)
        vwap = round(float(vwap_s.iloc[-1]), 2)

        # Volume relative to 20-bar non-zero average
        prior_nz = prior_df["volume"].astype(float) if (prior_df is not None and not prior_df.empty and "volume" in prior_df.columns) else pd.Series(dtype=float)
        prior_nz = prior_nz[prior_nz > 0]
        today_vols = today_df["volume"].astype(float)
        today_nz = today_vols.iloc[:-1][today_vols.iloc[:-1] > 0]
        hist_nz = pd.concat([prior_nz.tail(20), today_nz], ignore_index=True)

        curr_vol = float(last_bar["volume"])
        if curr_vol <= 0 and not today_vols[today_vols > 0].empty:
            curr_vol = float(today_vols[today_vols > 0].iloc[-1])
        avg_vol_20 = float(hist_nz.tail(20).mean()) if not hist_nz.empty else max(1.0, curr_vol)
        vol_ratio_20 = round(curr_vol / max(1.0, avg_vol_20), 2)

        # Opening wait candle volume
        wait_vols = today_vols.iloc[: max(1, wait_end_idx + 1)]
        open_vol_ratio = round(float(wait_vols.max()) / max(1.0, float(prior_nz.tail(20).mean()) if not prior_nz.empty else avg_vol_20), 2)
        eff_vol_ratio = max(vol_ratio_20, open_vol_ratio if ltp != open_price else vol_ratio_20)

        # Gap direction & hold checks
        is_gap_up = gap_pct >= min_gap_pct
        is_gap_down = gap_pct <= -min_gap_pct
        wait_held_up = wait_low > prev_close * 0.999 if prev_close > 0 else True
        wait_held_down = wait_high < prev_close * 1.001 if prev_close > 0 else True

        gap_filled = (gap_pct > 0.3 and ltp <= prev_close) or (gap_pct < -0.3 and ltp >= prev_close)
        gap_reversing = (gap_pct > 0.3 and ltp < open_price and ltp < vwap) or (gap_pct < -0.3 and ltp > open_price and ltp > vwap)

        after_wait = (len(today_df) - 1) > wait_end_idx
        vol_ok = vol_ratio_20 >= rvol_threshold or open_vol_ratio >= rvol_threshold
        go_buy = is_gap_up and wait_held_up and after_wait and ltp > wait_high and ltp >= vwap and vol_ok and not gap_filled
        go_sell = is_gap_down and wait_held_down and after_wait and ltp < wait_low and ltp <= vwap and vol_ok and not gap_filled

        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        bar_time, bar_date, ts_series = "—", "", None
        if ts_col is not None:
            ts_series = pd.to_datetime(today_df[ts_col], errors="coerce")
            last_ts = ts_series.iloc[-1]
            if pd.notna(last_ts):
                bar_time = last_ts.strftime("%H:%M")
                bar_date = last_ts.strftime("%d %b %Y")

        sl_frac = max(0.3, min(2.5, float(max_sl_pct))) / 100.0
        if go_buy:
            signal_side = "BUY"
            entry = ltp
            raw_sl = min(wait_low, bar_low)
            stop = round(max(raw_sl, entry * (1.0 - sl_frac)), 2)
            risk_ps = max(0.5, entry - stop)
            target = round(entry + 2.0 * risk_ps, 2)
        elif go_sell:
            signal_side = "SELL"
            entry = ltp
            raw_sl = max(wait_high, bar_high)
            stop = round(min(raw_sl, entry * (1.0 + sl_frac)), 2)
            risk_ps = max(0.5, stop - entry)
            target = round(entry - 2.0 * risk_ps, 2)
        elif is_gap_down or gap_pct < 0:
            signal_side = "WATCH (SHORT)"
            entry = ltp
            stop = round(min(max(wait_high, entry * 1.005), entry * (1.0 + sl_frac)), 2)
            risk_ps = max(0.5, stop - entry)
            target = round(entry - 2.0 * risk_ps, 2)
        else:
            signal_side = "WATCH (LONG)"
            entry = ltp
            stop = round(max(min(wait_low, entry * 0.995), entry * (1.0 - sl_frac)), 2)
            risk_ps = max(0.5, entry - stop)
            target = round(entry + 2.0 * risk_ps, 2)

        signal_time = bar_time if signal_side in ("BUY", "SELL") else ""
        signal_bar_idx = (len(today_df) - 1) if signal_side in ("BUY", "SELL") else None
        if signal_side in ("BUY", "SELL") and ts_series is not None:
            closes_l = today_df["close"].astype(float).tolist()
            vw_l = vwap_s.astype(float).tolist()
            vols_l = today_vols.tolist()
            rolling_nz = prior_nz.tail(20).tolist()
            for idx_b in range(len(today_df)):
                v_b = vols_l[idx_b]
                if idx_b > wait_end_idx and len(rolling_nz) > 0:
                    avg_b = sum(rolling_nz[-20:]) / len(rolling_nz[-20:])
                    v_eff = v_b if v_b > 0 else rolling_nz[-1]
                    if (v_eff >= rvol_threshold * max(1.0, avg_b)) or (open_vol_ratio >= rvol_threshold):
                        matched = (
                            (signal_side == "BUY" and closes_l[idx_b] > wait_high and closes_l[idx_b] >= vw_l[idx_b])
                            or (signal_side == "SELL" and closes_l[idx_b] < wait_low and closes_l[idx_b] <= vw_l[idx_b])
                        )
                        if matched:
                            signal_bar_idx = idx_b
                            ts_b = ts_series.iloc[idx_b]
                            signal_time = ts_b.strftime("%H:%M") if pd.notna(ts_b) else bar_time
                            break
                if v_b > 0:
                    rolling_nz.append(v_b)

        return {
            "symbol": symbol,
            "today_df": today_df,
            "vwap_series": vwap_s,
            "prev_close": prev_close,
            "open_price": open_price,
            "ltp": ltp,
            "vwap": vwap,
            "gap_inr": gap_inr,
            "gap_pct": gap_pct,
            "wait_minutes": wait_m,
            "wait_end": wait_end,
            "wait_high": round(wait_high, 2),
            "wait_low": round(wait_low, 2),
            "wait_start_idx": wait_start_idx,
            "wait_end_idx": wait_end_idx,
            "vol_ratio_20": eff_vol_ratio,
            "open_vol_ratio": open_vol_ratio,
            "gap_held": wait_held_up if gap_pct >= 0 else wait_held_down,
            "gap_filled": gap_filled,
            "gap_reversing": gap_reversing,
            "signal_side": signal_side,
            "bar_time": bar_time,
            "bar_date": bar_date,
            "signal_time": signal_time,
            "signal_bar_idx": signal_bar_idx,
            "checks": {
                "significant_gap": is_gap_up if signal_side in ("BUY", "WATCH (LONG)") else is_gap_down,
                "gap_held": (wait_held_up if signal_side in ("BUY", "WATCH (LONG)") else wait_held_down) and not gap_filled,
                "wait_breakout": (ltp > wait_high) if signal_side in ("BUY", "WATCH (LONG)") else (ltp < wait_low),
                "volume_strong": vol_ok,
            },
            "entry": entry,
            "stop": stop,
            "target": target,
            "rr_ratio": round(abs(target - entry) / max(0.5, abs(entry - stop)), 2),
        }

    def backtest_symbol_gap_and_go(
        self,
        symbol: str,
        df: pd.DataFrame,
        year: int | None = None,
        wait_minutes: int = 15,
        min_gap_pct: float = 1.5,
        rvol_threshold: float = 1.5,
        max_sl_pct: float = 1.0,
        rr_ratio: float = 2.0,
        exit_on_gap_fail: bool = True,
        risk_per_trade: float = 2500.0,
        direction_filter: str = "BOTH",
    ) -> list[IntradayBacktestTrade]:
        """Simulate Gap and Go continuation trades across 5m/60m intraday or multi-year daily history."""
        if df is None or df.empty:
            return []

        work = self.resample_ohlcv(df, timeframe="5m") if len(df) > 40 else df.copy()
        ts_col = "timestamp" if "timestamp" in work.columns else ("date" if "date" in work.columns else None)
        if ts_col is None:
            return []

        work = work.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 5:
            return []

        work["_date"] = work["_ts"].dt.date
        median_bpd = float(work.groupby("_date").size().median())
        sl_frac = max(0.3, min(2.5, float(max_sl_pct))) / 100.0
        wait_m = max(5, min(15, int(wait_minutes)))
        wait_end = f"09:{15 + wait_m:02d}"
        trades: list[IntradayBacktestTrade] = []

        if median_bpd >= 2:
            rolling_nz: list[float] = []
            prev_day_close: float | None = None

            for trade_date, day_df in work.groupby("_date", sort=True):
                day_df = day_df.reset_index(drop=True)
                vols_arr = day_df["volume"].astype(float).tolist()
                closes_arr = day_df["close"].astype(float).tolist()

                if prev_day_close is None or (year is not None and trade_date.year != year) or len(day_df) < 4:
                    prev_day_close = float(closes_arr[-1])
                    for v_b in vols_arr:
                        if v_b > 0:
                            rolling_nz.append(v_b)
                    continue

                open_p = float(day_df["open"].iloc[0])
                gap_pct = ((open_p - prev_day_close) / max(1e-6, prev_day_close)) * 100.0
                wait_hi, wait_lo, _, wait_end_idx, _ = self.calculate_orb_window(day_df, orb_start="09:15", orb_end=wait_end)
                vwap_s = self.calculate_vwap(day_df)
                highs_arr = day_df["high"].astype(float).tolist()
                lows_arr = day_df["low"].astype(float).tolist()
                vw_arr = vwap_s.astype(float).tolist()
                ts_list = day_df["_ts"].tolist()

                entered_today = False
                for idx_b in range(len(day_df)):
                    v_b = vols_arr[idx_b]
                    if (
                        not entered_today
                        and wait_end_idx < idx_b < len(day_df) - 1
                        and len(rolling_nz) >= 5
                    ):
                        avg_20 = sum(rolling_nz[-20:]) / len(rolling_nz[-20:])
                        vol_eff = v_b if v_b > 0 else rolling_nz[-1]
                        vol_ok = vol_eff >= rvol_threshold * max(1.0, avg_20)
                        c_b = closes_arr[idx_b]
                        vw_b = vw_arr[idx_b]

                        can_buy = (
                            direction_filter in ("BOTH", "BUY")
                            and gap_pct >= min_gap_pct
                            and wait_lo > prev_day_close * 0.999
                            and c_b > wait_hi
                            and c_b >= vw_b
                            and vol_ok
                        )
                        can_sell = (
                            direction_filter in ("BOTH", "SELL")
                            and gap_pct <= -min_gap_pct
                            and wait_hi < prev_day_close * 1.001
                            and c_b < wait_lo
                            and c_b <= vw_b
                            and vol_ok
                        )
                        if can_buy or can_sell:
                            is_buy = can_buy
                            entry_p = round(c_b, 2)
                            raw_sl = min(wait_lo, lows_arr[idx_b]) if is_buy else max(wait_hi, highs_arr[idx_b])
                            stop_p = round(max(raw_sl, entry_p * (1.0 - sl_frac)) if is_buy else min(raw_sl, entry_p * (1.0 + sl_frac)), 2)
                            risk_ps = max(0.5, abs(entry_p - stop_p))
                            target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                            qty = max(1, math.floor(risk_per_trade / risk_ps))

                            exit_p = closes_arr[-1]
                            exit_t = ts_list[-1].strftime("%H:%M")
                            reason = "EOD Square-Off"
                            for j in range(idx_b + 1, len(day_df)):
                                t_j = ts_list[j]
                                if is_buy:
                                    if lows_arr[j] <= stop_p:
                                        exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Quick Stop Loss"
                                        break
                                    if highs_arr[j] >= target_p:
                                        exit_p, exit_t, reason = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g})"
                                        break
                                    if exit_on_gap_fail and closes_arr[j] < open_p and closes_arr[j] < vw_arr[j]:
                                        exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "Gap Fail Exit"
                                        break
                                else:
                                    if highs_arr[j] >= stop_p:
                                        exit_p, exit_t, reason = stop_p, t_j.strftime("%H:%M"), "Quick Stop Loss"
                                        break
                                    if lows_arr[j] <= target_p:
                                        exit_p, exit_t, reason = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g})"
                                        break
                                    if exit_on_gap_fail and closes_arr[j] > open_p and closes_arr[j] > vw_arr[j]:
                                        exit_p, exit_t, reason = closes_arr[j], t_j.strftime("%H:%M"), "Gap Fail Exit"
                                        break

                            pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                            r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                            trades.append(
                                IntradayBacktestTrade(
                                    symbol=symbol,
                                    trade_date=trade_date.strftime("%Y-%m-%d"),
                                    direction="BUY" if is_buy else "SELL",
                                    signal_time=ts_list[idx_b].strftime("%H:%M"),
                                    exit_time=exit_t,
                                    entry_price=entry_p,
                                    stop_loss=stop_p,
                                    target_price=target_p,
                                    exit_price=round(exit_p, 2),
                                    qty=qty,
                                    pnl_inr=pnl_inr,
                                    r_multiple=r_mult,
                                    exit_reason=reason,
                                )
                            )
                            entered_today = True
                    if v_b > 0:
                        rolling_nz.append(v_b)
                prev_day_close = float(closes_arr[-1])
        else:
            opens_arr = work["open"].astype(float).tolist()
            highs_arr = work["high"].astype(float).tolist()
            lows_arr = work["low"].astype(float).tolist()
            closes_arr = work["close"].astype(float).tolist()
            vols_arr = work["volume"].astype(float).tolist()
            dates_list = work["_date"].tolist()
            vol_s20 = pd.Series(vols_arr).replace(0, np.nan).rolling(20, min_periods=5).mean().fillna(1.0).tolist()

            for i in range(10, len(work)):
                d_i = dates_list[i]
                if year is not None and d_i.year != year:
                    continue
                prev_c = closes_arr[i - 1]
                open_p = opens_arr[i]
                gap_pct = ((open_p - prev_c) / max(1e-6, prev_c)) * 100.0
                if vols_arr[i] < rvol_threshold * max(1.0, vol_s20[i]):
                    continue

                c_i, h_i, l_i = closes_arr[i], highs_arr[i], lows_arr[i]
                can_buy = direction_filter in ("BOTH", "BUY") and gap_pct >= min_gap_pct and l_i > prev_c and c_i > open_p
                can_sell = direction_filter in ("BOTH", "SELL") and gap_pct <= -min_gap_pct and h_i < prev_c and c_i < open_p
                if not (can_buy or can_sell):
                    continue

                is_buy = can_buy
                entry_p = round(open_p * 1.002 if is_buy else open_p * 0.998, 2)
                stop_p = round(entry_p * (1.0 - sl_frac) if is_buy else entry_p * (1.0 + sl_frac), 2)
                risk_ps = max(0.5, abs(entry_p - stop_p))
                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                qty = max(1, math.floor(risk_per_trade / risk_ps))

                if is_buy:
                    exit_p, reason = (stop_p, "Quick Stop Loss") if l_i <= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if h_i >= target_p else (c_i, "EOD Square-Off"))
                else:
                    exit_p, reason = (stop_p, "Quick Stop Loss") if h_i >= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if l_i <= target_p else (c_i, "EOD Square-Off"))

                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                trades.append(
                    IntradayBacktestTrade(
                        symbol=symbol,
                        trade_date=d_i.strftime("%Y-%m-%d"),
                        direction="BUY" if is_buy else "SELL",
                        signal_time="Daily Open",
                        exit_time="Daily Close",
                        entry_price=entry_p,
                        stop_loss=stop_p,
                        target_price=target_p,
                        exit_price=round(exit_p, 2),
                        qty=qty,
                        pnl_inr=pnl_inr,
                        r_multiple=r_mult,
                        exit_reason=reason,
                    )
                )

        return trades

    # ------------------------------------------------------------------
    # Strategy 5: 9/21 EMA Crossover + ADX > 20 Trend Filter
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_ema(series: pd.Series, span: int) -> pd.Series:
        """Compute Exponential Moving Average (EMA) on closing prices."""
        if series.empty:
            return pd.Series(dtype=float)
        return series.astype(float).ewm(span=max(1, int(span)), adjust=False).mean()

    @staticmethod
    def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Compute Wilder-smoothed Average Directional Index ADX(14) for trend strength (>20 trending, <20 choppy)."""
        if df is None or df.empty:
            return pd.Series(dtype=float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        prev_close = close.shift(1).fillna(close)

        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        up_move = high.diff().fillna(0.0)
        down_move = (-low.diff()).fillna(0.0)
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

        alpha = 1.0 / max(1, int(period))
        atr = tr.ewm(alpha=alpha, adjust=False, min_periods=1).mean().replace(0, 1e-6)
        plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=1).mean() / atr
        minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=1).mean() / atr
        di_sum = (plus_di + minus_di).replace(0, 1e-6)
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum
        adx = dx.ewm(alpha=alpha, adjust=False, min_periods=1).mean().fillna(0.0)
        return adx

    @classmethod
    def _build_nifty_adx_map(cls, nifty_df: pd.DataFrame | None, period: int = 14) -> tuple[dict[Any, float], dict[Any, float], float]:
        """Precompute bar-level, day-level, and latest NIFTY ADX(14) values."""
        bar_map: dict[Any, float] = {}
        day_map: dict[Any, float] = {}
        latest_adx = 0.0
        if nifty_df is None or nifty_df.empty:
            return bar_map, day_map, latest_adx

        ts_col = "timestamp" if "timestamp" in nifty_df.columns else ("date" if "date" in nifty_df.columns else None)
        if ts_col is None:
            return bar_map, day_map, latest_adx

        work = nifty_df.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if work.empty:
            return bar_map, day_map, latest_adx

        adx_s = cls.calculate_adx(work, period=period)
        work["_d"] = work["_ts"].dt.date
        latest_adx = round(float(adx_s.iloc[-1]), 1)
        for ts_v, a_v in zip(work["_ts"], adx_s):
            bar_map[ts_v] = round(float(a_v), 1)
        for d_v, grp in work.groupby("_d"):
            day_map[d_v] = round(float(adx_s.loc[grp.index].iloc[-1]), 1)
        return bar_map, day_map, latest_adx

    def evaluate_ema_crossover_rules(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_df: pd.DataFrame | None = None,
        adx_threshold: float = 20.0,
        rr_ratio: float = 1.5,
        swing_lookback: int = 6,
    ) -> dict[str, Any] | None:
        """
        Evaluate Mechanical 9/21 EMA Crossover rules on 5-minute candlesticks:
        - Long: 9 EMA crosses above 21 EMA + candle closes above both EMAs
        - Short: 9 EMA crosses below 21 EMA + candle closes below both EMAs
        - Stop Loss: Most recent swing low (long) or swing high (short)
        - Target: 1.5x stop distance OR previous swing level — whichever comes first
        - Trend Filter: ADX(14) > 20 (skip choppy ADX <= 20 days)
        """
        if df is None or df.empty:
            return None

        work = self.resample_ohlcv(df, timeframe="5m")
        today_df, prior_df = self._split_latest_session(work)
        if today_df.empty or len(today_df) < 3:
            return None

        if prior_df is not None and not prior_df.empty:
            prior_tail = prior_df.tail(50).reset_index(drop=True)
            comb = pd.concat([prior_tail, today_df], ignore_index=True)
            offset = len(prior_tail)
        else:
            comb = today_df.reset_index(drop=True)
            offset = 0

        ema9_all = self.calculate_ema(comb["close"], 9)
        ema21_all = self.calculate_ema(comb["close"], 21)
        adx_all = self.calculate_adx(comb, period=14)

        ema9_today = ema9_all.iloc[offset:].reset_index(drop=True)
        ema21_today = ema21_all.iloc[offset:].reset_index(drop=True)
        adx_today = adx_all.iloc[offset:].reset_index(drop=True)

        closes_l = today_df["close"].astype(float).tolist()
        highs_l = today_df["high"].astype(float).tolist()
        lows_l = today_df["low"].astype(float).tolist()
        e9_l = ema9_today.astype(float).tolist()
        e21_l = ema21_today.astype(float).tolist()

        ltp = round(closes_l[-1], 2)
        ema9_val = round(e9_l[-1], 2)
        ema21_val = round(e21_l[-1], 2)
        stock_adx = round(float(adx_today.iloc[-1]), 1)

        ts_col = "timestamp" if "timestamp" in today_df.columns else ("date" if "date" in today_df.columns else None)
        bar_time, bar_date, ts_series = "—", "", None
        if ts_col is not None:
            ts_series = pd.to_datetime(today_df[ts_col], errors="coerce")
            last_ts = ts_series.iloc[-1]
            if pd.notna(last_ts):
                bar_time = last_ts.strftime("%H:%M")
                bar_date = last_ts.strftime("%d %b %Y")

        nifty_adx: float | None = None
        if nifty_df is not None and not nifty_df.empty:
            n_bar_map, n_day_map, n_latest = self._build_nifty_adx_map(nifty_df, period=14)
            if ts_series is not None and pd.notna(ts_series.iloc[-1]):
                ts_last = ts_series.iloc[-1]
                nifty_adx = n_bar_map.get(ts_last, n_day_map.get(ts_last.date(), n_latest))
            else:
                nifty_adx = n_latest

        active_adx = nifty_adx if (nifty_adx is not None and nifty_adx > 0) else stock_adx
        adx_ok = bool(active_adx > adx_threshold)

        # Find latest valid mechanical crossover + candle close confirmation today
        cross_idx: int | None = None
        cross_dir: str = ""
        signal_time = ""
        for idx_b in range(1, len(today_df)):
            bull_cross = e9_l[idx_b - 1] <= e21_l[idx_b - 1] and e9_l[idx_b] > e21_l[idx_b] and closes_l[idx_b] > e9_l[idx_b] and closes_l[idx_b] > e21_l[idx_b]
            bear_cross = e9_l[idx_b - 1] >= e21_l[idx_b - 1] and e9_l[idx_b] < e21_l[idx_b] and closes_l[idx_b] < e9_l[idx_b] and closes_l[idx_b] < e21_l[idx_b]
            if bull_cross:
                cross_idx, cross_dir = idx_b, "BUY"
            elif bear_cross:
                cross_idx, cross_dir = idx_b, "SELL"

        if cross_idx is not None and ts_series is not None and pd.notna(ts_series.iloc[cross_idx]):
            signal_time = ts_series.iloc[cross_idx].strftime("%H:%M")

        above_both = bool(ltp > ema9_val and ltp > ema21_val and ema9_val > ema21_val)
        below_both = bool(ltp < ema9_val and ltp < ema21_val and ema9_val < ema21_val)

        if cross_dir == "BUY" and above_both:
            raw_dir = "BUY"
            signal_side = "BUY" if adx_ok else "SKIP (CHOPPY)"
        elif cross_dir == "SELL" and below_both:
            raw_dir = "SELL"
            signal_side = "SELL" if adx_ok else "SKIP (CHOPPY)"
        elif ema9_val >= ema21_val:
            raw_dir = "BUY"
            signal_side = "WATCH (LONG)" if adx_ok else "SKIP (CHOPPY)"
        else:
            raw_dir = "SELL"
            signal_side = "WATCH (SHORT)" if adx_ok else "SKIP (CHOPPY)"

        # Swing SL & earlier-of (1.5R vs previous swing level) Target
        ref_i = cross_idx if (cross_idx is not None and signal_side in ("BUY", "SELL")) else len(today_df) - 1
        win_lo = max(0, ref_i - max(3, int(swing_lookback)))
        swing_low = round(float(min(lows_l[win_lo : ref_i + 1])), 2)
        swing_high = round(float(max(highs_l[win_lo : ref_i + 1])), 2)
        prior_swing_high = round(float(max(highs_l[max(0, win_lo - 10) : win_lo + 1])), 2) if win_lo > 0 else swing_high
        prior_swing_low = round(float(min(lows_l[max(0, win_lo - 10) : win_lo + 1])), 2) if win_lo > 0 else swing_low

        entry = ltp
        if raw_dir == "BUY":
            stop = round(min(swing_low, round(entry * 0.996, 2)), 2)
            risk_ps = max(0.5, entry - stop)
            tgt_r = round(entry + rr_ratio * risk_ps, 2)
            if prior_swing_high > entry + 0.5 * risk_ps and prior_swing_high < tgt_r:
                target = prior_swing_high
                target_type = "Prev Swing High"
            else:
                target = tgt_r
                target_type = f"{rr_ratio:g}R Target"
        else:
            stop = round(max(swing_high, round(entry * 1.004, 2)), 2)
            risk_ps = max(0.5, stop - entry)
            tgt_r = round(entry - rr_ratio * risk_ps, 2)
            if prior_swing_low < entry - 0.5 * risk_ps and prior_swing_low > tgt_r:
                target = prior_swing_low
                target_type = "Prev Swing Low"
            else:
                target = tgt_r
                target_type = f"{rr_ratio:g}R Target"

        return {
            "symbol": symbol,
            "today_df": today_df,
            "ema9_series": ema9_today,
            "ema21_series": ema21_today,
            "adx_series": adx_today,
            "ltp": ltp,
            "ema9": ema9_val,
            "ema21": ema21_val,
            "stock_adx": stock_adx,
            "nifty_adx": nifty_adx,
            "active_adx": active_adx,
            "adx_threshold": adx_threshold,
            "adx_trending": adx_ok,
            "cross_dir": cross_dir or "None",
            "signal_side": signal_side,
            "bar_time": bar_time,
            "bar_date": bar_date,
            "signal_time": signal_time,
            "signal_bar_idx": cross_idx,
            "swing_low": swing_low,
            "swing_high": swing_high,
            "target_type": target_type,
            "checks": {
                "ema_cross": cross_idx is not None,
                "close_beyond_both": above_both if raw_dir == "BUY" else below_both,
                "adx_above_20": adx_ok,
            },
            "entry": entry,
            "stop": stop,
            "target": target,
            "rr_ratio": round(abs(target - entry) / max(0.5, abs(entry - stop)), 2),
        }

    def backtest_symbol_ema_crossover(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_df: pd.DataFrame | None = None,
        year: int | None = None,
        adx_threshold: float = 20.0,
        adx_regime: str = "TRENDING_ONLY",
        rr_ratio: float = 1.5,
        swing_lookback: int = 6,
        risk_per_trade: float = 2500.0,
        direction_filter: str = "BOTH",
    ) -> list[IntradayBacktestTrade]:
        """
        Simulate Mechanical 9/21 EMA Crossover trades on 5m / 60m / 1d bars.
        `adx_regime`:
          - 'TRENDING_ONLY': only take entries when ADX > adx_threshold (skip choppy days)
          - 'CHOPPY_ONLY': only take entries when ADX <= adx_threshold (prove whipsaw drag)
          - 'ALL_DAYS': take every 9/21 crossover regardless of ADX
        """
        if df is None or df.empty:
            return []

        work = self.resample_ohlcv(df, timeframe="5m") if len(df) > 40 else df.copy()
        ts_col = "timestamp" if "timestamp" in work.columns else ("date" if "date" in work.columns else None)
        if ts_col is None:
            return []

        work = work.copy()
        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 25:
            return []

        work["_date"] = work["_ts"].dt.date
        work["_ema9"] = self.calculate_ema(work["close"], 9)
        work["_ema21"] = self.calculate_ema(work["close"], 21)
        work["_adx"] = self.calculate_adx(work, period=14)
        nifty_bar_adx, nifty_day_adx, _ = self._build_nifty_adx_map(nifty_df, period=14)

        median_bpd = float(work.groupby("_date").size().median())
        trades: list[IntradayBacktestTrade] = []

        if median_bpd >= 2:
            for trade_date, day_df in work.groupby("_date", sort=True):
                if (year is not None and trade_date.year != year) or len(day_df) < 10:
                    continue
                day_df = day_df.reset_index(drop=True)
                highs_arr = day_df["high"].astype(float).tolist()
                lows_arr = day_df["low"].astype(float).tolist()
                closes_arr = day_df["close"].astype(float).tolist()
                e9_arr = day_df["_ema9"].astype(float).tolist()
                e21_arr = day_df["_ema21"].astype(float).tolist()
                adx_arr = day_df["_adx"].astype(float).tolist()
                ts_list = day_df["_ts"].tolist()

                day_trades_count = 0
                in_trade_until = -1
                for idx_b in range(2, len(day_df) - 1):
                    if idx_b <= in_trade_until or day_trades_count >= 4:
                        continue
                    t_cur = ts_list[idx_b]
                    if t_cur.hour > 15 or (t_cur.hour == 15 and t_cur.minute >= 10):
                        break

                    n_adx = nifty_bar_adx.get(t_cur, nifty_day_adx.get(trade_date))
                    eff_adx = n_adx if (n_adx is not None and n_adx > 0) else adx_arr[idx_b]
                    if adx_regime == "TRENDING_ONLY" and eff_adx <= adx_threshold:
                        continue
                    if adx_regime == "CHOPPY_ONLY" and eff_adx > adx_threshold:
                        continue

                    bull_c = e9_arr[idx_b - 1] <= e21_arr[idx_b - 1] and e9_arr[idx_b] > e21_arr[idx_b] and closes_arr[idx_b] > e9_arr[idx_b] and closes_arr[idx_b] > e21_arr[idx_b]
                    bear_c = e9_arr[idx_b - 1] >= e21_arr[idx_b - 1] and e9_arr[idx_b] < e21_arr[idx_b] and closes_arr[idx_b] < e9_arr[idx_b] and closes_arr[idx_b] < e21_arr[idx_b]

                    can_buy = direction_filter in ("BOTH", "BUY") and bull_c
                    can_sell = direction_filter in ("BOTH", "SELL") and bear_c
                    if not (can_buy or can_sell):
                        continue

                    is_buy = can_buy
                    entry_p = round(closes_arr[idx_b], 2)
                    win_lo = max(0, idx_b - max(3, int(swing_lookback)))
                    sw_low = round(float(min(lows_arr[win_lo : idx_b + 1])), 2)
                    sw_high = round(float(max(highs_arr[win_lo : idx_b + 1])), 2)
                    prior_sw_hi = round(float(max(highs_arr[max(0, win_lo - 10) : win_lo + 1])), 2) if win_lo > 0 else sw_high
                    prior_sw_lo = round(float(min(lows_arr[max(0, win_lo - 10) : win_lo + 1])), 2) if win_lo > 0 else sw_low

                    if is_buy:
                        stop_p = round(min(sw_low, entry_p * 0.996), 2)
                        risk_ps = max(0.5, entry_p - stop_p)
                        tgt_r = round(entry_p + rr_ratio * risk_ps, 2)
                        target_p = prior_sw_hi if (prior_sw_hi > entry_p + 0.5 * risk_ps and prior_sw_hi < tgt_r) else tgt_r
                    else:
                        stop_p = round(max(sw_high, entry_p * 1.004), 2)
                        risk_ps = max(0.5, stop_p - entry_p)
                        tgt_r = round(entry_p - rr_ratio * risk_ps, 2)
                        target_p = prior_sw_lo if (prior_sw_lo < entry_p - 0.5 * risk_ps and prior_sw_lo > tgt_r) else tgt_r

                    qty = max(1, math.floor(risk_per_trade / risk_ps))
                    exit_p = closes_arr[-1]
                    exit_t = ts_list[-1].strftime("%H:%M")
                    reason = "EOD Square-Off"
                    exit_j = len(day_df) - 1

                    for j in range(idx_b + 1, len(day_df)):
                        t_j = ts_list[j]
                        if is_buy:
                            if lows_arr[j] <= stop_p:
                                exit_p, exit_t, reason, exit_j = stop_p, t_j.strftime("%H:%M"), "Swing Stop Loss", j
                                break
                            if highs_arr[j] >= target_p:
                                exit_p, exit_t, reason, exit_j = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g} / Swing)", j
                                break
                        else:
                            if highs_arr[j] >= stop_p:
                                exit_p, exit_t, reason, exit_j = stop_p, t_j.strftime("%H:%M"), "Swing Stop Loss", j
                                break
                            if lows_arr[j] <= target_p:
                                exit_p, exit_t, reason, exit_j = target_p, t_j.strftime("%H:%M"), f"Target (1:{rr_ratio:g} / Swing)", j
                                break

                    pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                    r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                    trades.append(
                        IntradayBacktestTrade(
                            symbol=symbol,
                            trade_date=trade_date.strftime("%Y-%m-%d"),
                            direction="BUY" if is_buy else "SELL",
                            signal_time=t_cur.strftime("%H:%M"),
                            exit_time=exit_t,
                            entry_price=entry_p,
                            stop_loss=stop_p,
                            target_price=target_p,
                            exit_price=round(exit_p, 2),
                            qty=qty,
                            pnl_inr=pnl_inr,
                            r_multiple=r_mult,
                            exit_reason=reason,
                        )
                    )
                    day_trades_count += 1
                    in_trade_until = exit_j
        else:
            highs_arr = work["high"].astype(float).tolist()
            lows_arr = work["low"].astype(float).tolist()
            closes_arr = work["close"].astype(float).tolist()
            e9_arr = work["_ema9"].astype(float).tolist()
            e21_arr = work["_ema21"].astype(float).tolist()
            adx_arr = work["_adx"].astype(float).tolist()
            dates_list = work["_date"].tolist()

            for i in range(22, len(work)):
                d_i = dates_list[i]
                if year is not None and d_i.year != year:
                    continue
                eff_adx = nifty_day_adx.get(d_i, adx_arr[i])
                if adx_regime == "TRENDING_ONLY" and eff_adx <= adx_threshold:
                    continue
                if adx_regime == "CHOPPY_ONLY" and eff_adx > adx_threshold:
                    continue

                bull_c = e9_arr[i - 1] <= e21_arr[i - 1] and e9_arr[i] > e21_arr[i] and closes_arr[i] > e9_arr[i] and closes_arr[i] > e21_arr[i]
                bear_c = e9_arr[i - 1] >= e21_arr[i - 1] and e9_arr[i] < e21_arr[i] and closes_arr[i] < e9_arr[i] and closes_arr[i] < e21_arr[i]
                can_buy = direction_filter in ("BOTH", "BUY") and bull_c
                can_sell = direction_filter in ("BOTH", "SELL") and bear_c
                if not (can_buy or can_sell):
                    continue

                is_buy = can_buy
                entry_p = round(closes_arr[i], 2)
                sw_low = round(float(min(lows_arr[max(0, i - 5) : i + 1])), 2)
                sw_high = round(float(max(highs_arr[max(0, i - 5) : i + 1])), 2)
                stop_p = round(min(sw_low, entry_p * 0.985) if is_buy else max(sw_high, entry_p * 1.015), 2)
                risk_ps = max(0.5, abs(entry_p - stop_p))
                target_p = round(entry_p + rr_ratio * risk_ps if is_buy else entry_p - rr_ratio * risk_ps, 2)
                qty = max(1, math.floor(risk_per_trade / risk_ps))

                if i + 1 < len(work):
                    nh, nl, nc = highs_arr[i + 1], lows_arr[i + 1], closes_arr[i + 1]
                    if is_buy:
                        exit_p, reason = (stop_p, "Swing Stop Loss") if nl <= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if nh >= target_p else (nc, "Next Close Exit"))
                    else:
                        exit_p, reason = (stop_p, "Swing Stop Loss") if nh >= stop_p else ((target_p, f"Target (1:{rr_ratio:g})") if nl <= target_p else (nc, "Next Close Exit"))
                else:
                    exit_p, reason = entry_p, "End of Sample"

                pnl_inr = round(((exit_p - entry_p) if is_buy else (entry_p - exit_p)) * qty, 2)
                r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
                trades.append(
                    IntradayBacktestTrade(
                        symbol=symbol,
                        trade_date=d_i.strftime("%Y-%m-%d"),
                        direction="BUY" if is_buy else "SELL",
                        signal_time="Daily Close",
                        exit_time="Next Session",
                        entry_price=entry_p,
                        stop_loss=stop_p,
                        target_price=target_p,
                        exit_price=round(exit_p, 2),
                        qty=qty,
                        pnl_inr=pnl_inr,
                        r_multiple=r_mult,
                        exit_reason=reason,
                    )
                )

        return trades
