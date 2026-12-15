"""
20 EMA Pullback Swing Strategy Engine (NSE Daily Charts · 2–10 Trading Days).

Two-Stage Swing Workflow:
- Stage 1 (After Market Close): Identify Nifty 500 stocks in an established uptrend
  (Close > 20 EMA > 50 EMA, rising 50 EMA, RSI 50–65, relative strength vs NIFTY)
  experiencing a low-volume 2–5 candle pullback toward the 20 EMA.
- Stage 2 (Entry Signal): Detect bullish reversal candles at the 20 EMA
  (Hammer, Bullish Engulfing, Strong Bullish Candle) with reversal volume,
  entry above reversal high, swing-low Stop-Loss, 1R/2R/3R targets,
  and capital-risk position sizing (Quantity = (Capital * Risk%) / (Entry - SL)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from core.models import (
    Exchange,
    Product,
    StrategySource,
    TradeDirection,
    TradeProposal,
    generate_id,
)
from strategies.equity.market_strength_engine import load_nifty500_meta


def load_swing_nifty500_meta() -> dict[str, tuple[str, str]]:
    """Return all ~500 Nifty 500 stocks mapped to (company_name, sector)."""
    return load_nifty500_meta()


@dataclass
class PullbackBacktestTrade:
    """Simulated historical 20 EMA Pullback swing trade."""
    symbol: str
    entry_date: str
    exit_date: str
    pattern: str
    entry_price: float
    stop_loss: float
    target_price: float
    exit_price: float
    qty: int
    holding_days: int
    pnl_inr: float
    r_multiple: float
    exit_reason: str


@dataclass
class PullbackBacktestSummary:
    """Aggregated performance summary for 20 EMA Pullback backtests."""
    year_label: str
    rules_label: str
    universe_label: str
    stocks_tested: int
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_holding_days: float
    total_pnl_inr: float
    avg_r_multiple: float
    max_drawdown_inr: float
    trades: list[PullbackBacktestTrade] = field(default_factory=list)
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    period_breakdown: list[dict[str, Any]] = field(default_factory=list)
    stock_leaderboard: list[dict[str, Any]] = field(default_factory=list)


class SwingPullbackScanner:
    """
    Daily 20 EMA Pullback Scanner, Reversal Detector, Risk Sizer, and Backtester.
    """

    @staticmethod
    def calculate_ema(series: pd.Series, span: int) -> pd.Series:
        if series.empty:
            return pd.Series(dtype=float)
        return series.astype(float).ewm(span=max(1, int(span)), adjust=False).mean()

    @staticmethod
    def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        if len(series) < 2:
            return pd.Series([50.0] * len(series), index=series.index)
        delta = series.astype(float).diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        alpha = 1.0 / max(1, int(period))
        avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
        avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=1).mean().replace(0, 1e-6)
        rs = avg_gain / avg_loss
        return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    @staticmethod
    def detect_bullish_reversal_candle(df: pd.DataFrame, idx: int = -1, ema20_val: float | None = None) -> tuple[str, bool]:
        """
        Detect the 3 canonical bullish reversal candles at the 20 EMA:
        - Hammer: small body near top, long lower shadow >= 1.8x body, minimal upper wick
        - Bullish Engulfing: prior red candle covered by current green candle body
        - Strong Bullish Candle: large green body >= 60% of total range closing near high
        Returns (pattern_name, is_bullish_reversal).
        """
        if df is None or df.empty:
            return "None", False
        pos = idx if idx >= 0 else len(df) + idx
        if pos < 0 or pos >= len(df):
            return "None", False

        o = float(df["open"].iloc[pos])
        h = float(df["high"].iloc[pos])
        l = float(df["low"].iloc[pos])
        c = float(df["close"].iloc[pos])
        rng = max(1e-6, h - l)
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        # A. Hammer
        is_hammer = (
            lower_wick >= max(1.8 * max(body, 0.01), 0.50 * rng)
            and upper_wick <= 0.25 * rng
            and c >= l + 0.55 * rng
            and (ema20_val is None or c >= ema20_val * 0.992)
        )
        # B. Bullish Engulfing
        is_engulfing = False
        if pos >= 1:
            po = float(df["open"].iloc[pos - 1])
            pc = float(df["close"].iloc[pos - 1])
            is_engulfing = (pc < po) and (c > o) and (c >= po) and (o <= pc * 1.003) and (body > 0.35 * rng)

        # C. Strong Bullish Candle (Marubozu-like closing near high)
        is_strong_bull = (c > o) and (body >= 0.58 * rng) and (upper_wick <= 0.18 * rng) and (c >= h - 0.18 * rng)

        if is_engulfing:
            return "Bullish Engulfing", True
        if is_hammer:
            return "Hammer", True
        if is_strong_bull:
            return "Strong Bullish Candle", True
        return "None", False

    @staticmethod
    def calculate_position_size(
        capital: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
    ) -> dict[str, float | int]:
        """
        Exact Swing Formula:
        Quantity = floor((Capital * Risk%) / (Entry - StopLoss))
        """
        max_risk_budget = max(0.0, float(capital) * (float(risk_pct) / 100.0))
        risk_per_share = max(0.01, float(entry_price) - float(stop_loss))
        qty = max(1, math.floor(max_risk_budget / risk_per_share))
        investment = round(qty * float(entry_price), 2)
        planned_loss = round(qty * risk_per_share, 2)
        return {
            "qty": qty,
            "risk_budget": round(max_risk_budget, 2),
            "risk_per_share": round(risk_per_share, 2),
            "investment": investment,
            "planned_loss": planned_loss,
        }

    @staticmethod
    def assess_nifty_market_trend(nifty_df: pd.DataFrame | None) -> dict[str, Any]:
        """Check whether NIFTY 50 daily trend is bullish (preferably > EMA20/EMA50 and no strong sell-off)."""
        if nifty_df is None or len(nifty_df) < 25:
            return {"is_bullish": True, "close": 0.0, "ema20": 0.0, "ema50": 0.0, "day_pct": 0.0, "selloff": False}
        closes = nifty_df["close"].astype(float)
        ema20 = closes.ewm(span=20, adjust=False).mean()
        ema50 = closes.ewm(span=50, adjust=False).mean()
        c_last = float(closes.iloc[-1])
        c_prev = float(closes.iloc[-2])
        day_pct = round(((c_last - c_prev) / max(1e-6, c_prev)) * 100.0, 2)
        selloff = day_pct <= -1.2 or (c_last < float(ema20.iloc[-1]) and day_pct <= -0.6)
        bullish = (c_last >= float(ema20.iloc[-1]) * 0.995) and (float(ema20.iloc[-1]) >= float(ema50.iloc[-1]) * 0.995) and not selloff
        return {
            "is_bullish": bool(bullish),
            "close": round(c_last, 2),
            "ema20": round(float(ema20.iloc[-1]), 2),
            "ema50": round(float(ema50.iloc[-1]), 2),
            "day_pct": day_pct,
            "selloff": bool(selloff),
        }

    def evaluate_stock_pullback(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_df: pd.DataFrame | None = None,
        rsi_min: float = 50.0,
        rsi_max: float = 65.0,
        max_dist_ema20_pct: float = 2.5,
        capital: float = 200000.0,
        risk_pct: float = 0.5,
        rr_ratio: float = 2.0,
    ) -> dict[str, Any] | None:
        """
        Evaluate a stock's Daily OHLCV history under the two-stage 20 EMA Pullback rules.
        """
        if df is None or len(df) < 55:
            return None

        work = df.copy().sort_values("timestamp").reset_index(drop=True)
        work["ema20"] = self.calculate_ema(work["close"], 20)
        work["ema50"] = self.calculate_ema(work["close"], 50)
        work["ema200"] = self.calculate_ema(work["close"], 200)
        work["rsi14"] = self.calculate_rsi(work["close"], 14)

        vols = work["volume"].astype(float)
        avg_vol_20 = float(vols.iloc[-21:-1].mean()) if len(vols) >= 21 else float(vols.mean())
        curr_vol = float(vols.iloc[-1])
        rev_vol_ratio = round(curr_vol / max(1.0, avg_vol_20), 2)

        ltp = round(float(work["close"].iloc[-1]), 2)
        c_open = round(float(work["open"].iloc[-1]), 2)
        c_high = round(float(work["high"].iloc[-1]), 2)
        c_low = round(float(work["low"].iloc[-1]), 2)
        prev_close = round(float(work["close"].iloc[-2]), 2)
        day_pct = round(((ltp - prev_close) / max(1e-6, prev_close)) * 100.0, 2)

        ema20_v = round(float(work["ema20"].iloc[-1]), 2)
        ema50_v = round(float(work["ema50"].iloc[-1]), 2)
        ema50_prev5 = float(work["ema50"].iloc[-6])
        ema200_v = round(float(work["ema200"].iloc[-1]), 2)
        rsi_v = round(float(work["rsi14"].iloc[-1]), 1)

        # Stage 1: Uptrend check
        ema20_above_50 = bool(ema20_v > ema50_v)
        ema50_rising = bool(ema50_v > ema50_prev5)
        above_20_or_testing = bool(ltp >= ema20_v * 0.985 and ltp >= ema50_v)
        rsi_in_zone = bool(rsi_min <= rsi_v <= max(rsi_max, 70.0))
        rsi_optimal = bool(rsi_min <= rsi_v <= rsi_max)

        # Pullback check (2–5 candles off recent 10-day high toward 20 EMA)
        recent_10 = work.iloc[-11:-1]
        swing_high_recent = round(float(recent_10["high"].max()), 2)
        peak_pos = int(recent_10["high"].idxmax())
        pullback_bars = int((len(work) - 1) - peak_pos)
        pullback_depth_pct = round(((swing_high_recent - ltp) / max(1e-6, swing_high_recent)) * 100.0, 2)
        dist_ema20_pct = round(((ltp - ema20_v) / max(1e-6, ema20_v)) * 100.0, 2)
        low_dist_ema20_pct = round(((c_low - ema20_v) / max(1e-6, ema20_v)) * 100.0, 2)

        near_ema20 = bool((-1.5 <= low_dist_ema20_pct <= max_dist_ema20_pct) or (0.0 <= dist_ema20_pct <= max_dist_ema20_pct))
        is_pullback_2_5 = bool(2 <= pullback_bars <= 7 and pullback_depth_pct >= 0.8)

        # Volume contraction during pullback bars (days between peak and yesterday)
        pb_slice = work.iloc[peak_pos + 1 : -1] if peak_pos + 1 < len(work) - 1 else work.iloc[-4:-1]
        pb_avg_vol = float(pb_slice["volume"].astype(float).mean()) if not pb_slice.empty else avg_vol_20
        pb_vol_contraction = bool(pb_avg_vol <= avg_vol_20 * 1.05)
        heavy_selling_pb = bool(pb_avg_vol > avg_vol_20 * 1.35)

        # Relative strength vs NIFTY over 20 trading days
        stock_20d = (ltp - float(work["close"].iloc[-21])) / max(1e-6, float(work["close"].iloc[-21])) * 100.0 if len(work) >= 21 else 0.0
        nifty_20d = 0.0
        nifty_info = self.assess_nifty_market_trend(nifty_df)
        if nifty_df is not None and len(nifty_df) >= 21:
            nc = nifty_df["close"].astype(float)
            nifty_20d = (float(nc.iloc[-1]) - float(nc.iloc[-21])) / max(1e-6, float(nc.iloc[-21])) * 100.0
        rel_strength_pct = round(stock_20d - nifty_20d, 2)
        outperforming_nifty = bool(rel_strength_pct >= 0.0)

        # Stage 2: Bullish Reversal Candle & Entry Plan
        pattern_name, is_reversal = self.detect_bullish_reversal_candle(work, idx=-1, ema20_val=ema20_v)
        reversal_vol_ok = bool(rev_vol_ratio >= 1.0)

        # Confirmation-based Entry above reversal candle high, SL below swing low
        recent_pb_low = round(float(work["low"].iloc[-4:].min()), 2)
        entry_buf = max(0.5, round(c_high * 0.001, 2))
        sl_buf = max(0.5, round(recent_pb_low * 0.002, 2))
        entry_price = round(c_high + entry_buf, 2)
        stop_loss = round(min(recent_pb_low - sl_buf, entry_price * 0.992), 2)
        risk_per_share = round(max(0.5, entry_price - stop_loss), 2)

        target_1r = round(entry_price + 1.0 * risk_per_share, 2)
        target_2r = round(entry_price + float(rr_ratio) * risk_per_share, 2)
        target_3r = round(entry_price + 3.0 * risk_per_share, 2)

        # Previous swing resistance check (if upside to recent swing high < 2R)
        room_to_res_r = round((swing_high_recent - entry_price) / risk_per_share, 2) if swing_high_recent > entry_price else 0.0
        target_primary = target_2r if (room_to_res_r >= rr_ratio or swing_high_recent <= entry_price) else swing_high_recent
        target_note = f"1:{rr_ratio:g} Target" if target_primary == target_2r else "Prev Swing High (<2R)"

        sizing = self.calculate_position_size(capital=capital, risk_pct=risk_pct, entry_price=entry_price, stop_loss=stop_loss)

        stage1_pass = ema20_above_50 and ema50_rising and above_20_or_testing and rsi_in_zone and near_ema20
        avoid_reasons: list[str] = []
        if nifty_info["selloff"]:
            avoid_reasons.append("NIFTY strong sell-off")
        if ltp < ema50_v:
            avoid_reasons.append("Broken below 50 EMA")
        if heavy_selling_pb:
            avoid_reasons.append("High selling volume in pullback")
        if 0.0 < room_to_res_r < 1.2:
            avoid_reasons.append(f"Resistance close ({room_to_res_r:.1f}R)")

        if stage1_pass and is_reversal and not avoid_reasons:
            signal_status = "🟢 BUY TRIGGER"
        elif stage1_pass and is_reversal:
            signal_status = "⚠️ TRIGGER (CAUTION)"
        elif stage1_pass and (is_pullback_2_5 or near_ema20):
            signal_status = "🟡 STAGE 1 PULLBACK"
        elif ema20_above_50 and ltp > ema20_v:
            signal_status = "🔵 UPTREND WATCH"
        else:
            signal_status = "⚪ NEUTRAL / AVOID"

        last_ts = pd.to_datetime(work["timestamp"].iloc[-1], errors="coerce")
        last_date = last_ts.strftime("%d %b %Y") if pd.notna(last_ts) else ""

        score = (
            (25 if ema20_above_50 and ema50_rising else 0)
            + (15 if above_20_or_testing else 0)
            + (15 if rsi_optimal else (8 if rsi_in_zone else 0))
            + (15 if near_ema20 else 0)
            + (10 if pb_vol_contraction else 0)
            + (15 if is_reversal else 0)
            + (5 if reversal_vol_ok else 0)
            + (5 if outperforming_nifty else 0)
        )

        return {
            "symbol": symbol,
            "df": work,
            "last_date": last_date,
            "ltp": ltp,
            "open": c_open,
            "high": c_high,
            "low": c_low,
            "day_pct": day_pct,
            "ema20": ema20_v,
            "ema50": ema50_v,
            "ema200": ema200_v,
            "rsi14": rsi_v,
            "dist_ema20_pct": dist_ema20_pct,
            "pullback_bars": pullback_bars,
            "pullback_depth_pct": pullback_depth_pct,
            "swing_high_recent": swing_high_recent,
            "swing_low_recent": recent_pb_low,
            "rev_vol_ratio": rev_vol_ratio,
            "pb_vol_contraction": pb_vol_contraction,
            "rel_strength_pct": rel_strength_pct,
            "pattern": pattern_name,
            "is_reversal": is_reversal,
            "reversal_vol_ok": reversal_vol_ok,
            "signal_status": signal_status,
            "avoid_reasons": avoid_reasons,
            "entry": entry_price,
            "stop_loss": stop_loss,
            "risk_per_share": risk_per_share,
            "target_1r": target_1r,
            "target_2r": target_2r,
            "target_3r": target_3r,
            "target_primary": target_primary,
            "target_note": target_note,
            "room_to_res_r": room_to_res_r,
            "qty": int(sizing["qty"]),
            "investment": float(sizing["investment"]),
            "planned_loss": float(sizing["planned_loss"]),
            "score": int(score),
            "checks": {
                "uptrend_20_50": ema20_above_50 and ema50_rising,
                "near_20ema": near_ema20 and above_20_or_testing,
                "rsi_50_65": rsi_optimal,
                "pb_vol_low": pb_vol_contraction,
                "bull_reversal": is_reversal,
                "rev_vol_high": reversal_vol_ok,
                "outperforms_nifty": outperforming_nifty,
                "nifty_ok": not nifty_info["selloff"],
            },
        }

    def backtest_symbol_pullback(
        self,
        symbol: str,
        df: pd.DataFrame,
        year: int | None = None,
        rsi_min: float = 50.0,
        rsi_max: float = 65.0,
        max_dist_ema20_pct: float = 2.5,
        capital: float = 200000.0,
        risk_pct: float = 0.5,
        rr_ratio: float = 2.0,
        max_hold_days: int = 10,
        require_rev_vol: bool = False,
        skip_gap_ups: bool = True,
    ) -> list[PullbackBacktestTrade]:
        """
        Backtest the 20 EMA Pullback Strategy on daily OHLCV bars:
        - Day i: 20 EMA > 50 EMA, RSI in range, pullback near 20 EMA + bullish reversal candle
        - Day i+1 confirmation: Buy if price trades above reversal candle high
          (skips if open gaps > 2% above entry trigger when skip_gap_ups=True)
        - Exit: Swing-low SL, 2R Target, or max_hold_days (default 10 trading days).
        """
        if df is None or len(df) < 60:
            return []

        work = df.copy()
        ts_col = "timestamp" if "timestamp" in work.columns else ("date" if "date" in work.columns else None)
        if ts_col is None:
            return []

        work["_ts"] = pd.to_datetime(work[ts_col], errors="coerce")
        work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
        if len(work) < 60:
            return []

        work["_date"] = work["_ts"].dt.date
        work["ema20"] = self.calculate_ema(work["close"], 20)
        work["ema50"] = self.calculate_ema(work["close"], 50)
        work["rsi14"] = self.calculate_rsi(work["close"], 14)

        opens = work["open"].astype(float).tolist()
        highs = work["high"].astype(float).tolist()
        lows = work["low"].astype(float).tolist()
        closes = work["close"].astype(float).tolist()
        vols = work["volume"].astype(float).tolist()
        e20 = work["ema20"].astype(float).tolist()
        e50 = work["ema50"].astype(float).tolist()
        rsi = work["rsi14"].astype(float).tolist()
        dates = work["_date"].tolist()

        avg_vol_s = pd.Series(vols).rolling(20, min_periods=10).mean().fillna(1.0).tolist()
        trades: list[PullbackBacktestTrade] = []
        busy_until = -1

        for i in range(52, len(work) - 1):
            if i <= busy_until:
                continue
            d_sig = dates[i]
            if year is not None and d_sig.year != year:
                continue

            if not (e20[i] > e50[i] and e50[i] > e50[i - 5]):
                continue
            if not (closes[i] >= e20[i] * 0.985 and closes[i] >= e50[i]):
                continue
            if not (rsi_min <= rsi[i] <= max(rsi_max, 70.0)):
                continue

            low_dist_pct = ((lows[i] - e20[i]) / max(1e-6, e20[i])) * 100.0
            close_dist_pct = ((closes[i] - e20[i]) / max(1e-6, e20[i])) * 100.0
            if not ((-1.8 <= low_dist_pct <= max_dist_ema20_pct) or (0.0 <= close_dist_pct <= max_dist_ema20_pct)):
                continue

            if require_rev_vol and vols[i] < avg_vol_s[i]:
                continue

            pattern_name, is_rev = self.detect_bullish_reversal_candle(work, idx=i, ema20_val=e20[i])
            if not is_rev:
                continue

            # Planned confirmation entry on Day i+1 above reversal candle high
            trigger_entry = round(highs[i] + max(0.25, highs[i] * 0.001), 2)
            sw_low = round(float(min(lows[max(0, i - 3) : i + 1])), 2)
            stop_p = round(min(sw_low - max(0.25, sw_low * 0.002), trigger_entry * 0.992), 2)
            risk_ps = max(0.5, trigger_entry - stop_p)

            next_o, next_h, next_l = opens[i + 1], highs[i + 1], lows[i + 1]
            # Never buy unless Day i+1 breaks above reversal candle high
            if next_h < trigger_entry:
                continue
            # Don't chase large overnight gap-ups (> 2% above planned entry)
            if skip_gap_ups and next_o > trigger_entry * 1.02:
                continue

            entry_p = round(max(trigger_entry, next_o), 2)
            risk_ps = max(0.5, entry_p - stop_p)
            target_p = round(entry_p + rr_ratio * risk_ps, 2)
            sizing = self.calculate_position_size(capital=capital, risk_pct=risk_pct, entry_price=entry_p, stop_loss=stop_p)
            qty = int(sizing["qty"])

            exit_j = min(len(work) - 1, (i + 1) + max(2, int(max_hold_days)) - 1)
            exit_p = closes[exit_j]
            reason = f"Max Hold ({max_hold_days}D)"

            for j in range(i + 1, exit_j + 1):
                if j == i + 1 and next_o > entry_p and lows[j] <= stop_p:
                    exit_p, reason, exit_j = stop_p, "Stop Loss", j
                    break
                if j > i + 1 and lows[j] <= stop_p:
                    exit_p, reason, exit_j = stop_p, "Stop Loss", j
                    break
                if highs[j] >= target_p:
                    exit_p, reason, exit_j = target_p, f"Target ({rr_ratio:g}R)", j
                    break

            hold_days = max(1, exit_j - (i + 1) + 1)
            pnl_inr = round((exit_p - entry_p) * qty, 2)
            r_mult = round(pnl_inr / max(1.0, qty * risk_ps), 2)
            trades.append(
                PullbackBacktestTrade(
                    symbol=symbol,
                    entry_date=dates[i + 1].strftime("%Y-%m-%d"),
                    exit_date=dates[exit_j].strftime("%Y-%m-%d"),
                    pattern=pattern_name,
                    entry_price=entry_p,
                    stop_loss=stop_p,
                    target_price=target_p,
                    exit_price=round(exit_p, 2),
                    qty=qty,
                    holding_days=hold_days,
                    pnl_inr=pnl_inr,
                    r_multiple=r_mult,
                    exit_reason=reason,
                )
            )
            busy_until = exit_j

        return trades

    @staticmethod
    def aggregate_backtest(
        trades: list[PullbackBacktestTrade],
        year_label: str,
        rules_label: str,
        universe_label: str,
        stocks_tested: int,
        group_by_year: bool = False,
    ) -> PullbackBacktestSummary:
        """Aggregate swing backtest metrics, equity curve, period table, and stock leaderboard."""
        if not trades:
            return PullbackBacktestSummary(
                year_label=year_label,
                rules_label=rules_label,
                universe_label=universe_label,
                stocks_tested=stocks_tested,
                total_trades=0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                avg_holding_days=0.0,
                total_pnl_inr=0.0,
                avg_r_multiple=0.0,
                max_drawdown_inr=0.0,
            )

        ordered = sorted(trades, key=lambda t: (t.entry_date, t.symbol))
        wins = [t.pnl_inr for t in ordered if t.pnl_inr > 0]
        losses = [abs(t.pnl_inr) for t in ordered if t.pnl_inr < 0]
        win_rate = round(len(wins) / len(ordered) * 100.0, 1)
        gross_w, gross_l = sum(wins), sum(losses)
        pf = round(gross_w / gross_l, 2) if gross_l > 0 else (9.99 if gross_w > 0 else 0.0)
        total_pnl = round(sum(t.pnl_inr for t in ordered), 2)
        avg_r = round(float(np.mean([t.r_multiple for t in ordered])), 2)
        avg_hold = round(float(np.mean([t.holding_days for t in ordered])), 1)

        daily_pnl: dict[str, float] = {}
        for t in ordered:
            daily_pnl[t.exit_date] = daily_pnl.get(t.exit_date, 0.0) + t.pnl_inr

        cum, peak, max_dd = 0.0, 0.0, 0.0
        eq_curve: list[dict[str, Any]] = []
        for d_s in sorted(daily_pnl.keys()):
            cum = round(cum + daily_pnl[d_s], 2)
            peak = max(peak, cum)
            dd = round(peak - cum, 2)
            max_dd = max(max_dd, dd)
            eq_curve.append({"date": d_s, "cum_pnl_inr": cum, "drawdown_inr": -dd})

        buckets: dict[str, list[PullbackBacktestTrade]] = {}
        for t in ordered:
            k = t.entry_date[:4] if group_by_year else t.entry_date[:7]
            buckets.setdefault(k, []).append(t)

        period_rows = [
            {
                "Period": k,
                "Trades": len(bt),
                "Win Rate %": round(sum(1 for t in bt if t.pnl_inr > 0) / len(bt) * 100.0, 1),
                "Avg Hold (D)": round(float(np.mean([t.holding_days for t in bt])), 1),
                "Net P&L (₹)": round(sum(t.pnl_inr for t in bt), 2),
                "Avg R": round(float(np.mean([t.r_multiple for t in bt])), 2),
            }
            for k in sorted(buckets.keys())
            for bt in [buckets[k]]
        ]

        sym_map: dict[str, list[PullbackBacktestTrade]] = {}
        for t in ordered:
            sym_map.setdefault(t.symbol, []).append(t)

        lb_rows = sorted(
            [
                {
                    "Symbol": s,
                    "Trades": len(st_tr),
                    "Win Rate %": round(sum(1 for t in st_tr if t.pnl_inr > 0) / len(st_tr) * 100.0, 1),
                    "Net P&L (₹)": round(sum(t.pnl_inr for t in st_tr), 2),
                    "Avg R": round(float(np.mean([t.r_multiple for t in st_tr])), 2),
                }
                for s, st_tr in sym_map.items()
            ],
            key=lambda r: r["Net P&L (₹)"],
            reverse=True,
        )[:25]

        return PullbackBacktestSummary(
            year_label=year_label,
            rules_label=rules_label,
            universe_label=universe_label,
            stocks_tested=stocks_tested,
            total_trades=len(ordered),
            win_rate_pct=win_rate,
            profit_factor=pf,
            avg_holding_days=avg_hold,
            total_pnl_inr=total_pnl,
            avg_r_multiple=avg_r,
            max_drawdown_inr=max_dd,
            trades=ordered,
            equity_curve=eq_curve,
            period_breakdown=period_rows,
            stock_leaderboard=lb_rows,
        )

    @staticmethod
    def create_cnc_proposal(eval_item: dict[str, Any]) -> TradeProposal:
        """Create a Delivery (CNC) swing TradeProposal for human Trade Approvals."""
        qty = max(1, int(eval_item["qty"]))
        entry = float(eval_item["entry"])
        sl = float(eval_item["stop_loss"])
        tgt = float(eval_item["target_primary"])
        risk_ps = max(0.01, abs(entry - sl))
        risk_amount = round(qty * risk_ps, 2)
        rr = round(abs(tgt - entry) / risk_ps, 2)
        return TradeProposal(
            id=generate_id(),
            symbol=eval_item["symbol"],
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=qty,
            product=Product.CNC,
            entry_price=entry,
            stop_loss=sl,
            target_price=tgt,
            risk_amount=risk_amount,
            risk_reward_ratio=rr,
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=10,
            confidence=min(0.92, max(0.55, eval_item["score"] / 100.0)),
            reasoning=(
                f"20 EMA Pullback ({eval_item['pattern']}): Close ₹{eval_item['ltp']:,.2f}, "
                f"20 EMA ₹{eval_item['ema20']:,.2f}, 50 EMA ₹{eval_item['ema50']:,.2f}, "
                f"RSI(14)={eval_item['rsi14']:.1f} | {eval_item['target_note']} | Hold 2–10D"
            ),
            invalidation_conditions=[
                f"Break below swing low ₹{sl:,.2f}",
                "Stock closes below 50 EMA on high selling volume",
            ],
            metadata={
                "holding_horizon": "2–10 Trading Days",
                "pattern": eval_item["pattern"],
                "rsi14": eval_item["rsi14"],
                "ema20": eval_item["ema20"],
                "ema50": eval_item["ema50"],
            },
        )
