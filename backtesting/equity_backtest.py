"""
Equity swing strategy backtester.

Simulates swing trading strategies on daily historical OHLCV data.
Prevents look-ahead bias by computing signals at day T close and executing
at day T+1 open with realistic slippage, brokerage, and statutory taxes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field

from backtesting.performance import PerformanceMetrics, calculate_metrics


class BacktestResult(BaseModel):
    """Container for backtest simulation results."""

    symbol: str
    initial_capital: float = 500_000.0
    final_capital: float = 500_000.0
    total_return: float = Field(default=0.0, description="Total return percentage")
    win_rate: float = Field(default=0.0, description="Win rate percentage")
    profit_factor: float = Field(default=0.0, description="Profit factor")
    max_drawdown: float = Field(default=0.0, description="Max drawdown percentage")
    sharpe_ratio: float = Field(default=0.0, description="Annualized Sharpe ratio")
    total_trades: int = Field(default=0, description="Total closed trades")
    avg_holding_days: float = Field(default=0.0, description="Average holding duration in days")
    trades: list[dict[str, Any]] = Field(default_factory=list)
    equity_curve: list[float] = Field(default_factory=list)
    metrics: PerformanceMetrics | None = None


class EquityBacktester:
    """
    Backtester for equity swing strategies.

    Features:
      - Realistic execution: Entry at Open of day T+1 following signal at Close of T.
      - Stop loss, profit target, and trailing stop simulation with gap protection.
      - Explicit slippage (default 0.1%) on entry and exit.
      - Realistic brokerage (0.03%) and STT/taxes (~0.1%).
      - Strict prevention of look-ahead bias.
    """

    def __init__(
        self,
        slippage_pct: float = 0.001,      # 0.1%
        brokerage_pct: float = 0.0003,    # 0.03%
        taxes_pct: float = 0.001,         # 0.1% (STT, GST, stamp duty)
        enable_trailing_stop: bool = True,
        trailing_stop_atr_mult: float = 2.0,
    ) -> None:
        self.slippage_pct = slippage_pct
        self.brokerage_pct = brokerage_pct
        self.taxes_pct = taxes_pct
        self.enable_trailing_stop = enable_trailing_stop
        self.trailing_stop_atr_mult = trailing_stop_atr_mult

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to lower case and sort chronologically."""
        clean = df.copy()
        clean.columns = [str(c).strip().lower() for c in clean.columns]

        required = {"open", "high", "low", "close"}
        missing = required - set(clean.columns)
        if missing:
            raise ValueError(f"Historical dataframe missing required columns: {missing}")

        if "date" in clean.columns:
            clean["date"] = pd.to_datetime(clean["date"])
            clean = clean.sort_values("date").reset_index(drop=True)
        elif isinstance(clean.index, pd.DatetimeIndex):
            clean["date"] = clean.index
            clean = clean.reset_index(drop=True)
        else:
            clean["date"] = pd.date_range(start="2024-01-01", periods=len(clean), freq="B")

        if "volume" not in clean.columns:
            clean["volume"] = 1_000_000.0

        return clean

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators strictly using historical information.
        Indicators computed: EMA 20, EMA 50, SMA 200, RSI 14, ATR 14, Volume SMA 20.
        """
        data = df.copy()
        close = data["close"]
        high = data["high"]
        low = data["low"]

        # EMAs
        data["ema20"] = close.ewm(span=20, adjust=False).mean()
        data["ema50"] = close.ewm(span=50, adjust=False).mean()
        data["sma200"] = close.rolling(window=min(len(data), 200), min_periods=10).mean()

        # Volume SMA
        data["vol_sma20"] = data["volume"].rolling(window=20, min_periods=5).mean()

        # RSI 14
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-9)
        data["rsi14"] = 100 - (100 / (1 + rs))
        data["rsi14"] = data["rsi14"].fillna(50.0)

        # ATR 14
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        data["atr14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        data["atr14"] = data["atr14"].fillna(data["close"] * 0.02)

        return data

    def run(
        self,
        symbol: str,
        historical_df: pd.DataFrame,
        risk_per_trade: float = 2500.0,
        initial_capital: float = 500_000.0,
    ) -> BacktestResult:
        """
        Run equity swing strategy backtest.

        Args:
            symbol: Trading instrument identifier.
            historical_df: Daily OHLCV price series.
            risk_per_trade: Maximum planned risk in INR per trade.
            initial_capital: Starting account cash balance in INR.

        Returns:
            BacktestResult with trade history, equity curve, and metrics.
        """
        logger.info(
            f"Starting equity swing backtest for {symbol} with "
            f"capital=INR {initial_capital:,.2f}, risk_per_trade=INR {risk_per_trade:,.2f}"
        )

        df = self._normalize_df(historical_df)
        if len(df) < 25:
            logger.warning(f"Insufficient historical data ({len(df)} rows). Need at least 25.")
            return BacktestResult(
                symbol=symbol,
                initial_capital=initial_capital,
                final_capital=initial_capital,
                equity_curve=[initial_capital] * max(len(df), 1),
            )

        df = self._calculate_indicators(df)

        capital = float(initial_capital)
        cash = capital
        shares = 0
        entry_price = 0.0
        stop_loss = 0.0
        target_price = 0.0
        trailing_stop = 0.0
        entry_idx = 0
        entry_date: Any = None

        trades: list[dict[str, Any]] = []
        equity_curve: list[float] = []
        pending_buy = False
        planned_stop = 0.0
        planned_target = 0.0

        fee_rate = self.brokerage_pct + self.taxes_pct

        for i in range(len(df)):
            row = df.iloc[i]
            cur_open = float(row["open"])
            cur_high = float(row["high"])
            cur_low = float(row["low"])
            cur_close = float(row["close"])
            cur_date = row["date"]
            cur_atr = float(row["atr14"])

            # ── 1. Execute Pending Entry from Previous Day's Signal ──
            if pending_buy and shares == 0:
                # Apply slippage on entry (Buy higher)
                fill_price = cur_open * (1.0 + self.slippage_pct)
                risk_distance = max(fill_price - planned_stop, fill_price * 0.015)
                desired_shares = int(risk_per_trade / risk_distance) if risk_distance > 0 else 1

                # Cap position size by available cash
                max_affordable = int(cash / (fill_price * (1.0 + fee_rate)))
                shares_to_buy = min(desired_shares, max_affordable)

                if shares_to_buy > 0:
                    shares = shares_to_buy
                    entry_price = fill_price
                    stop_loss = planned_stop
                    target_price = planned_target
                    trailing_stop = stop_loss
                    entry_idx = i
                    entry_date = cur_date

                    entry_cost = shares * entry_price
                    entry_fees = entry_cost * fee_rate
                    cash -= (entry_cost + entry_fees)

                    logger.debug(
                        f"[{cur_date}] BUY {shares} {symbol} @ ₹{entry_price:.2f} "
                        f"(SL: ₹{stop_loss:.2f}, Target: ₹{target_price:.2f})"
                    )
                pending_buy = False

            # ── 2. Manage Active Position (Check Intraday Exits) ──
            if shares > 0:
                exit_price = 0.0
                exit_reason = ""

                # Check Stop Loss with Gap handling
                if cur_open <= stop_loss:
                    # Gapped below stop loss: filled at market open minus slippage
                    exit_price = cur_open * (1.0 - self.slippage_pct)
                    exit_reason = "STOP_LOSS_GAP"
                elif cur_low <= stop_loss:
                    # Stopped out intraday
                    exit_price = stop_loss * (1.0 - self.slippage_pct)
                    exit_reason = "STOP_LOSS"
                # Check Target with Gap handling
                elif cur_open >= target_price:
                    # Gapped above target
                    exit_price = cur_open * (1.0 - self.slippage_pct)
                    exit_reason = "TARGET_GAP"
                elif cur_high >= target_price:
                    # Target achieved intraday
                    exit_price = target_price * (1.0 - self.slippage_pct)
                    exit_reason = "TARGET"
                # Check Trailing Stop
                elif self.enable_trailing_stop and cur_low <= trailing_stop and trailing_stop > stop_loss:
                    exit_price = trailing_stop * (1.0 - self.slippage_pct)
                    exit_reason = "TRAILING_STOP"

                if exit_price > 0.0:
                    # Position Exit Execution
                    exit_val = shares * exit_price
                    exit_fees = exit_val * fee_rate
                    gross_pnl = (exit_price - entry_price) * shares
                    entry_fees = (shares * entry_price) * fee_rate
                    total_fees = entry_fees + exit_fees
                    net_pnl = gross_pnl - total_fees
                    pnl_pct = (net_pnl / (shares * entry_price)) * 100.0

                    cash += (exit_val - exit_fees)
                    holding_days = i - entry_idx

                    trades.append({
                        "symbol": symbol,
                        "entry_date": str(entry_date),
                        "exit_date": str(cur_date),
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(exit_price, 2),
                        "quantity": shares,
                        "pnl": round(net_pnl, 2),
                        "gross_pnl": round(gross_pnl, 2),
                        "pnl_pct": round(pnl_pct, 2),
                        "fees": round(total_fees, 2),
                        "holding_days": max(holding_days, 1),
                        "exit_reason": exit_reason,
                    })

                    logger.debug(
                        f"[{cur_date}] EXIT {shares} {symbol} @ ₹{exit_price:.2f} "
                        f"Reason: {exit_reason}, Net PnL: ₹{net_pnl:.2f} ({pnl_pct:.1f}%)"
                    )

                    shares = 0
                    entry_price = 0.0
                    stop_loss = 0.0
                    target_price = 0.0
                    trailing_stop = 0.0
                else:
                    # Position held: update trailing stop if eligible
                    if self.enable_trailing_stop:
                        # Move to breakeven if price gained > 1R
                        one_r = entry_price + (entry_price - stop_loss)
                        if cur_high >= one_r and trailing_stop < entry_price:
                            trailing_stop = entry_price

                        # Continuous ATR trailing stop as price rises
                        dynamic_trail = cur_high - (self.trailing_stop_atr_mult * cur_atr)
                        if dynamic_trail > trailing_stop:
                            trailing_stop = dynamic_trail

            # ── 3. Signal Generation at End of Day T for Day T+1 ──
            if shares == 0 and not pending_buy and i >= 20:
                ema20 = float(row["ema20"])
                ema50 = float(row["ema50"])
                rsi = float(row["rsi14"])
                vol = float(row["volume"])
                vol_sma = float(row["vol_sma20"])

                # Technical Swing Setup:
                # 1. Trend alignment: 20 EMA > 50 EMA and close > 20 EMA
                # 2. RSI momentum: healthy range (45 to 68) indicating bullish momentum without extreme overbought
                # 3. Volume confirmation: volume > average volume
                bullish_trend = (cur_close > ema20) and (ema20 >= ema50)
                momentum_ok = 45.0 <= rsi <= 68.0
                volume_confirmed = vol >= vol_sma * 0.9

                if bullish_trend and momentum_ok and volume_confirmed:
                    pending_buy = True
                    # Estimate planned stop & target based on Day T close & ATR
                    est_risk = max(cur_atr * 1.8, cur_close * 0.02)
                    planned_stop = max(cur_close - est_risk, cur_close * 0.90)
                    planned_target = cur_close + (est_risk * 2.2)  # 2.2:1 Reward:Risk

            # ── 4. Record Daily Equity ──
            current_equity = cash + (shares * cur_close)
            equity_curve.append(round(current_equity, 2))

        # Close any lingering open position at end of backtest period
        if shares > 0:
            last_row = df.iloc[-1]
            last_close = float(last_row["close"]) * (1.0 - self.slippage_pct)
            exit_val = shares * last_close
            exit_fees = exit_val * fee_rate
            gross_pnl = (last_close - entry_price) * shares
            entry_fees = (shares * entry_price) * fee_rate
            net_pnl = gross_pnl - (entry_fees + exit_fees)
            cash += (exit_val - exit_fees)
            holding_days = len(df) - 1 - entry_idx

            trades.append({
                "symbol": symbol,
                "entry_date": str(entry_date),
                "exit_date": str(last_row["date"]),
                "entry_price": round(entry_price, 2),
                "exit_price": round(last_close, 2),
                "quantity": shares,
                "pnl": round(net_pnl, 2),
                "gross_pnl": round(gross_pnl, 2),
                "pnl_pct": round((net_pnl / (shares * entry_price)) * 100.0, 2),
                "fees": round(entry_fees + exit_fees, 2),
                "holding_days": max(holding_days, 1),
                "exit_reason": "BACKTEST_END",
            })
            equity_curve[-1] = round(cash, 2)

        # ── 5. Compute Performance Metrics ──
        final_capital = equity_curve[-1] if equity_curve else initial_capital
        metrics = calculate_metrics(equity_curve, trades)

        result = BacktestResult(
            symbol=symbol,
            initial_capital=round(initial_capital, 2),
            final_capital=round(final_capital, 2),
            total_return=metrics.total_return_pct,
            win_rate=metrics.win_rate,
            profit_factor=metrics.profit_factor,
            max_drawdown=metrics.max_drawdown_pct,
            sharpe_ratio=metrics.sharpe_ratio,
            total_trades=metrics.total_trades,
            avg_holding_days=metrics.avg_holding_days,
            trades=trades,
            equity_curve=equity_curve,
            metrics=metrics,
        )

        logger.info(
            f"Backtest completed for {symbol}: Trades={result.total_trades}, "
            f"WinRate={result.win_rate}%, Return={result.total_return}%, "
            f"Sharpe={result.sharpe_ratio}, MaxDD={result.max_drawdown}%"
        )

        return result
