"""
Options strategy backtester for NIFTY Index.

Simulates delta-neutral Iron Condor strategy performance over historical
NIFTY 50 and India VIX regimes. Models options entry criteria, theta decay,
delta shifts, 50% profit target booking, stop losses, and expiry settlement.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from backtesting.equity_backtest import BacktestResult
from backtesting.performance import calculate_metrics


class OptionsBacktester:
    """
    Backtester for NIFTY Options Strategies (Iron Condor focus).

    Rules:
      - Entry: VIX between 15.0 and 25.0 during range-bound regimes.
      - Structure: 4-leg Iron Condor with wings sized to planned risk.
      - Exits:
          1. 50% of maximum profit booked early.
          2. Max loss breached (stop loss).
          3. Expiration payoff settlement.
      - Tracks winning/losing trades, equity curve, and risk metrics.
    """

    def __init__(
        self,
        target_profit_pct: float = 0.50,    # Book profit at 50% max gain
        stop_loss_mult: float = 1.0,        # Stop out when loss reaches max_risk
        lot_size: int = 25,                 # NIFTY lot size
        dte_target: int = 7,                # Target ~7 trading days per weekly expiry
        slippage_per_lot: float = 40.0,     # Slippage + transaction fees in INR per lot
    ) -> None:
        self.target_profit_pct = target_profit_pct
        self.stop_loss_mult = stop_loss_mult
        self.lot_size = lot_size
        self.dte_target = dte_target
        self.slippage_per_lot = slippage_per_lot

    def _prepare_data(
        self,
        nifty_df: pd.DataFrame,
        vix_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge NIFTY price series with India VIX series on date."""
        nifty = nifty_df.copy()
        nifty.columns = [str(c).strip().lower() for c in nifty.columns]
        vix = vix_df.copy()
        vix.columns = [str(c).strip().lower() for c in vix.columns]

        # Ensure date column
        for df, name in [(nifty, "nifty"), (vix, "vix")]:
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.date
            elif isinstance(df.index, pd.DatetimeIndex):
                df["date"] = df.index.date
            else:
                df["date"] = pd.date_range("2024-01-01", periods=len(df), freq="B").date

        nifty_sub = nifty[["date", "close", "high", "low", "open"]].rename(
            columns={"close": "nifty_close", "high": "nifty_high", "low": "nifty_low", "open": "nifty_open"}
        )
        vix_sub = vix[["date", "close"]].rename(columns={"close": "vix_close"})

        merged = pd.merge(nifty_sub, vix_sub, on="date", how="inner").sort_values("date").reset_index(drop=True)
        if len(merged) == 0:
            raise ValueError("Merged NIFTY and VIX datasets produced zero overlapping trading days.")

        # Range-bound indicator: 20-day rate of change & 20-day SMA distance
        merged["nifty_sma20"] = merged["nifty_close"].rolling(20, min_periods=5).mean()
        merged["roc20"] = merged["nifty_close"].pct_change(20).fillna(0.0)

        return merged

    def run(
        self,
        nifty_df: pd.DataFrame,
        vix_df: pd.DataFrame,
        risk_per_trade: float = 2500.0,
        initial_capital: float = 500_000.0,
    ) -> BacktestResult:
        """
        Run Iron Condor options backtest.

        Args:
            nifty_df: NIFTY 50 OHLCV daily data.
            vix_df: India VIX daily data.
            risk_per_trade: Maximum loss cap per trade in INR.
            initial_capital: Starting capital in INR.

        Returns:
            BacktestResult summarizing options performance.
        """
        logger.info(
            f"Running Options Iron Condor backtest: Capital=₹{initial_capital:,.2f}, "
            f"RiskPerTrade=₹{risk_per_trade:,.2f}"
        )

        df = self._prepare_data(nifty_df, vix_df)
        if len(df) < 20:
            logger.warning(f"Insufficient data for options backtest ({len(df)} rows).")
            return BacktestResult(
                symbol="NIFTY_OPTIONS",
                initial_capital=initial_capital,
                final_capital=initial_capital,
                equity_curve=[initial_capital] * max(len(df), 1),
            )

        cash = float(initial_capital)
        trades: list[dict[str, Any]] = []
        equity_curve: list[float] = []

        # Position tracking state
        in_trade = False
        entry_idx = 0
        entry_date: Any = None
        entry_spot = 0.0
        short_put = 0.0
        long_put = 0.0
        short_call = 0.0
        long_call = 0.0
        net_credit_pts = 0.0
        wing_width_pts = 0.0
        max_profit = 0.0
        max_loss = 0.0
        num_lots = 1
        initial_dte = self.dte_target
        days_held = 0

        for i in range(len(df)):
            row = df.iloc[i]
            cur_date = row["date"]
            cur_close = float(row["nifty_close"])
            cur_vix = float(row["vix_close"])
            roc = float(row["roc20"])

            # ── 1. Evaluate Open Position Exits ──
            if in_trade:
                days_held += 1
                remaining_dte = max(0, initial_dte - days_held)

                # Theoretical option price / P&L estimation using theta decay & price drift
                # Theta decay factor: non-linear decay towards 0
                time_decay_factor = 1.0 - math.sqrt(remaining_dte / initial_dte) if initial_dte > 0 else 1.0
                unrealized_profit_from_decay = max_profit * time_decay_factor

                # Intrinsic threat from price movement outside short strikes
                loss_penalty = 0.0
                if cur_close > short_call:
                    overshoot = cur_close - short_call
                    loss_penalty = min(overshoot, wing_width_pts - net_credit_pts) * self.lot_size * num_lots
                elif cur_close < short_put:
                    undershoot = short_put - cur_close
                    loss_penalty = min(undershoot, wing_width_pts - net_credit_pts) * self.lot_size * num_lots

                current_pnl = unrealized_profit_from_decay - loss_penalty

                # Check Exit Criteria
                exit_trade = False
                exit_reason = ""
                final_pnl = 0.0

                # A. 50% Profit Booking
                if current_pnl >= (self.target_profit_pct * max_profit):
                    exit_trade = True
                    exit_reason = "50%_PROFIT_BOOKED"
                    final_pnl = self.target_profit_pct * max_profit - (self.slippage_per_lot * num_lots)

                # B. Stop Loss / Max Loss Hit
                elif current_pnl <= -abs(max_loss * self.stop_loss_mult):
                    exit_trade = True
                    exit_reason = "MAX_LOSS_STOP"
                    final_pnl = -abs(max_loss) - (self.slippage_per_lot * num_lots)

                # C. Expiry Reached (DTE = 0)
                elif remaining_dte <= 0:
                    exit_trade = True
                    exit_reason = "EXPIRY_SETTLEMENT"
                    # Expiry payoff calculation
                    if short_put <= cur_close <= short_call:
                        # Full credit retained
                        final_pnl = max_profit - (self.slippage_per_lot * num_lots)
                    elif cur_close > short_call:
                        loss_pts = min(cur_close - short_call, wing_width_pts) - net_credit_pts
                        final_pnl = -loss_pts * self.lot_size * num_lots - (self.slippage_per_lot * num_lots)
                    else:
                        loss_pts = min(short_put - cur_close, wing_width_pts) - net_credit_pts
                        final_pnl = -loss_pts * self.lot_size * num_lots - (self.slippage_per_lot * num_lots)

                if exit_trade:
                    cash += final_pnl
                    pnl_pct = (final_pnl / max_loss) * 100.0 if max_loss > 0 else 0.0

                    trades.append({
                        "symbol": "NIFTY_IRON_CONDOR",
                        "entry_date": str(entry_date),
                        "exit_date": str(cur_date),
                        "entry_spot": round(entry_spot, 2),
                        "exit_spot": round(cur_close, 2),
                        "short_put": round(short_put, 2),
                        "long_put": round(long_put, 2),
                        "short_call": round(short_call, 2),
                        "long_call": round(long_call, 2),
                        "lots": num_lots,
                        "pnl": round(final_pnl, 2),
                        "pnl_pct": round(pnl_pct, 2),
                        "holding_days": days_held,
                        "exit_reason": exit_reason,
                    })

                    logger.debug(
                        f"[{cur_date}] IC EXIT: {exit_reason} Net PnL: ₹{final_pnl:.2f} "
                        f"NIFTY: {cur_close:.1f} (Wings: {short_put}-{short_call})"
                    )

                    in_trade = False
                    entry_spot = 0.0
                    days_held = 0

            # ── 2. Evaluate New Trade Entry ──
            if not in_trade and i >= 15:
                # Criteria:
                # 1. Volatility regime: VIX between 15 and 25
                # 2. Market regime: Range-bound (|20-day return| < 3.5%)
                vix_in_sweet_spot = 15.0 <= cur_vix <= 25.0
                is_range_bound = abs(roc) <= 0.035

                if vix_in_sweet_spot and is_range_bound:
                    in_trade = True
                    entry_idx = i
                    entry_date = cur_date
                    entry_spot = cur_close
                    initial_dte = self.dte_target
                    days_held = 0

                    # Calculate expected move = Spot * (VIX / 100) * sqrt(DTE / 365)
                    expected_move = entry_spot * (cur_vix / 100.0) * math.sqrt(initial_dte / 365.0)

                    # Round strikes to nearest 50
                    strike_step = 50.0
                    short_call = round((entry_spot + (expected_move * 1.05)) / strike_step) * strike_step
                    short_put = round((entry_spot - (expected_move * 1.05)) / strike_step) * strike_step

                    # Wing width sized to match planned risk per trade
                    # Standard wing width ~150 to 200 points
                    wing_width_pts = 150.0
                    long_call = short_call + wing_width_pts
                    long_put = short_put - wing_width_pts

                    # Net credit received ~ 33% of wing width
                    net_credit_pts = wing_width_pts * 0.33
                    max_profit_per_lot = net_credit_pts * self.lot_size
                    max_loss_per_lot = (wing_width_pts - net_credit_pts) * self.lot_size

                    # Size lots based on risk_per_trade
                    num_lots = max(1, int(risk_per_trade / max_loss_per_lot))
                    max_profit = max_profit_per_lot * num_lots
                    max_loss = max_loss_per_lot * num_lots

                    # Deduct entry execution costs
                    cash -= (self.slippage_per_lot * num_lots)

                    logger.debug(
                        f"[{cur_date}] IC ENTRY: Spot={entry_spot:.1f}, VIX={cur_vix:.1f}, "
                        f"Strikes: [{long_put}/{short_put} - {short_call}/{long_call}], "
                        f"MaxProfit=₹{max_profit:.2f}, MaxLoss=₹{max_loss:.2f}"
                    )

            # ── 3. Record Daily Equity ──
            equity_curve.append(round(cash, 2))

        # Close position if still open at end of period
        if in_trade:
            last_row = df.iloc[-1]
            last_close = float(last_row["nifty_close"])
            if short_put <= last_close <= short_call:
                final_pnl = max_profit * 0.50
            else:
                final_pnl = -max_loss * 0.50

            cash += final_pnl
            trades.append({
                "symbol": "NIFTY_IRON_CONDOR",
                "entry_date": str(entry_date),
                "exit_date": str(last_row["date"]),
                "entry_spot": round(entry_spot, 2),
                "exit_spot": round(last_close, 2),
                "short_put": round(short_put, 2),
                "long_put": round(long_put, 2),
                "short_call": round(short_call, 2),
                "long_call": round(long_call, 2),
                "lots": num_lots,
                "pnl": round(final_pnl, 2),
                "pnl_pct": round((final_pnl / max_loss) * 100.0 if max_loss > 0 else 0.0, 2),
                "holding_days": days_held,
                "exit_reason": "BACKTEST_END",
            })
            equity_curve[-1] = round(cash, 2)

        # Performance summary
        metrics = calculate_metrics(equity_curve, trades)

        result = BacktestResult(
            symbol="NIFTY_OPTIONS_IC",
            initial_capital=round(initial_capital, 2),
            final_capital=round(equity_curve[-1] if equity_curve else initial_capital, 2),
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
            f"Options IC Backtest complete: Trades={result.total_trades}, "
            f"WinRate={result.win_rate}%, Return={result.total_return}%, "
            f"Sharpe={result.sharpe_ratio}"
        )

        return result
