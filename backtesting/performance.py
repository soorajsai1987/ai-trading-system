"""
Performance metrics calculation and reporting for backtests.

Provides comprehensive, mathematically rigorous performance statistics
for trading strategies, including risk-adjusted returns, drawdown analysis,
trade distribution statistics, and benchmark comparison.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field


class PerformanceMetrics(BaseModel):
    """Complete performance statistics for a strategy backtest."""

    total_return_pct: float = Field(
        default=0.0,
        description="Total percentage return over initial capital",
    )
    cagr_pct: float = Field(
        default=0.0,
        description="Compound Annual Growth Rate in percentage",
    )
    max_drawdown_pct: float = Field(
        default=0.0,
        description="Maximum peak-to-trough decline in percentage",
    )
    sharpe_ratio: float = Field(
        default=0.0,
        description="Annualized Sharpe ratio (mean_daily_return / std_daily_return * sqrt(252))",
    )
    sortino_ratio: float = Field(
        default=0.0,
        description="Annualized Sortino ratio (mean_daily_return / downside_std * sqrt(252))",
    )
    profit_factor: float = Field(
        default=0.0,
        description="Gross profits divided by gross losses",
    )
    win_rate: float = Field(
        default=0.0,
        description="Percentage of profitable trades (0 - 100)",
    )
    expectancy: float = Field(
        default=0.0,
        description="Expected payoff per trade in currency units",
    )
    avg_win: float = Field(
        default=0.0,
        description="Average profit on winning trades (INR)",
    )
    avg_loss: float = Field(
        default=0.0,
        description="Average loss on losing trades (INR)",
    )
    max_consecutive_losses: int = Field(
        default=0,
        description="Maximum consecutive losing trades",
    )
    recovery_factor: float = Field(
        default=0.0,
        description="Net profit divided by maximum drawdown (INR)",
    )
    calmar_ratio: float = Field(
        default=0.0,
        description="CAGR divided by Maximum Drawdown percentage",
    )
    total_trades: int = Field(
        default=0,
        description="Total completed trades executed",
    )
    winning_trades: int = Field(
        default=0,
        description="Number of winning trades",
    )
    losing_trades: int = Field(
        default=0,
        description="Number of losing trades",
    )
    avg_holding_days: float = Field(
        default=0.0,
        description="Average trade holding duration in days",
    )


def calculate_metrics(
    equity_curve: list[float],
    trades: list[dict[str, Any]],
) -> PerformanceMetrics:
    """
    Calculate comprehensive performance metrics from equity curve and trade logs.

    Args:
        equity_curve: Daily portfolio equity values [E_0, E_1, ..., E_N].
        trades: List of trade dictionaries, each containing at least:
                'pnl' (float), 'holding_days' (optional int/float).

    Returns:
        PerformanceMetrics model with all metrics computed.
    """
    if not equity_curve:
        logger.warning("Empty equity curve passed to calculate_metrics.")
        return PerformanceMetrics()

    initial_capital = float(equity_curve[0])
    final_capital = float(equity_curve[-1])

    # ── Returns & Equity Curve Analysis ──
    total_return_pct = (
        ((final_capital - initial_capital) / initial_capital * 100.0)
        if initial_capital > 0
        else 0.0
    )

    eq_arr = np.array(equity_curve, dtype=np.float64)
    n_days = len(eq_arr)

    # CAGR calculation (assuming 252 trading days per year)
    if n_days > 1 and initial_capital > 0 and final_capital > 0:
        years = (n_days - 1) / 252.0
        if years > 0:
            cagr_pct = ((final_capital / initial_capital) ** (1.0 / years) - 1.0) * 100.0
        else:
            cagr_pct = total_return_pct
    else:
        cagr_pct = total_return_pct if n_days > 1 else 0.0

    # Max Drawdown calculation
    running_max = np.maximum.accumulate(eq_arr)
    drawdowns_inr = running_max - eq_arr
    # Avoid zero-division on running_max
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns_pct = np.where(running_max > 0, drawdowns_inr / running_max * 100.0, 0.0)
    max_drawdown_pct = float(np.max(drawdowns_pct)) if len(drawdowns_pct) > 0 else 0.0
    max_drawdown_inr = float(np.max(drawdowns_inr)) if len(drawdowns_inr) > 0 else 0.0

    # Daily percentage returns for Sharpe and Sortino
    if n_days > 1:
        prev_eq = eq_arr[:-1]
        valid_mask = prev_eq > 0
        daily_returns = np.zeros(n_days - 1, dtype=np.float64)
        daily_returns[valid_mask] = (eq_arr[1:][valid_mask] - prev_eq[valid_mask]) / prev_eq[valid_mask]

        mean_ret = float(np.mean(daily_returns))
        std_ret = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.0

        # Sharpe ratio = mean / std * sqrt(252)
        sharpe_ratio = (
            (mean_ret / std_ret * math.sqrt(252.0))
            if std_ret > 1e-12
            else 0.0
        )

        # Sortino ratio = mean / downside_std * sqrt(252)
        downside_returns = daily_returns[daily_returns < 0]
        if len(downside_returns) > 0:
            downside_std = float(
                np.sqrt(np.mean(downside_returns ** 2))
            )
            sortino_ratio = (
                (mean_ret / downside_std * math.sqrt(252.0))
                if downside_std > 1e-12
                else 0.0
            )
        else:
            sortino_ratio = sharpe_ratio if sharpe_ratio > 0 else 0.0
    else:
        sharpe_ratio = 0.0
        sortino_ratio = 0.0

    # Calmar ratio = CAGR % / Max Drawdown %
    calmar_ratio = (
        (cagr_pct / max_drawdown_pct)
        if max_drawdown_pct > 1e-6
        else 0.0
    )

    # ── Trade-Level Statistics ──
    total_trades = len(trades)
    pnls = [float(t.get("pnl", 0.0)) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]

    winning_trades = len(wins)
    losing_trades = len(losses)

    win_rate = (
        (winning_trades / total_trades * 100.0)
        if total_trades > 0
        else 0.0
    )

    gross_profit = float(sum(wins))
    gross_loss = float(abs(sum(losses)))

    if gross_loss > 1e-6:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = 999.0  # Zero loss, positive profit
    else:
        profit_factor = 0.0

    avg_win = (gross_profit / winning_trades) if winning_trades > 0 else 0.0
    avg_loss = (sum(losses) / losing_trades) if losing_trades > 0 else 0.0

    # Expectancy = (Win% * AvgWin) - (Loss% * |AvgLoss|)
    win_prob = win_rate / 100.0
    loss_prob = (losing_trades / total_trades) if total_trades > 0 else 0.0
    expectancy = (win_prob * avg_win) - (loss_prob * abs(avg_loss))

    # Max consecutive losses
    max_consec_losses = 0
    current_consec_losses = 0
    for p in pnls:
        if p < 0:
            current_consec_losses += 1
            if current_consec_losses > max_consec_losses:
                max_consec_losses = current_consec_losses
        else:
            current_consec_losses = 0

    # Recovery factor = Net Profit / Max Drawdown (INR)
    net_pnl = final_capital - initial_capital
    if max_drawdown_inr > 1e-6:
        recovery_factor = net_pnl / max_drawdown_inr
    elif net_pnl > 0:
        recovery_factor = 999.0
    else:
        recovery_factor = 0.0

    # Average holding duration
    holding_days_list = [
        float(t["holding_days"])
        for t in trades
        if "holding_days" in t and t["holding_days"] is not None
    ]
    avg_holding_days = (
        (sum(holding_days_list) / len(holding_days_list))
        if holding_days_list
        else 0.0
    )

    return PerformanceMetrics(
        total_return_pct=round(total_return_pct, 2),
        cagr_pct=round(cagr_pct, 2),
        max_drawdown_pct=round(max_drawdown_pct, 2),
        sharpe_ratio=round(sharpe_ratio, 2),
        sortino_ratio=round(sortino_ratio, 2),
        profit_factor=round(profit_factor, 2),
        win_rate=round(win_rate, 2),
        expectancy=round(expectancy, 2),
        avg_win=round(avg_win, 2),
        avg_loss=round(avg_loss, 2),
        max_consecutive_losses=max_consec_losses,
        recovery_factor=round(recovery_factor, 2),
        calmar_ratio=round(calmar_ratio, 2),
        total_trades=total_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        avg_holding_days=round(avg_holding_days, 1),
    )


def compare_with_benchmark(
    equity_curve: list[float],
    benchmark_curve: list[float],
) -> dict[str, float]:
    """
    Compare strategy equity curve against a benchmark equity/index curve.

    Calculates:
      - Beta (systematic risk sensitivity)
      - Alpha (annualized excess return over beta-adjusted benchmark)
      - Information Ratio (excess return per unit of tracking error)

    Args:
        equity_curve: Daily strategy portfolio values.
        benchmark_curve: Daily benchmark values matching the strategy dates.

    Returns:
        dict containing 'alpha', 'beta', and 'information_ratio'.
    """
    min_len = min(len(equity_curve), len(benchmark_curve))
    if min_len < 3:
        logger.warning("Insufficient data points for benchmark comparison (<3).")
        return {"alpha": 0.0, "beta": 1.0, "information_ratio": 0.0}

    s_arr = np.array(equity_curve[:min_len], dtype=np.float64)
    b_arr = np.array(benchmark_curve[:min_len], dtype=np.float64)

    s_ret = (s_arr[1:] - s_arr[:-1]) / np.where(s_arr[:-1] > 0, s_arr[:-1], 1.0)
    b_ret = (b_arr[1:] - b_arr[:-1]) / np.where(b_arr[:-1] > 0, b_arr[:-1], 1.0)

    var_b = float(np.var(b_ret, ddof=1))
    if var_b < 1e-12:
        logger.warning("Benchmark has zero or near-zero variance.")
        return {"alpha": 0.0, "beta": 1.0, "information_ratio": 0.0}

    cov_sb = float(np.cov(s_ret, b_ret)[0, 1])
    beta = cov_sb / var_b

    # Annualized Alpha = (Mean(R_s) - Beta * Mean(R_b)) * 252 * 100
    mean_s = float(np.mean(s_ret))
    mean_b = float(np.mean(b_ret))
    annual_alpha = (mean_s - (beta * mean_b)) * 252.0 * 100.0

    # Tracking error & Information Ratio
    active_ret = s_ret - b_ret
    tracking_error = float(np.std(active_ret, ddof=1)) * math.sqrt(252.0)
    mean_excess_annual = float(np.mean(active_ret)) * 252.0

    if tracking_error > 1e-12:
        information_ratio = mean_excess_annual / tracking_error
    else:
        information_ratio = 0.0

    return {
        "alpha": round(annual_alpha, 2),
        "beta": round(beta, 2),
        "information_ratio": round(information_ratio, 2),
    }


def generate_performance_report(metrics: PerformanceMetrics) -> str:
    """
    Generate an ASCII-formatted comprehensive performance report.

    Args:
        metrics: The computed PerformanceMetrics.

    Returns:
        Formatted multi-line string report.
    """
    lines = [
        "═" * 58,
        "             STRATEGY PERFORMANCE REPORT",
        "═" * 58,
        "  RETURNS & GROWTH",
        f"    Total Return:              {metrics.total_return_pct:>8.2f} %",
        f"    CAGR:                      {metrics.cagr_pct:>8.2f} %",
        f"    Calmar Ratio:              {metrics.calmar_ratio:>8.2f}",
        "─" * 58,
        "  RISK & DRAWDOWN",
        f"    Max Drawdown:              {metrics.max_drawdown_pct:>8.2f} %",
        f"    Sharpe Ratio:              {metrics.sharpe_ratio:>8.2f}",
        f"    Sortino Ratio:             {metrics.sortino_ratio:>8.2f}",
        f"    Recovery Factor:           {metrics.recovery_factor:>8.2f}",
        "─" * 58,
        "  TRADE EXECUTION METRICS",
        f"    Total Trades:              {metrics.total_trades:>8d}",
        f"    Winning Trades:            {metrics.winning_trades:>8d}  ({metrics.win_rate:.1f}%)",
        f"    Losing Trades:             {metrics.losing_trades:>8d}",
        f"    Profit Factor:             {metrics.profit_factor:>8.2f}",
        f"    Average Win:             ₹ {metrics.avg_win:>8.2f}",
        f"    Average Loss:            ₹ {metrics.avg_loss:>8.2f}",
        f"    Expectancy (per trade):  ₹ {metrics.expectancy:>8.2f}",
        f"    Max Consecutive Losses:    {metrics.max_consecutive_losses:>8d}",
        f"    Avg Holding Duration:      {metrics.avg_holding_days:>8.1f} days",
        "═" * 58,
    ]
    return "\n".join(lines)
