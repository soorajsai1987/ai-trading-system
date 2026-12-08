"""
Unit tests for BananaPatterns-inspired PatternScanner, Market Breadth,
Sector Rotation (RRG), Historical Backtester, and Approval Proposal generation.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from core.models import Product, StrategySource, TradeDirection
from strategies.equity.pattern_scanner import (
    PatternPreset,
    PatternScanner,
    QuadrantState,
    SetupStage,
    load_pattern_nifty500_sectors,
)


def _make_daily_df(
    closes: list[float],
    volumes: list[int] | None = None,
    high_pad: float = 1.005,
    low_pad: float = 0.995,
    highs_override: dict[int, float] | None = None,
) -> pd.DataFrame:
    n = len(closes)
    start = datetime(2025, 1, 1)
    vols = volumes if volumes is not None else [500_000] * n
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c * 0.998
        h = max(o, c) * high_pad
        if highs_override and i in highs_override:
            h = highs_override[i]
        l = min(o, c) * low_pad
        rows.append({
            "timestamp": start + timedelta(days=i),
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
            "volume": vols[i],
        })
    return pd.DataFrame(rows)


def test_vcp_forming_and_fresh_breakout_stages() -> None:
    """Verify Forming, Fresh Breakout, and Squat flags on VCP-style bases."""
    # Strong prior uptrend followed by tight 40-day base under pivot ~210
    uptrend = list(np.linspace(100.0, 200.0, 120))
    base_first_half = [200.0 + (4.0 if i % 2 == 0 else -4.0) for i in range(20)]
    base_second_half = [201.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(20)]
    vols = [600_000] * 120 + [700_000] * 20 + [350_000] * 20

    # Forming with squat on last bar (high pokes above pivot, close falls below)
    forming_closes = uptrend + base_first_half + base_second_half
    forming_df = _make_daily_df(
        forming_closes,
        volumes=vols,
        highs_override={len(forming_closes) - 1: 215.0},
    )

    scanner = PatternScanner()
    bench_df = _make_daily_df(list(np.linspace(100.0, 115.0, len(forming_closes))))

    res_forming = scanner.scan_universe(
        {"LEADER": forming_df, "LAGGARD": bench_df},
        benchmark_df=bench_df,
    )
    leader = next(r for r in res_forming if r.symbol == "LEADER")
    assert leader.stage == SetupStage.FORMING
    assert leader.squat_flag is True
    assert leader.atr_contraction_ratio < 0.9
    assert leader.volume_dry_up_ratio < 0.9
    assert PatternPreset.VCP in leader.preset_matches

    # Fresh Breakout: add 2 bars breaking cleanly above pivot on heavy volume
    bo_closes = forming_closes + [216.0, 220.0]
    bo_vols = vols + [1_400_000, 1_100_000]
    bo_df = _make_daily_df(bo_closes, volumes=bo_vols)
    bench_bo = _make_daily_df(list(np.linspace(100.0, 115.0, len(bo_closes))))

    res_bo = scanner.scan_universe({"LEADER": bo_df, "LAGGARD": bench_bo}, benchmark_df=bench_bo)
    leader_bo = next(r for r in res_bo if r.symbol == "LEADER")
    assert leader_bo.stage == SetupStage.FRESH_BREAKOUT
    assert leader_bo.now_vs_pivot_pct > 0
    assert leader_bo.breakout_rel_vol >= 2.0


def test_climbing_and_played_out_stages() -> None:
    """Verify Climbing (>5 bars post-breakout) and Played Out (>28% extended) stages."""
    uptrend = list(np.linspace(100.0, 150.0, 80))
    base = [150.0 + (2.0 if i % 2 == 0 else -2.0) for i in range(40)]
    climbing_leg = list(np.linspace(156.0, 175.0, 12))  # ~12 sessions post-breakout, +14% above pivot

    climb_df = _make_daily_df(uptrend + base + climbing_leg)
    bench_df = _make_daily_df(list(np.linspace(100.0, 110.0, len(climb_df))))
    scanner = PatternScanner(played_out_extension_pct=28.0)

    res_climb = scanner.scan_universe({"CLIMBER": climb_df}, benchmark_df=bench_df)[0]
    assert res_climb.stage == SetupStage.CLIMBING

    # Now extend +40% past pivot -> Played Out
    extended_leg = list(np.linspace(156.0, 230.0, 15))
    ext_df = _make_daily_df(uptrend + base + extended_leg)
    bench_ext = _make_daily_df(list(np.linspace(100.0, 110.0, len(ext_df))))
    res_ext = scanner.scan_universe({"EXTENDED": ext_df}, benchmark_df=bench_ext)[0]
    assert res_ext.stage == SetupStage.PLAYED_OUT


def test_market_breadth_and_sector_rotation_rrg() -> None:
    """Verify MarketBreadthSnapshot and SectorRotationPoint RRG coordinates."""
    scanner = PatternScanner()
    up_df = _make_daily_df(list(np.linspace(100.0, 160.0, 150)))
    down_df = _make_daily_df(list(np.linspace(160.0, 100.0, 150)))
    bench_df = _make_daily_df(list(np.linspace(100.0, 120.0, 150)))

    scan_res = scanner.scan_universe({"UP": up_df, "DOWN": down_df}, benchmark_df=bench_df)
    breadth = scanner.compute_market_breadth(scan_res)
    assert breadth.universe_size == 2
    assert breadth.pct_above_50ma == 50.0
    assert breadth.advances == 1
    assert breadth.declines == 1

    sector_map = {
        "NIFTY IT": up_df,
        "NIFTY FMCG": down_df,
    }
    rot = scanner.compute_sector_rotation(sector_map, benchmark_df=bench_df)
    assert len(rot) == 2
    it_pt = next(p for p in rot if p.sector_name == "IT Services")
    fmcg_pt = next(p for p in rot if p.sector_name == "FMCG")
    assert it_pt.rs_ratio > 100.0
    assert fmcg_pt.rs_ratio < 100.0
    assert fmcg_pt.quadrant in (QuadrantState.LAGGING, QuadrantState.BUILDING)

    hist_breadth = scanner.compute_historical_breadth({"UP": up_df, "DOWN": down_df}, lookback_days=30)
    assert not hist_breadth.empty
    assert list(hist_breadth.columns) == ["date", "pct_above_50ma", "pct_above_200ma"]
    assert float(hist_breadth["pct_above_50ma"].iloc[-1]) == 50.0


def test_pattern_backtester_and_proposal_generation() -> None:
    """Verify historical breakout backtest execution and CNC risk-sized proposal."""
    # Construct series with two clear breakout waves
    closes = (
        list(np.linspace(100.0, 120.0, 50))
        + [120.0] * 15
        + list(np.linspace(125.0, 155.0, 20))
        + [154.0] * 15
        + list(np.linspace(158.0, 185.0, 20))
    )
    vols = [400_000] * len(closes)
    vols[65] = 900_000
    vols[100] = 950_000

    df = _make_daily_df(closes, volumes=vols)
    scanner = PatternScanner(max_risk_per_trade=2500.0)
    summary = scanner.backtest_pattern_breakouts({"TEST": df}, target_symbol="TEST", min_rel_vol=1.2)
    assert summary.total_trades >= 1
    assert 0.0 <= summary.win_rate_pct <= 100.0
    assert len(summary.equity_curve) == summary.total_trades + 1

    scan_res = scanner.scan_universe({"TEST": df})[0]
    assert scan_res.last_open > 0
    assert scan_res.base_start_date != ""
    assert scan_res.base_end_date != ""
    prop = scanner.generate_pattern_proposal(scan_res)
    assert prop.symbol == "TEST"
    assert prop.direction == TradeDirection.BUY
    assert prop.product == Product.CNC
    assert prop.strategy_source == StrategySource.EQUITY_SWING
    assert prop.risk_amount <= 2500.0
    assert prop.quantity >= 1


def test_load_pattern_nifty500_sectors_full_universe() -> None:
    """Verify Banana Pattern loader covers full Nifty 500 constituents."""
    sectors = load_pattern_nifty500_sectors()
    assert len(sectors) >= 495
    assert "RELIANCE" in sectors
    assert "HAL" in sectors
    assert "CUPID" in sectors or "LAURUSLABS" in sectors
