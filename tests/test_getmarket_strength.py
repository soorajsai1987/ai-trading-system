"""
Unit tests for GetMarketStrengthEngine (#india implementation).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from core.models import Product, StrategySource, TradeDirection
from strategies.equity.market_strength_engine import (
    GetMarketStrengthEngine,
    WeinsteinStage,
    load_nifty500_meta,
)


def test_load_nifty500_meta_contains_500_constituents() -> None:
    """Verify full Nifty 500 constituent loader returns ~500 stocks and sectors."""
    meta = load_nifty500_meta()
    assert len(meta) >= 495
    assert "RELIANCE" in meta
    assert "SBIN" in meta
    assert "INFY" in meta
    assert len(meta["RELIANCE"]) == 2


def _make_bars(closes: list[float], volumes: list[int] | None = None) -> pd.DataFrame:
    n = len(closes)
    start = datetime(2025, 1, 1)
    vols = volumes if volumes is not None else [400_000] * n
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c * 0.998
        h = max(o, c) * 1.006
        l = min(o, c) * 0.994
        rows.append({
            "timestamp": start + timedelta(days=i),
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
            "volume": vols[i],
        })
    return pd.DataFrame(rows)


def test_getmarket_strength_analyze_market_and_scans() -> None:
    """Verify RS ranking, Weinstein Stage 2, Trend Template 8/8, Breadth, and 8 Scan Board presets."""
    n = 260
    leader_df = _make_bars(list(np.linspace(100.0, 260.0, n)), volumes=[600_000] * (n - 1) + [1_500_000])
    laggard_df = _make_bars(list(np.linspace(220.0, 120.0, n)))
    nifty_df = _make_bars(list(np.linspace(22000.0, 25000.0, n)))

    idx_hist = {
        "Nifty 50": nifty_df,
        "Nifty Bank": _make_bars(list(np.linspace(55000.0, 63000.0, n))),
        "Nifty 500": _make_bars(list(np.linspace(21000.0, 24000.0, n))),
        "Nifty Midcap 150": _make_bars(list(np.linspace(19000.0, 22700.0, n))),
        "Nifty Smallcap 250": _make_bars(list(np.linspace(16000.0, 18000.0, n))),
    }
    stk_hist = {"LEADER": leader_df, "LAGGARD": laggard_df}
    meta = {
        "LEADER": ("Leader Ind.", "Capital Goods"),
        "LAGGARD": ("Laggard Ind.", "Textiles"),
    }

    engine = GetMarketStrengthEngine()
    out = engine.analyze_market(idx_hist, stk_hist, meta_map=meta)

    assert len(out["indices"]) == 5
    assert out["breadth"].stocks_ranked == 2
    assert out["breadth"].pct_above_50dma == 50.0
    assert out["breadth"].regime_label == "Neutral"
    assert len(out["scan_board"]) == 8

    leader_row = next(r for r in out["stocks"] if r.symbol == "LEADER")
    laggard_row = next(r for r in out["stocks"] if r.symbol == "LAGGARD")
    assert leader_row.rs_rating > laggard_row.rs_rating
    assert leader_row.stage == WeinsteinStage.STAGE_2
    assert leader_row.trend_template_score == 8
    assert laggard_row.stage == WeinsteinStage.STAGE_4

    # Sectors include RRG trail points
    assert len(out["sectors"]) == 2
    assert len(out["sectors"][0].trail_points) == 10

    # Proposal sizing check
    prop = engine.build_trade_proposal(leader_row, max_risk=2500.0)
    assert prop.symbol == "LEADER"
    assert prop.direction == TradeDirection.BUY
    assert prop.product == Product.CNC
    assert prop.strategy_source == StrategySource.EQUITY_SWING
    assert prop.risk_amount <= 2500.0


def test_getmarket_strength_backtest_strategies() -> None:
    """Verify all 4 GetMarket Strength backtest strategies execute cleanly."""
    n = 280
    # Base then steady pullback/breakout wave
    wave = (
        list(np.linspace(100.0, 160.0, 170))
        + [159.0, 158.0, 157.0, 158.0, 159.0]
        + list(np.linspace(165.0, 210.0, 40))
        + [208.0, 205.0, 203.0, 206.0]
        + list(np.linspace(212.0, 250.0, 61))
    )
    vols = [400_000] * len(wave)
    vols[175] = 1_000_000
    vols[219] = 1_100_000

    stk_hist = {"TEST": _make_bars(wave, volumes=vols)}
    bench_df = _make_bars(list(np.linspace(22000.0, 25500.0, len(wave))))

    for strat in ("Trend pullback", "Breakout", "Early leader", "Momentum"):
        rep = GetMarketStrengthEngine.run_strategy_backtest(
            strat,
            stock_histories=stk_hist,
            benchmark_df=bench_df,
            cost_pct=0.5,
        )
        assert rep.strategy_name == strat
        assert len(rep.rules) >= 3
        assert 0.0 <= rep.win_rate_pct <= 100.0
