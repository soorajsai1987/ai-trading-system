"""
Shared pytest fixtures for the AI Trading Intelligence System unit test suite.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from config.risk_config import RiskPolicy, get_risk_policy
from core.models import (
    Exchange,
    IronCondorSetup,
    OptionType,
    OptionsLeg,
    PortfolioSnapshot,
    Position,
    StrategySource,
    TradeDirection,
    TradeProposal,
)


@pytest.fixture
def sample_trade_proposal() -> TradeProposal:
    """
    Standard equity trade proposal fixture.
    RELIANCE BUY @ 2800, stop 2720, target 2960, qty 31 (Risk: ₹2,480 <= ₹2,500).
    """
    return TradeProposal(
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        entry_price=2800.0,
        stop_loss=2720.0,
        target_price=2960.0,
        quantity=31,
        risk_amount=2480.0,  # (2800 - 2720) * 31 = 2480
        risk_reward_ratio=2.0,  # (2960 - 2800) / (2800 - 2720) = 160 / 80 = 2.0
        confidence=0.85,
        reasoning="Bullish continuation breakout above 20-day EMA with expanding volume",
        strategy_source=StrategySource.EQUITY_SWING,
        holding_period_days=5,
        proposed_at=datetime.now(),
        expires_at=datetime.now() + timedelta(minutes=5),
    )


@pytest.fixture
def sample_portfolio_empty() -> PortfolioSnapshot:
    """Empty portfolio with ₹500,000 initial cash and zero open positions."""
    return PortfolioSnapshot(
        total_capital=500_000.0,
        deployed_capital=0.0,
        available_capital=500_000.0,
        equity_deployed=0.0,
        options_margin_used=0.0,
        unrealized_pnl=0.0,
        realized_pnl_today=0.0,
        realized_pnl_month=0.0,
        positions=[],
        open_risk=0.0,
        timestamp=datetime.now(),
    )


@pytest.fixture
def sample_portfolio_with_positions() -> PortfolioSnapshot:
    """
    Portfolio with two active equity swing positions:
      - INFY: 50 shares @ ₹1,500, SL ₹1,450 (Risk: ₹2,500, Deployed: ₹75,000)
      - TCS: 20 shares @ ₹3,500, SL ₹3,400 (Risk: ₹2,000, Deployed: ₹70,000)
    Total Deployed: ₹145,000, Open Risk: ₹4,500.
    """
    p1 = Position(
        symbol="INFY",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=50,
        entry_price=1500.0,
        current_price=1520.0,
        stop_loss=1450.0,
        target_price=1600.0,
        strategy_source=StrategySource.EQUITY_SWING,
        opened_at=datetime.now() - timedelta(days=2),
    )
    p2 = Position(
        symbol="TCS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=20,
        entry_price=3500.0,
        current_price=3550.0,
        stop_loss=3400.0,
        target_price=3700.0,
        strategy_source=StrategySource.EQUITY_SWING,
        opened_at=datetime.now() - timedelta(days=1),
    )
    return PortfolioSnapshot(
        total_capital=500_000.0,
        deployed_capital=145_000.0,
        available_capital=355_000.0,
        equity_deployed=145_000.0,
        options_margin_used=0.0,
        unrealized_pnl=2000.0,  # 50*20 + 20*50 = 1000 + 1000
        realized_pnl_today=0.0,
        realized_pnl_month=0.0,
        positions=[p1, p2],
        open_risk=4500.0,
        timestamp=datetime.now(),
    )


@pytest.fixture
def sample_risk_policy() -> RiskPolicy:
    """Standard system risk policy loaded from default settings."""
    return get_risk_policy()


@pytest.fixture
def sample_market_data() -> pd.DataFrame:
    """100 trading days of realistic synthetic OHLCV data."""
    np.random.seed(42)
    dates = pd.date_range(end=datetime.now().date(), periods=100, freq="B")
    base_price = 2500.0
    returns = np.random.normal(0.0008, 0.015, 100)
    close_prices = base_price * np.exp(np.cumsum(returns))

    high_prices = close_prices * (1 + np.abs(np.random.normal(0.005, 0.004, 100)))
    low_prices = close_prices * (1 - np.abs(np.random.normal(0.005, 0.004, 100)))
    open_prices = low_prices + (high_prices - low_prices) * np.random.uniform(0.2, 0.8, 100)
    volumes = np.random.randint(500_000, 3_000_000, 100)

    df = pd.DataFrame({
        "date": dates,
        "open": np.round(open_prices, 2),
        "high": np.round(high_prices, 2),
        "low": np.round(low_prices, 2),
        "close": np.round(close_prices, 2),
        "volume": volumes,
    })
    return df


@pytest.fixture
def sample_options_proposal() -> TradeProposal:
    """
    Standard NIFTY Options Iron Condor trade proposal fixture:
      - Short 24200 CE / Long 24400 CE
      - Short 23800 PE / Long 23600 PE
      - Net Credit: ₹1,650, Max Loss: ₹3,350 per lot
    """
    short_call = OptionsLeg(
        strike=24200.0,
        option_type=OptionType.CE,
        direction=TradeDirection.SELL,
        quantity=25,
        premium=75.0,
        delta=-0.25,
    )
    long_call = OptionsLeg(
        strike=24400.0,
        option_type=OptionType.CE,
        direction=TradeDirection.BUY,
        quantity=25,
        premium=25.0,
        delta=0.10,
    )
    short_put = OptionsLeg(
        strike=23800.0,
        option_type=OptionType.PE,
        direction=TradeDirection.SELL,
        quantity=25,
        premium=70.0,
        delta=0.25,
    )
    long_put = OptionsLeg(
        strike=23600.0,
        option_type=OptionType.PE,
        direction=TradeDirection.BUY,
        quantity=25,
        premium=22.0,
        delta=-0.10,
    )

    iron_condor = IronCondorSetup(
        short_call=short_call,
        long_call=long_call,
        short_put=short_put,
        long_put=long_put,
        net_credit=2450.0,  # (75 - 25 + 70 - 22) * 25 = 98 * 25 = 2450
        max_profit=2450.0,
        max_loss=2550.0,    # (200 - 98) * 25 = 2550
        upper_breakeven=24298.0,
        lower_breakeven=23702.0,
        probability_of_profit=0.68,
        days_to_expiry=7,
        lot_size=25,
    )

    return TradeProposal(
        symbol="NIFTY",
        exchange=Exchange.NFO,
        direction=TradeDirection.BUY,
        entry_price=24000.0,
        stop_loss=23700.0,
        target_price=24300.0,
        quantity=25,
        risk_amount=2450.0,
        risk_reward_ratio=0.96,
        confidence=0.75,
        reasoning="NIFTY range-bound in 23800-24200 zone with VIX at 16.5; IV suitable for premium collection",
        strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
        holding_period_days=5,
        proposed_at=datetime.now(),
        expires_at=datetime.now() + timedelta(minutes=5),
        options_legs=[short_call, long_call, short_put, long_put],
        iron_condor=iron_condor,
        metadata={"margin_required": 75_000.0},
    )
