"""
Equity swing trade generator for the AI Trading Intelligence System.

Combines fundamental quality screening with technical indicator confirmation
and strict risk-managed position sizing to generate actionable TradeProposals.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any
import pandas as pd
from loguru import logger

from config.risk_config import RiskPolicy, get_risk_policy
from core.models import (
    Exchange,
    MarketRegime,
    MarketTrend,
    StockFundamentals,
    StrategySource,
    TradeDirection,
    TradeProposal,
    generate_id,
)
from strategies.equity.stock_screener import StockScreener
from strategies.equity.technical_signals import TechnicalAnalyzer

# Safe imports for data layer
try:
    from data.historical_data import HistoricalDataManager
except ImportError:
    HistoricalDataManager = None  # type: ignore[assignment, misc]

try:
    from data.market_data import MarketDataManager
except ImportError:
    MarketDataManager = None  # type: ignore[assignment, misc]


class SwingStrategy:
    """
    Swing trading strategy engine for NSE equities.

    Generates human-approvable TradeProposals only when:
    1. Stock passes fundamental quality filters (or has a high fundamental score).
    2. Technical setup exhibits rising moving averages, volume accumulation, and momentum.
    3. Combined score exceeds the 70/100 threshold.
    4. Market regime does not forbid equity swing buying.
    5. A disciplined stop-loss and 2:1+ reward-to-risk ratio are established.
    """

    def __init__(
        self,
        risk_policy: RiskPolicy | None = None,
        technical_analyzer: TechnicalAnalyzer | None = None,
        stock_screener: StockScreener | None = None,
        min_combined_score: float = 70.0,
        fundamental_weight: float = 0.40,
        technical_weight: float = 0.60,
    ) -> None:
        """Initialize swing strategy with risk policies and analyzers."""
        self.risk_policy = risk_policy or get_risk_policy()
        self.technical_analyzer = technical_analyzer or TechnicalAnalyzer()
        self.stock_screener = stock_screener or StockScreener()
        self.min_combined_score = min_combined_score
        self.fundamental_weight = fundamental_weight
        self.technical_weight = technical_weight

        logger.info(
            f"SwingStrategy initialized: MinScore={self.min_combined_score}, "
            f"MaxRiskPerTrade=INR {self.risk_policy.max_risk_per_trade}"
        )

    def generate_proposals(
        self,
        screened_stocks: list[StockFundamentals],
        market_regime: MarketRegime,
        historical_data: dict[str, pd.DataFrame] | None = None,
        nifty_df: pd.DataFrame | None = None,
    ) -> list[TradeProposal]:
        """
        Generate trade proposals for screened stocks passing technical & risk criteria.

        Args:
            screened_stocks: List of fundamentally screened stocks.
            market_regime: Current market environment assessment.
            historical_data: Optional pre-loaded mapping of symbol -> OHLCV DataFrame.
                             If not provided, attempts to load via data layer.
            nifty_df: Optional benchmark OHLCV DataFrame for relative strength.

        Returns:
            List of generated TradeProposal objects ready for risk engine and human approval.
        """
        proposals: list[TradeProposal] = []

        if not screened_stocks:
            logger.info("No screened stocks provided to SwingStrategy")
            return proposals

        # Market regime filter: in strong downtrends, caution is advised
        if market_regime.trend == MarketTrend.TRENDING_DOWN:
            logger.warning(
                "Market regime is TRENDING_DOWN. Raising minimum combined score requirement to 80.0"
            )
            effective_min_score = max(self.min_combined_score, 80.0)
        else:
            effective_min_score = self.min_combined_score

        for stock in screened_stocks:
            try:
                # 1. Fetch OHLCV DataFrame
                df = self._get_stock_history(stock.symbol, historical_data)
                if df is None or df.empty or len(df) < 30:
                    logger.debug(f"Skipping {stock.symbol}: insufficient price history")
                    continue

                # 2. Run technical analysis
                tech_result = self.technical_analyzer.analyze(
                    symbol=stock.symbol, df=df, nifty_df=nifty_df
                )

                # 3. Fundamental score
                fund_score = self.stock_screener.score_fundamental_quality(stock)

                # 4. Combined multi-factor score
                combined_score = (
                    (self.fundamental_weight * fund_score)
                    + (self.technical_weight * tech_result.overall_score)
                )

                logger.debug(
                    f"{stock.symbol} scores: Fundamental={fund_score:.1f}, "
                    f"Technical={tech_result.overall_score:.1f}, Combined={combined_score:.1f}"
                )

                # 5. Score threshold check
                if combined_score < effective_min_score:
                    logger.debug(
                        f"Skipping {stock.symbol}: Combined score {combined_score:.1f} < {effective_min_score}"
                    )
                    continue

                # 6. Calculate trade geometry (entry, stop-loss, target)
                proposal = self._create_trade_proposal(
                    stock=stock,
                    df=df,
                    tech_result=tech_result,
                    fund_score=fund_score,
                    combined_score=combined_score,
                    market_regime=market_regime,
                )

                if proposal is not None:
                    proposals.append(proposal)
                    logger.info(
                        f"Generated proposal: {proposal.symbol} BUY @ {proposal.entry_price:.2f}, "
                        f"SL={proposal.stop_loss:.2f}, Target={proposal.target_price:.2f}, "
                        f"Qty={proposal.quantity}, R:R={proposal.risk_reward_ratio:.2f}"
                    )

            except Exception as exc:
                logger.error(f"Error evaluating swing trade for {stock.symbol}: {exc}", exc_info=True)

        logger.info(
            f"SwingStrategy generated {len(proposals)} proposals from {len(screened_stocks)} candidates"
        )
        return proposals

    def _create_trade_proposal(
        self,
        stock: StockFundamentals,
        df: pd.DataFrame,
        tech_result: Any,
        fund_score: float,
        combined_score: float,
        market_regime: MarketRegime,
    ) -> TradeProposal | None:
        """Calculate entry, ATR stop-loss, profit target, and position size."""
        # Standardize columns
        data = df.copy()
        data.columns = [str(c).strip().lower() for c in data.columns]

        current_price = float(data["close"].iloc[-1])
        if current_price <= 0:
            return None

        # Calculate ATR(14)
        atr = self._calculate_atr(data, period=14)
        if atr <= 0:
            atr = current_price * 0.02  # 2% default fallback

        # Determine Entry Price
        # If breaking out above resistance, entry at current price or slight limit buffer
        resistance = tech_result.resistance_level
        if resistance is not None and current_price >= resistance:
            entry_price = round(current_price, 2)
            entry_type = "Breakout Entry"
        else:
            entry_price = round(current_price, 2)
            entry_type = "Pullback / Momentum Entry"

        # Determine Stop-Loss
        # Primary anchor: recent swing low (support_level) or ATR buffer below entry
        support = tech_result.support_level
        if support is not None and (entry_price - support) >= (0.8 * atr):
            # Place SL slightly below support structure
            stop_loss = round(support - (0.2 * atr), 2)
        else:
            # Fallback to 1.5 - 2.0x ATR below entry
            stop_loss = round(entry_price - (1.8 * atr), 2)

        # Safety clamps on stop loss
        risk_per_share = entry_price - stop_loss
        min_stop_distance = entry_price * 0.015  # At least 1.5% stop distance
        max_stop_distance = entry_price * 0.080  # At most 8.0% stop distance for swing

        if risk_per_share < min_stop_distance:
            stop_loss = round(entry_price - min_stop_distance, 2)
            risk_per_share = entry_price - stop_loss
        elif risk_per_share > max_stop_distance:
            stop_loss = round(entry_price - max_stop_distance, 2)
            risk_per_share = entry_price - stop_loss

        if stop_loss <= 0 or risk_per_share <= 0:
            logger.warning(f"Invalid stop-loss calculated for {stock.symbol}: {stop_loss}")
            return None

        # Determine Target Price (2.5:1 Risk:Reward)
        reward_multiplier = 2.5
        target_price = round(entry_price + (reward_multiplier * risk_per_share), 2)
        risk_reward_ratio = round((target_price - entry_price) / risk_per_share, 2)

        # Position Sizing
        max_risk = self.risk_policy.max_risk_per_trade
        raw_quantity = int(math.floor(max_risk / risk_per_share))

        # Position Capital Limit check
        max_equity_positions = max(1, self.risk_policy.positions.max_equity_positions)
        capital_per_position = self.risk_policy.capital.equity_ceiling / max_equity_positions
        max_allowed_shares = int(math.floor(capital_per_position / entry_price))

        quantity = min(raw_quantity, max_allowed_shares)
        if quantity <= 0:
            logger.warning(
                f"Sizing yielded 0 shares for {stock.symbol} (Price: {entry_price:.2f}, Risk/sh: {risk_per_share:.2f})"
            )
            return None

        risk_amount = round(risk_per_share * quantity, 2)
        confidence = round(min(1.0, max(0.0, combined_score / 100.0)), 2)

        # Invalidation conditions
        invalidation_conditions = [
            f"Daily candle closes below stop-loss at INR {stop_loss:.2f}",
            f"Market regime shifts to TRENDING_DOWN with VIX > {market_regime.vix_level + 5:.1f}",
            f"Adverse corporate announcement or earnings miss for {stock.symbol}",
            "Position fails to show upside momentum within 5 trading sessions",
        ]

        # Reasoning synthesis
        reasoning = (
            f"Swing Buy candidate with combined score of {combined_score:.1f}/100 "
            f"(Fundamentals: {fund_score:.1f}, Technical: {tech_result.overall_score:.1f}). "
            f"{entry_type} at INR {entry_price:.2f} supported by trend ({tech_result.trend_direction.value}) "
            f"and volume confirmation ({tech_result.volume_confirmation}). Planned R:R is {risk_reward_ratio:.2f}."
        )

        approval_ttl = self.risk_policy.approval_expiry_seconds
        expires_at = datetime.now() + timedelta(seconds=approval_ttl)

        return TradeProposal(
            id=generate_id(),
            symbol=stock.symbol,
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            quantity=quantity,
            risk_amount=risk_amount,
            risk_reward_ratio=risk_reward_ratio,
            confidence=confidence,
            reasoning=reasoning,
            invalidation_conditions=invalidation_conditions,
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=10,
            proposed_at=datetime.now(),
            expires_at=expires_at,
            metadata={
                "fundamental_score": fund_score,
                "technical_score": tech_result.overall_score,
                "combined_score": combined_score,
                "atr": round(atr, 2),
                "support_level": tech_result.support_level,
                "resistance_level": tech_result.resistance_level,
                "relative_strength": tech_result.relative_strength_vs_nifty,
                "market_regime_trend": market_regime.trend.value,
                "sector": stock.sector,
            },
        )

    def _get_stock_history(
        self, symbol: str, historical_data: dict[str, pd.DataFrame] | None
    ) -> pd.DataFrame | None:
        """Retrieve price history from parameter or data provider."""
        if historical_data and symbol in historical_data:
            return historical_data[symbol]

        if HistoricalDataManager is not None:
            try:
                manager = HistoricalDataManager()
                df = manager.get_daily_candles(symbol, days=365)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    return df
            except Exception as exc:
                logger.debug(f"Failed to fetch historical data for {symbol} via HistoricalDataManager: {exc}")

        return None

    @staticmethod
    def _calculate_atr(data: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range from OHLCV data."""
        if len(data) < period + 1:
            return 0.0

        high = data["high"]
        low = data["low"]
        close = data["close"]
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_series = tr.rolling(window=period).mean()

        val = atr_series.iloc[-1]
        return float(val) if not math.isnan(val) else 0.0
