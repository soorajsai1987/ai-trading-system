"""
Iron Condor options strategy engine for NIFTY 50 weekly index options.

Selects balanced delta strikes, computes risk geometry, enforces profit booking rules
(exit at 50% credit), verifies volatility regime suitability, and generates
human-approvable TradeProposals.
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
    IronCondorSetup,
    MarketRegime,
    MarketTrend,
    OptionType,
    OptionsLeg,
    StrategySource,
    TradeDirection,
    TradeProposal,
    VolatilityLevel,
    generate_id,
)
from strategies.options.greeks_analysis import GreeksAnalyzer


class IronCondorStrategy:
    """
    Automated Iron Condor strategy constructor and proposal generator for NIFTY options.

    Operates with defined wings to strictly cap tail risk while capturing high theta decay
    under favorable medium/high IV and range-bound market regimes.
    """

    NIFTY_LOT_SIZE: int = 75

    def __init__(
        self,
        risk_policy: RiskPolicy | None = None,
        greeks_analyzer: GreeksAnalyzer | None = None,
        short_delta_target: float = 0.16,
        short_delta_range: tuple[float, float] = (0.12, 0.22),
        wing_delta_target: float = 0.06,
        wing_delta_range: tuple[float, float] = (0.04, 0.10),
        lot_size: int = 75,
        profit_target_pct: float = 0.50,  # 50% initial credit exit rule
    ) -> None:
        """Initialize Iron Condor strategy parameters."""
        self.risk_policy = risk_policy or get_risk_policy()
        self.greeks_analyzer = greeks_analyzer or GreeksAnalyzer()
        self.short_delta_target = short_delta_target
        self.short_delta_range = short_delta_range
        self.wing_delta_target = wing_delta_target
        self.wing_delta_range = wing_delta_range
        self.lot_size = lot_size
        self.profit_target_pct = profit_target_pct

        logger.info(
            f"IronCondorStrategy initialized: LotSize={self.lot_size}, "
            f"ShortDeltaTarget={self.short_delta_target}, WingDeltaTarget={self.wing_delta_target}, "
            f"ProfitTargetRule={int(self.profit_target_pct * 100)}% credit"
        )

    def should_enter(
        self,
        volatility_regime: dict[str, Any] | VolatilityLevel,
        market_regime: MarketRegime,
    ) -> bool:
        """
        Evaluate market and volatility conditions to decide if entering an Iron Condor is safe.

        Returns False if:
        - Volatility is extreme (VIX > 24) or too low (VIX < 12)
        - Implied volatility is underpriced relative to realized volatility (HV ratio < 0.95)
        - Market is in a strong directional trend (TRENDING_DOWN or explosive TRENDING_UP)
        - Major macro/event risk is flagged
        """
        # 1. Market Trend Check
        if market_regime.trend == MarketTrend.TRENDING_DOWN:
            logger.warning("Rejecting Iron Condor: Market is in TRENDING_DOWN regime (high put wing risk)")
            return False

        # In strong uptrends, only enter if volatility is restrained
        if market_regime.trend == MarketTrend.TRENDING_UP and market_regime.vix_level > 20.0:
            logger.warning("Rejecting Iron Condor: Market is TRENDING_UP with elevated VIX (call side risk)")
            return False

        # 2. Volatility Level & Regime Check
        if isinstance(volatility_regime, VolatilityLevel):
            if volatility_regime in (VolatilityLevel.LOW, VolatilityLevel.EXTREME):
                logger.warning(
                    f"Rejecting Iron Condor: Volatility regime {volatility_regime.value} is unfavorable"
                )
                return False
        elif isinstance(volatility_regime, dict):
            # Check detailed assessment from VolatilityAnalyzer
            if not volatility_regime.get("iron_condor_favorable", True):
                summary = volatility_regime.get("suitability_assessment", {}).get("summary", "")
                logger.warning(f"Rejecting Iron Condor: Volatility assessment unfavorable: {summary}")
                return False

            hv_ratio = volatility_regime.get("hv_ratio", 1.1)
            if hv_ratio < 0.95:
                logger.warning(f"Rejecting Iron Condor: IV is underpriced vs HV (ratio {hv_ratio:.2f})")
                return False

        # 3. VIX Boundaries
        if market_regime.vix_level < 12.0:
            logger.warning(
                f"Rejecting Iron Condor: Spot VIX ({market_regime.vix_level:.1f}) is too low to sell premium"
            )
            return False
        if market_regime.vix_level > 25.0:
            logger.warning(
                f"Rejecting Iron Condor: Spot VIX ({market_regime.vix_level:.1f}) indicates severe stress"
            )
            return False

        logger.info("Market & Volatility conditions APPROVED for Iron Condor entry")
        return True

    def find_setup(
        self,
        options_chain: list[dict[str, Any]] | pd.DataFrame,
        spot_price: float,
        vix: float,
        days_to_expiry: int,
        expiry_date: datetime | None = None,
    ) -> IronCondorSetup | None:
        """
        Identify optimal strikes for Short Call, Long Call, Short Put, and Long Put.

        Args:
            options_chain: List of option records or DataFrame containing strike, type, premium, iv, delta.
            spot_price: Current NIFTY spot price.
            vix: Current spot India VIX.
            days_to_expiry: Trading/calendar days to option contract expiration.
            expiry_date: Optional expiration datetime.

        Returns:
            IronCondorSetup object with complete leg definitions and risk parameters, or None.
        """
        if spot_price <= 0 or days_to_expiry <= 0:
            logger.warning(f"Invalid inputs to find_setup: spot={spot_price}, DTE={days_to_expiry}")
            return None

        # Parse and enrich options chain records
        calls, puts = self._parse_options_chain(
            options_chain=options_chain,
            spot_price=spot_price,
            vix=vix,
            days_to_expiry=days_to_expiry,
        )

        if not calls or not puts:
            logger.warning("Empty calls or puts parsed from options chain")
            return None

        # 1. Select Short Put (OTM, delta ~ -0.16)
        short_put_cand = self._select_leg(
            options=puts,
            target_delta=self.short_delta_target,
            delta_range=self.short_delta_range,
            is_otm_condition=lambda s: s < spot_price,
            prefer_higher_strike=True,
        )
        if not short_put_cand:
            logger.warning("Could not identify suitable Short Put strike")
            return None

        # 2. Select Long Put Wing (further OTM, delta ~ -0.06, strike < short put)
        long_put_cand = self._select_leg(
            options=puts,
            target_delta=self.wing_delta_target,
            delta_range=self.wing_delta_range,
            is_otm_condition=lambda s: s < short_put_cand["strike"],
            prefer_higher_strike=False,
        )
        if not long_put_cand:
            logger.warning("Could not identify suitable Long Put wing strike")
            return None

        # 3. Select Short Call (OTM, delta ~ 0.16, strike > spot)
        short_call_cand = self._select_leg(
            options=calls,
            target_delta=self.short_delta_target,
            delta_range=self.short_delta_range,
            is_otm_condition=lambda s: s > spot_price,
            prefer_higher_strike=False,
        )
        if not short_call_cand:
            logger.warning("Could not identify suitable Short Call strike")
            return None

        # 4. Select Long Call Wing (further OTM, delta ~ 0.06, strike > short call)
        long_call_cand = self._select_leg(
            options=calls,
            target_delta=self.wing_delta_target,
            delta_range=self.wing_delta_range,
            is_otm_condition=lambda s: s > short_call_cand["strike"],
            prefer_higher_strike=True,
        )
        if not long_call_cand:
            logger.warning("Could not identify suitable Long Call wing strike")
            return None

        # Build OptionsLeg instances
        short_put = self._build_leg(short_put_cand, OptionType.PE, TradeDirection.SELL)
        long_put = self._build_leg(long_put_cand, OptionType.PE, TradeDirection.BUY)
        short_call = self._build_leg(short_call_cand, OptionType.CE, TradeDirection.SELL)
        long_call = self._build_leg(long_call_cand, OptionType.CE, TradeDirection.BUY)

        # Financial Calculations
        net_credit_per_share = (
            short_call.premium + short_put.premium - long_call.premium - long_put.premium
        )

        if net_credit_per_share <= 0:
            logger.warning(
                f"Negative or zero net credit ({net_credit_per_share:.2f}) for selected condor strikes"
            )
            return None

        lot_size = self.lot_size
        net_credit = round(net_credit_per_share * lot_size, 2)

        call_wing_width = long_call.strike - short_call.strike
        put_wing_width = short_put.strike - long_put.strike
        max_wing_width = max(call_wing_width, put_wing_width)

        if max_wing_width <= 0:
            logger.warning(f"Invalid wing width: call={call_wing_width}, put={put_wing_width}")
            return None

        # Max Loss = (Max Wing Width * lot_size) - Net Credit
        max_loss = round((max_wing_width * lot_size) - net_credit, 2)
        if max_loss <= 0:
            logger.warning(f"Calculated non-positive max loss: {max_loss}")
            return None

        # Breakevens
        upper_breakeven = round(short_call.strike + net_credit_per_share, 2)
        lower_breakeven = round(short_put.strike - net_credit_per_share, 2)

        # Probability of Profit (POP) from Deltas
        # POP ≈ 1 - (|Short Call Delta| + |Short Put Delta|)
        call_delta = abs(short_call.delta)
        put_delta = abs(short_put.delta)
        delta_sum = call_delta + put_delta
        # Add small buffer for premium collected expanding breakevens
        pop = max(0.50, min(0.92, 1.0 - delta_sum + (net_credit_per_share / max_wing_width) * 0.15))

        setup = IronCondorSetup(
            short_call=short_call,
            long_call=long_call,
            short_put=short_put,
            long_put=long_put,
            net_credit=net_credit,
            max_profit=net_credit,
            max_loss=max_loss,
            upper_breakeven=upper_breakeven,
            lower_breakeven=lower_breakeven,
            probability_of_profit=round(pop, 4),
            days_to_expiry=days_to_expiry,
            lot_size=lot_size,
            expiry_date=expiry_date,
        )

        logger.info(
            f"Iron Condor setup found: Put Spread {long_put.strike}/{short_put.strike} | "
            f"Call Spread {short_call.strike}/{long_call.strike} | Credit=INR {net_credit} | "
            f"MaxLoss=INR {max_loss} | POP={pop * 100:.1f}%"
        )
        return setup

    def generate_proposal(
        self,
        setup: IronCondorSetup,
        market_regime: MarketRegime,
    ) -> TradeProposal:
        """
        Convert a validated IronCondorSetup into an actionable TradeProposal.

        Includes profit-booking rule (exit at 50% credit), stop-loss triggers,
        and invalidation thresholds.
        """
        net_credit_per_share = setup.net_credit / setup.lot_size
        target_profit_per_share = net_credit_per_share * self.profit_target_pct  # Exit when condor premium decays to 50%
        stop_loss_per_share = net_credit_per_share * 2.0  # Stop out if spread price doubles

        target_rupee_profit = round(setup.max_profit * self.profit_target_pct, 2)
        stop_rupee_loss = round(setup.net_credit * 1.5, 2)

        legs = [setup.short_call, setup.long_call, setup.short_put, setup.long_put]
        position_greeks = self.greeks_analyzer.calculate_position_greeks(legs)

        invalidation_conditions = [
            f"NIFTY spot price breaches lower breakeven at {setup.lower_breakeven:.1f}",
            f"NIFTY spot price breaches upper breakeven at {setup.upper_breakeven:.1f}",
            f"Profit target hit: Exit when position captures 50% credit (INR {target_rupee_profit})",
            f"Stop-loss hit: Exit if loss reaches 1.5x initial credit (INR {stop_rupee_loss})",
            "Mandatory exit 24 hours prior to weekly expiry to avoid late gamma spike",
            f"VIX spikes by more than 20% in a single session",
        ]

        reasoning = (
            f"NIFTY Iron Condor weekly setup: Short {setup.short_put.strike} PE / {setup.short_call.strike} CE "
            f"hedged with {setup.long_put.strike} PE / {setup.long_call.strike} CE wings. "
            f"Net credit collected: INR {setup.max_profit:.2f}. "
            f"Estimated Probability of Profit: {setup.probability_of_profit * 100:.1f}%. "
            f"Net daily theta decay: +INR {position_greeks['net_theta']:.2f}. "
            f"Targeting 50% profit capture (INR {target_rupee_profit})."
        )

        approval_ttl = self.risk_policy.approval_expiry_seconds
        expires_at = datetime.now() + timedelta(seconds=approval_ttl)

        return TradeProposal(
            id=generate_id(),
            symbol="NIFTY",
            exchange=Exchange.NFO,
            direction=TradeDirection.SELL,  # Net seller of credit spread
            entry_price=round(net_credit_per_share, 2),
            stop_loss=round(stop_loss_per_share, 2),
            target_price=round(target_profit_per_share, 2),
            quantity=setup.lot_size,
            risk_amount=setup.max_loss,
            risk_reward_ratio=round(setup.max_profit / max(1.0, setup.max_loss), 2),
            confidence=setup.probability_of_profit,
            reasoning=reasoning,
            invalidation_conditions=invalidation_conditions,
            strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
            holding_period_days=min(setup.days_to_expiry, 5),
            proposed_at=datetime.now(),
            expires_at=expires_at,
            options_legs=legs,
            iron_condor=setup,
            metadata={
                "strategy": "IRON_CONDOR",
                "days_to_expiry": setup.days_to_expiry,
                "net_theta": position_greeks["net_theta"],
                "net_delta": position_greeks["net_delta"],
                "net_vega": position_greeks["net_vega"],
                "upper_breakeven": setup.upper_breakeven,
                "lower_breakeven": setup.lower_breakeven,
                "target_profit_inr": target_rupee_profit,
                "max_loss_inr": setup.max_loss,
            },
        )

    def _parse_options_chain(
        self,
        options_chain: list[dict[str, Any]] | pd.DataFrame,
        spot_price: float,
        vix: float,
        days_to_expiry: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Convert chain data into uniform lists of enriched Call and Put records."""
        calls: list[dict[str, Any]] = []
        puts: list[dict[str, Any]] = []

        records = (
            options_chain.to_dict(orient="records")
            if isinstance(options_chain, pd.DataFrame)
            else options_chain
        )

        t_years = max(1, days_to_expiry) / 365.0
        default_iv = (vix / 100.0) if vix > 0 else 0.15

        for rec in records:
            strike = float(rec.get("strike", 0))
            if strike <= 0:
                continue

            # Format 1: Strike row with paired Call and Put fields (from OptionsChainManager)
            if "ce_ltp" in rec or "ce_price" in rec:
                ce_prem = float(rec.get("ce_ltp", rec.get("ce_price", 0.0)))
                ce_iv_raw = float(rec.get("ce_iv", 0.0))
                ce_iv = ce_iv_raw / 100.0 if ce_iv_raw > 1.0 else (ce_iv_raw if ce_iv_raw > 0 else default_iv)
                ce_delta = rec.get("ce_delta")
                ce_gamma = rec.get("ce_gamma")
                ce_theta = rec.get("ce_theta")
                ce_vega = rec.get("ce_vega")

                if ce_delta is None or ce_gamma is None:
                    g_ce = self.greeks_analyzer.calculate_greeks(
                        spot=spot_price,
                        strike=strike,
                        time_to_expiry_years=t_years,
                        iv=ce_iv,
                        option_type=OptionType.CE,
                    )
                    ce_delta = g_ce["delta"]
                    ce_gamma = g_ce["gamma"]
                    ce_theta = g_ce["theta"]
                    ce_vega = g_ce["vega"]

                calls.append({
                    "strike": strike,
                    "option_type": OptionType.CE,
                    "premium": max(0.05, round(ce_prem, 2)),
                    "iv": round(ce_iv, 4),
                    "delta": round(float(ce_delta), 4),
                    "gamma": round(float(ce_gamma), 6),
                    "theta": round(float(ce_theta or 0.0), 4),
                    "vega": round(float(ce_vega or 0.0), 4),
                    "trading_symbol": str(rec.get("ce_symbol", "")),
                })

                pe_prem = float(rec.get("pe_ltp", rec.get("pe_price", 0.0)))
                pe_iv_raw = float(rec.get("pe_iv", 0.0))
                pe_iv = pe_iv_raw / 100.0 if pe_iv_raw > 1.0 else (pe_iv_raw if pe_iv_raw > 0 else default_iv)
                pe_delta = rec.get("pe_delta")
                pe_gamma = rec.get("pe_gamma")
                pe_theta = rec.get("pe_theta")
                pe_vega = rec.get("pe_vega")

                if pe_delta is None or pe_gamma is None:
                    g_pe = self.greeks_analyzer.calculate_greeks(
                        spot=spot_price,
                        strike=strike,
                        time_to_expiry_years=t_years,
                        iv=pe_iv,
                        option_type=OptionType.PE,
                    )
                    pe_delta = g_pe["delta"]
                    pe_gamma = g_pe["gamma"]
                    pe_theta = g_pe["theta"]
                    pe_vega = g_pe["vega"]

                puts.append({
                    "strike": strike,
                    "option_type": OptionType.PE,
                    "premium": max(0.05, round(pe_prem, 2)),
                    "iv": round(pe_iv, 4),
                    "delta": round(float(pe_delta), 4),
                    "gamma": round(float(pe_gamma), 6),
                    "theta": round(float(pe_theta or 0.0), 4),
                    "vega": round(float(pe_vega or 0.0), 4),
                    "trading_symbol": str(rec.get("pe_symbol", "")),
                })
                continue

            # Format 2: Flat individual option record
            opt_type_raw = str(rec.get("option_type", rec.get("type", ""))).upper().strip()
            if opt_type_raw in ("CE", "CALL"):
                opt_type = OptionType.CE
            elif opt_type_raw in ("PE", "PUT"):
                opt_type = OptionType.PE
            else:
                continue

            premium = float(rec.get("last_price", rec.get("premium", rec.get("ltp", 0.0))))
            iv_raw = float(rec.get("iv", 0.0))
            iv = iv_raw / 100.0 if iv_raw > 1.0 else (iv_raw if iv_raw > 0 else default_iv)

            delta = rec.get("delta")
            gamma = rec.get("gamma")
            theta = rec.get("theta")
            vega = rec.get("vega")

            # If Greeks are absent, compute on the fly using Black-Scholes
            if delta is None or gamma is None or theta is None or vega is None:
                g = self.greeks_analyzer.calculate_greeks(
                    spot=spot_price,
                    strike=strike,
                    time_to_expiry_years=t_years,
                    iv=iv,
                    option_type=opt_type,
                )
                delta = g["delta"]
                gamma = g["gamma"]
                theta = g["theta"]
                vega = g["vega"]

            item = {
                "strike": strike,
                "option_type": opt_type,
                "premium": max(0.05, round(premium, 2)),
                "iv": round(iv, 4),
                "delta": round(float(delta), 4),
                "gamma": round(float(gamma), 6),
                "theta": round(float(theta), 4),
                "vega": round(float(vega), 4),
                "trading_symbol": str(rec.get("trading_symbol", rec.get("tradingsymbol", ""))),
            }

            if opt_type == OptionType.CE:
                calls.append(item)
            else:
                puts.append(item)

        return calls, puts

    def _select_leg(
        self,
        options: list[dict[str, Any]],
        target_delta: float,
        delta_range: tuple[float, float],
        is_otm_condition: Any,
        prefer_higher_strike: bool,
    ) -> dict[str, Any] | None:
        """Find the option strike whose delta is closest to target_delta within allowed bounds."""
        min_delta, max_delta = delta_range

        candidates = [
            opt
            for opt in options
            if is_otm_condition(opt["strike"]) and (min_delta <= abs(opt["delta"]) <= max_delta)
        ]

        if not candidates:
            # Fallback: widen delta bounds slightly if liquidity permits
            wider_cands = [
                opt
                for opt in options
                if is_otm_condition(opt["strike"]) and (0.02 <= abs(opt["delta"]) <= 0.35)
            ]
            if not wider_cands:
                return None
            candidates = wider_cands

        # Sort by distance to target delta
        candidates.sort(key=lambda x: abs(abs(x["delta"]) - target_delta))
        return candidates[0]

    def _build_leg(
        self,
        data: dict[str, Any],
        option_type: OptionType,
        direction: TradeDirection,
    ) -> OptionsLeg:
        """Construct an OptionsLeg Pydantic model."""
        return OptionsLeg(
            strike=data["strike"],
            option_type=option_type,
            direction=direction,
            quantity=self.lot_size,
            premium=data["premium"],
            iv=data["iv"],
            delta=data["delta"],
            gamma=data["gamma"],
            theta=data["theta"],
            vega=data["vega"],
            trading_symbol=data.get("trading_symbol", ""),
        )
