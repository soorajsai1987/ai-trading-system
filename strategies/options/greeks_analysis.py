"""
Options Greeks computation engine using the Black-Scholes-Merton model.

Calculates individual option and net multi-leg position Greeks (Delta, Gamma, Theta, Vega, Rho),
simulates P&L across underlying spot price shocks, and projects theta decay timelines.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from loguru import logger
from scipy.stats import norm

from core.models import OptionType, OptionsLeg, TradeDirection


class GreeksAnalyzer:
    """
    Black-Scholes analytical engine for pricing and risk profiling options positions.
    """

    def __init__(self, risk_free_rate: float = 0.065) -> None:
        """
        Initialize analyzer.

        Args:
            risk_free_rate: Annualized risk-free interest rate (RBI 91-day T-bill / repo rate ~6.5%).
        """
        self.risk_free_rate = risk_free_rate

    def black_scholes_price(
        self,
        spot: float,
        strike: float,
        time_to_expiry_years: float,
        iv: float,
        option_type: OptionType,
    ) -> float:
        """
        Compute theoretical Black-Scholes option price.

        Args:
            spot: Current underlying spot price
            strike: Option strike price
            time_to_expiry_years: Time remaining to expiration in years (e.g. days / 365)
            iv: Implied volatility in decimal (e.g. 0.15 for 15%)
            option_type: OptionType.CE or OptionType.PE

        Returns:
            Theoretical option premium per share.
        """
        if spot <= 0 or strike <= 0:
            return 0.0

        if time_to_expiry_years <= 0 or iv <= 0:
            # Intrinsic value at expiration
            if option_type == OptionType.CE:
                return max(0.0, spot - strike)
            return max(0.0, strike - spot)

        sqrt_t = math.sqrt(time_to_expiry_years)
        d1 = (math.log(spot / strike) + (self.risk_free_rate + 0.5 * iv**2) * time_to_expiry_years) / (
            iv * sqrt_t
        )
        d2 = d1 - iv * sqrt_t

        discount = math.exp(-self.risk_free_rate * time_to_expiry_years)

        if option_type == OptionType.CE:
            price = spot * norm.cdf(d1) - strike * discount * norm.cdf(d2)
        else:
            price = strike * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)

        return max(0.0, float(price))

    def calculate_greeks(
        self,
        spot: float,
        strike: float,
        time_to_expiry_years: float,
        iv: float,
        option_type: OptionType,
    ) -> dict[str, float]:
        """
        Calculate individual option Greeks (per share).

        Returns:
            Dictionary with delta, gamma, theta (per day), vega (per 1% IV change), and rho.
        """
        if spot <= 0 or strike <= 0:
            return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

        if time_to_expiry_years <= 0 or iv <= 0:
            # At expiration
            if option_type == OptionType.CE:
                delta = 1.0 if spot > strike else 0.0
            else:
                delta = -1.0 if spot < strike else 0.0
            return {"delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

        sqrt_t = math.sqrt(time_to_expiry_years)
        d1 = (math.log(spot / strike) + (self.risk_free_rate + 0.5 * iv**2) * time_to_expiry_years) / (
            iv * sqrt_t
        )
        d2 = d1 - iv * sqrt_t

        pdf_d1 = norm.pdf(d1)
        discount = math.exp(-self.risk_free_rate * time_to_expiry_years)

        # Gamma (identical for Call and Put)
        gamma = pdf_d1 / (spot * iv * sqrt_t)

        # Vega (per 1% absolute IV change = 0.01 vol)
        vega = (spot * sqrt_t * pdf_d1) / 100.0

        if option_type == OptionType.CE:
            delta = norm.cdf(d1)
            # Annual Theta
            annual_theta = -(spot * pdf_d1 * iv) / (2 * sqrt_t) - (
                self.risk_free_rate * strike * discount * norm.cdf(d2)
            )
            # Rho per 1% interest rate change
            rho = (strike * time_to_expiry_years * discount * norm.cdf(d2)) / 100.0
        else:
            delta = norm.cdf(d1) - 1.0
            # Annual Theta
            annual_theta = -(spot * pdf_d1 * iv) / (2 * sqrt_t) + (
                self.risk_free_rate * strike * discount * norm.cdf(-d2)
            )
            # Rho per 1% interest rate change
            rho = -(strike * time_to_expiry_years * discount * norm.cdf(-d2)) / 100.0

        # Daily Theta (calendar day decay)
        daily_theta = annual_theta / 365.0

        return {
            "delta": round(float(delta), 4),
            "gamma": round(float(gamma), 6),
            "theta": round(float(daily_theta), 4),
            "vega": round(float(vega), 4),
            "rho": round(float(rho), 4),
        }

    def calculate_position_greeks(self, legs: list[OptionsLeg]) -> dict[str, float]:
        """
        Calculate aggregated net Greeks for a multi-leg options position.

        Accounts for trade direction (BUY = +1, SELL = -1) and leg quantities.

        Returns:
            Dictionary with net_delta, net_gamma, net_theta, net_vega, and net_premium.
        """
        net_delta = 0.0
        net_gamma = 0.0
        net_theta = 0.0
        net_vega = 0.0
        net_premium = 0.0

        for leg in legs:
            multiplier = leg.quantity if leg.direction == TradeDirection.BUY else -leg.quantity

            net_delta += leg.delta * multiplier
            net_gamma += leg.gamma * multiplier
            net_theta += leg.theta * multiplier
            net_vega += leg.vega * multiplier
            # Selling collects cash (+), Buying spends cash (-)
            net_premium += (-leg.premium if leg.direction == TradeDirection.BUY else leg.premium) * leg.quantity

        return {
            "net_delta": round(net_delta, 3),
            "net_gamma": round(net_gamma, 5),
            "net_theta": round(net_theta, 2),  # Daily rupee decay
            "net_vega": round(net_vega, 2),    # Rupee change per 1% IV shift
            "net_credit_debit": round(net_premium, 2),
        }

    def scenario_analysis(
        self,
        legs: list[OptionsLeg],
        spot_price: float,
        spot_changes: list[float] | None = None,
        days_forward: int = 0,
        iv_change_pct: float = 0.0,
        days_to_expiry: int = 7,
    ) -> list[dict[str, Any]]:
        """
        Simulate position P&L across underlying spot price shocks.

        Args:
            legs: List of OptionsLeg objects composing the strategy
            spot_price: Base spot price of underlying (e.g. 24000.0 for NIFTY)
            spot_changes: List of % shocks to evaluate (default: [-2.0, -1.0, 0.0, 1.0, 2.0])
            days_forward: Days elapsed into trade life (for theta decay impact)
            iv_change_pct: Percentage point shift in IV (e.g. -2.0 for 2% vol crush)
            days_to_expiry: Total initial days to expiry

        Returns:
            List of scenario dictionaries with simulated spot, net P&L, and leg details.
        """
        if spot_changes is None:
            spot_changes = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]

        remaining_days = max(0, days_to_expiry - days_forward)
        t_years = remaining_days / 365.0

        results: list[dict[str, Any]] = []

        for pct_change in spot_changes:
            simulated_spot = spot_price * (1.0 + (pct_change / 100.0))
            total_pnl = 0.0
            leg_breakdown: list[dict[str, Any]] = []

            for leg in legs:
                effective_iv = max(0.01, (leg.iv if leg.iv > 0 else 0.15) + (iv_change_pct / 100.0))

                simulated_premium = self.black_scholes_price(
                    spot=simulated_spot,
                    strike=leg.strike,
                    time_to_expiry_years=t_years,
                    iv=effective_iv,
                    option_type=leg.option_type,
                )

                if leg.direction == TradeDirection.BUY:
                    leg_pnl = (simulated_premium - leg.premium) * leg.quantity
                else:
                    leg_pnl = (leg.premium - simulated_premium) * leg.quantity

                total_pnl += leg_pnl

                leg_breakdown.append({
                    "strike": leg.strike,
                    "type": leg.option_type.value,
                    "direction": leg.direction.value,
                    "entry_premium": leg.premium,
                    "simulated_premium": round(simulated_premium, 2),
                    "pnl": round(leg_pnl, 2),
                })

            results.append({
                "spot_change_pct": pct_change,
                "simulated_spot": round(simulated_spot, 2),
                "days_forward": days_forward,
                "iv_change_pct": iv_change_pct,
                "net_pnl": round(total_pnl, 2),
                "legs": leg_breakdown,
            })

        return results

    def theta_decay_projection(
        self,
        legs: list[OptionsLeg],
        spot_price: float,
        days: int = 5,
        days_to_expiry: int = 7,
    ) -> list[dict[str, Any]]:
        """
        Project cumulative P&L and daily theta capture day-by-day assuming spot and IV remain constant.

        Args:
            legs: List of OptionsLeg objects
            spot_price: Current underlying spot price
            days: Number of forward days to project
            days_to_expiry: Total initial days to expiry

        Returns:
            List of daily projection records.
        """
        projections: list[dict[str, Any]] = []
        prev_cumulative_pnl = 0.0

        for d in range(days + 1):
            scenarios = self.scenario_analysis(
                legs=legs,
                spot_price=spot_price,
                spot_changes=[0.0],  # Constant spot
                days_forward=d,
                iv_change_pct=0.0,   # Constant IV
                days_to_expiry=days_to_expiry,
            )

            cumulative_pnl = scenarios[0]["net_pnl"]
            daily_gain = cumulative_pnl - prev_cumulative_pnl if d > 0 else 0.0
            prev_cumulative_pnl = cumulative_pnl

            # Calculate remaining position greeks for day d
            remaining_t = max(0, days_to_expiry - d) / 365.0
            updated_legs: list[OptionsLeg] = []
            for leg in legs:
                g = self.calculate_greeks(
                    spot=spot_price,
                    strike=leg.strike,
                    time_to_expiry_years=remaining_t,
                    iv=leg.iv if leg.iv > 0 else 0.15,
                    option_type=leg.option_type,
                )
                leg_copy = leg.model_copy()
                leg_copy.delta = g["delta"]
                leg_copy.gamma = g["gamma"]
                leg_copy.theta = g["theta"]
                leg_copy.vega = g["vega"]
                updated_legs.append(leg_copy)

            day_greeks = self.calculate_position_greeks(updated_legs)

            projections.append({
                "day": d,
                "days_remaining": max(0, days_to_expiry - d),
                "cumulative_pnl": round(cumulative_pnl, 2),
                "daily_theta_capture": round(daily_gain, 2),
                "net_theta": day_greeks["net_theta"],
                "net_delta": day_greeks["net_delta"],
            })

        return projections
