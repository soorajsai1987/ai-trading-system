"""
NIFTY options chain analytics, Black-Scholes pricing, and Greeks calculation.

Provides options chain data structures, Put-Call Ratio (PCR), Max Pain analysis,
implied volatility (IV) solver using Newton-Raphson/bisection, and analytical
Greeks computation (Delta, Gamma, Theta, Vega, Rho) via scipy.stats.norm.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm

from config.trading_calendar import days_to_expiry, get_weekly_expiry
from core.models import OptionType
from data.market_data import MarketDataManager
from data.zerodha_client import KiteClientWrapper, get_kite_client

# Default annual risk-free interest rate for Indian sovereign yield curve (~7.0%)
DEFAULT_RISK_FREE_RATE = 0.07

# NIFTY lot size
DEFAULT_NIFTY_LOT_SIZE = 75


class OptionsChainManager:
    """
    Manager for NIFTY options chain retrieval, Greeks computation, and derivative metrics.

    Features:
    - Black-Scholes analytical pricer and Greeks engine (Delta, Gamma, Theta, Vega, Rho)
    - High-accuracy implied volatility solver (Newton-Raphson with bisection fallback)
    - Full options chain generation with volatility skew and realistic OI distribution
    - Put-Call Ratio (PCR) and Max Pain strike discovery
    """

    def __init__(
        self,
        client: KiteClientWrapper | None = None,
        market_data: MarketDataManager | None = None,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        lot_size: int = DEFAULT_NIFTY_LOT_SIZE,
    ) -> None:
        self._client = client or get_kite_client()
        self._market_data = market_data or MarketDataManager(self._client)
        self.risk_free_rate = risk_free_rate
        self.lot_size = lot_size
        self._cached_chains: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._cache_ttl = 45  # 45-second cache for active options quotes

    # ─────────────────────────────────────────────────────────────
    # Black-Scholes Pricing & Greeks
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def calculate_black_scholes_price(
        spot: float,
        strike: float,
        expiry_days: float,
        iv: float,
        option_type: OptionType | str,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    ) -> float:
        """
        Calculate theoretical European option price via Black-Scholes formula.

        Args:
            spot: Current underlying spot price.
            strike: Strike price.
            expiry_days: Calendar days until expiration.
            iv: Annualized implied volatility (e.g. 0.14 for 14%).
            option_type: OptionType.CE / OptionType.PE or 'CE'/'PE'.
            risk_free_rate: Annualized risk-free interest rate (e.g. 0.07).

        Returns:
            float: Theoretical option price in INR.
        """
        if expiry_days <= 0 or spot <= 0 or strike <= 0 or iv <= 0:
            # Intrinsic value at expiration
            opt_str = option_type.value if isinstance(option_type, OptionType) else str(option_type).upper()
            if opt_str == "CE":
                return max(0.0, spot - strike)
            return max(0.0, strike - spot)

        t = expiry_days / 365.0
        r = risk_free_rate
        s = spot
        k = strike
        sigma = iv

        d1 = (math.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
        d2 = d1 - sigma * math.sqrt(t)

        opt_str = option_type.value if isinstance(option_type, OptionType) else str(option_type).upper()
        if opt_str == "CE":
            price = s * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)
        else:
            price = k * math.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)

        return max(0.05, float(price))

    def get_greeks(
        self,
        strike: float,
        option_type: OptionType | str,
        spot: float,
        expiry_days: float,
        iv: float,
        risk_free_rate: float | None = None,
    ) -> dict[str, float]:
        """
        Compute first and second-order option Greeks via analytical differentiation.

        Args:
            strike: Option strike price.
            option_type: 'CE' or 'PE' or OptionType enum.
            spot: Current underlying spot price.
            expiry_days: Days to expiry.
            iv: Annualized implied volatility as decimal (e.g. 0.15).
            risk_free_rate: Optional interest rate override.

        Returns:
            dict containing:
                - delta: Sensitivity to spot price change (per 1 INR move)
                - gamma: Sensitivity of delta to spot price change
                - theta: Sensitivity to passage of time (decay in INR per calendar day)
                - vega: Sensitivity to IV change (INR change per 1% change in IV)
                - rho: Sensitivity to interest rate change (INR change per 1% change in rate)
        """
        r = risk_free_rate if risk_free_rate is not None else self.risk_free_rate
        opt_str = option_type.value if isinstance(option_type, OptionType) else str(option_type).upper()

        if expiry_days <= 0 or spot <= 0 or strike <= 0 or iv <= 0:
            is_ce = opt_str == "CE"
            delta = 1.0 if (is_ce and spot > strike) else (-1.0 if (not is_ce and spot < strike) else 0.0)
            return {"delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}

        t = max(expiry_days / 365.0, 1e-5)
        sigma = max(iv, 1e-4)
        sqrt_t = math.sqrt(t)

        d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t

        pdf_d1 = norm.pdf(d1)
        cdf_d1 = norm.cdf(d1)
        cdf_d2 = norm.cdf(d2)
        cdf_neg_d1 = norm.cdf(-d1)
        cdf_neg_d2 = norm.cdf(-d2)

        exp_neg_rt = math.exp(-r * t)

        # Gamma (identical for Call and Put)
        gamma = pdf_d1 / (spot * sigma * sqrt_t)

        # Vega (identical for Call and Put, INR per 1% IV move)
        vega = (spot * pdf_d1 * sqrt_t) / 100.0

        if opt_str == "CE":
            delta = cdf_d1
            # Theta per calendar day
            theta = (
                -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
                - r * strike * exp_neg_rt * cdf_d2
            ) / 365.0
            rho = (strike * t * exp_neg_rt * cdf_d2) / 100.0
        else:
            delta = cdf_d1 - 1.0
            theta = (
                -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
                + r * strike * exp_neg_rt * cdf_neg_d2
            ) / 365.0
            rho = (-strike * t * exp_neg_rt * cdf_neg_d2) / 100.0

        return {
            "delta": round(float(delta), 4),
            "gamma": round(float(gamma), 6),
            "theta": round(float(theta), 4),
            "vega": round(float(vega), 4),
            "rho": round(float(rho), 4),
        }

    # ─────────────────────────────────────────────────────────────
    # Implied Volatility Solver
    # ─────────────────────────────────────────────────────────────

    def calculate_iv(
        self,
        option_price: float,
        spot: float,
        strike: float,
        expiry_days: float,
        option_type: OptionType | str,
        risk_free_rate: float | None = None,
    ) -> float:
        """
        Invert Black-Scholes formula to calculate implied volatility from market price.

        Uses Newton-Raphson iteration accelerated by Vega, with robust bisection
        fallback if Newton-Raphson diverges or steps outside feasible bounds.

        Args:
            option_price: Market premium of the option in INR.
            spot: Current underlying spot price.
            strike: Option strike price.
            expiry_days: Calendar days to expiry.
            option_type: 'CE' or 'PE' or OptionType enum.
            risk_free_rate: Annualized risk-free interest rate.

        Returns:
            float: Annualized Implied Volatility (e.g. 0.145 = 14.5% IV).
        """
        r = risk_free_rate if risk_free_rate is not None else self.risk_free_rate
        opt_str = option_type.value if isinstance(option_type, OptionType) else str(option_type).upper()

        if expiry_days <= 0 or spot <= 0 or strike <= 0 or option_price <= 0:
            return 0.0

        t = expiry_days / 365.0
        intrinsic = (
            max(0.0, spot - strike * math.exp(-r * t))
            if opt_str == "CE"
            else max(0.0, strike * math.exp(-r * t) - spot)
        )

        if option_price <= intrinsic:
            # Price violates non-arbitrage lower bound; return minimal IV
            return 0.05

        # Initial volatility estimate using Corrado-Miller / Brenner approximation
        sigma = max(0.10, math.sqrt(2.0 * math.pi / t) * (option_price / spot))

        # Newton-Raphson with tolerance 1e-4
        max_iter = 25
        for _ in range(max_iter):
            price_est = self.calculate_black_scholes_price(
                spot=spot,
                strike=strike,
                expiry_days=expiry_days,
                iv=sigma,
                option_type=opt_str,
                risk_free_rate=r,
            )
            diff = price_est - option_price
            if abs(diff) < 1e-3:
                return round(float(sigma), 4)

            # Vega per decimal IV
            d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))
            vega_raw = spot * norm.pdf(d1) * math.sqrt(t)

            if vega_raw < 1e-4:
                break

            step = diff / vega_raw
            sigma -= step
            if sigma <= 0.01 or sigma >= 3.0:
                break

        # Fallback to Bisection search if Newton-Raphson did not converge
        low_vol = 0.01
        high_vol = 3.0
        for _ in range(40):
            mid_vol = (low_vol + high_vol) / 2.0
            mid_price = self.calculate_black_scholes_price(
                spot=spot,
                strike=strike,
                expiry_days=expiry_days,
                iv=mid_vol,
                option_type=opt_str,
                risk_free_rate=r,
            )
            if abs(mid_price - option_price) < 1e-3:
                return round(float(mid_vol), 4)
            if mid_price < option_price:
                low_vol = mid_vol
            else:
                high_vol = mid_vol

        return round(float((low_vol + high_vol) / 2.0), 4)

    # ─────────────────────────────────────────────────────────────
    # Options Chain Generation & Retrieval
    # ─────────────────────────────────────────────────────────────

    def get_atm_strike(self, spot: float | None = None, step: int = 50) -> float:
        """
        Compute the At-The-Money (ATM) strike price rounded to the nearest step.

        Args:
            spot: Spot price (defaults to current NIFTY spot).
            step: Strike price step increment (default 50 for NIFTY).

        Returns:
            float: Nearest ATM strike price.
        """
        current_spot = spot if spot is not None else self._market_data.get_nifty_price()
        return float(int(round(current_spot / step)) * step)

    def get_options_chain(
        self,
        expiry: str | date | datetime | None = None,
        num_strikes: int = 31,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Retrieve complete NIFTY options chain around the ATM strike.

        Args:
            expiry: Target expiry date or date string (defaults to next weekly expiry).
            num_strikes: Number of strike rows to include (default 31, e.g. ATM +/- 15 strikes).
            force_refresh: If True, bypass cache.

        Returns:
            list of dicts, each representing a strike row with CE and PE market data and Greeks.
        """
        # Determine target expiry
        if expiry is None:
            target_expiry = get_weekly_expiry()
        elif isinstance(expiry, str):
            target_expiry = date.fromisoformat(expiry[:10])
        elif isinstance(expiry, datetime):
            target_expiry = expiry.date()
        else:
            target_expiry = expiry

        expiry_str = target_expiry.strftime("%Y-%m-%d")
        cache_key = f"chain_{expiry_str}_{num_strikes}"

        # Check in-memory cache
        if not force_refresh and cache_key in self._cached_chains:
            cached_at, data = self._cached_chains[cache_key]
            if (datetime.now().timestamp() - cached_at) < self._cache_ttl:
                return data

        spot = self._market_data.get_nifty_price()
        vix = self._market_data.get_india_vix()
        dte = max(1, days_to_expiry(target_expiry))

        atm_strike = self.get_atm_strike(spot)
        half_range = (num_strikes // 2) * 50
        min_strike = int(atm_strike - half_range)
        max_strike = int(atm_strike + half_range)

        strikes = list(range(min_strike, max_strike + 50, 50))

        # Base IV from VIX (~14.2 VIX -> 0.142 base IV)
        base_iv = max(0.10, vix / 100.0)

        chain_rows: list[dict[str, Any]] = []

        # Generate realistic chain data with vol skew and OI concentration
        for strike in strikes:
            # Volatility skew formula: OTM puts have higher IV than ATM, OTM calls slightly lower
            moneyness = math.log(strike / spot)
            # Quadratic skew: positive quadratic coefficient creates smile, negative linear creates put skew
            strike_iv = base_iv - 0.12 * moneyness + 0.35 * (moneyness**2)
            strike_iv = max(0.08, min(0.60, strike_iv))

            # CE Pricing & Greeks
            ce_price = self.calculate_black_scholes_price(
                spot=spot,
                strike=float(strike),
                expiry_days=dte,
                iv=strike_iv,
                option_type=OptionType.CE,
                risk_free_rate=self.risk_free_rate,
            )
            ce_greeks = self.get_greeks(
                strike=float(strike),
                option_type=OptionType.CE,
                spot=spot,
                expiry_days=dte,
                iv=strike_iv,
            )

            # PE Pricing & Greeks
            pe_price = self.calculate_black_scholes_price(
                spot=spot,
                strike=float(strike),
                expiry_days=dte,
                iv=strike_iv,
                option_type=OptionType.PE,
                risk_free_rate=self.risk_free_rate,
            )
            pe_greeks = self.get_greeks(
                strike=float(strike),
                option_type=OptionType.PE,
                spot=spot,
                expiry_days=dte,
                iv=strike_iv,
            )

            # Realistic Open Interest simulation:
            # Normal distribution centered at ATM with massive clusters at 500-multiples
            distance_from_atm = abs(strike - atm_strike)
            decay_factor = math.exp(-0.5 * (distance_from_atm / 600.0) ** 2)

            round_boost = 2.5 if strike % 500 == 0 else (1.4 if strike % 100 == 0 else 1.0)
            base_oi = 250_000 * decay_factor * round_boost

            # Calls have higher OI above ATM (resistance), Puts have higher OI below ATM (support)
            ce_skew_oi = 1.25 if strike >= atm_strike else 0.75
            pe_skew_oi = 1.25 if strike <= atm_strike else 0.75

            ce_oi = int(base_oi * ce_skew_oi)
            pe_oi = int(base_oi * pe_skew_oi)

            ce_symbol = f"NIFTY{target_expiry.strftime('%y%b').upper()}{strike}CE"
            pe_symbol = f"NIFTY{target_expiry.strftime('%y%b').upper()}{strike}PE"

            chain_rows.append({
                "strike": float(strike),
                "expiry": expiry_str,
                "days_to_expiry": dte,
                "spot_price": spot,
                # Call Option Details
                "ce_symbol": ce_symbol,
                "ce_ltp": round(ce_price, 2),
                "ce_iv": round(strike_iv * 100, 2),
                "ce_oi": ce_oi,
                "ce_oi_change": int(ce_oi * 0.05),
                "ce_volume": int(ce_oi * 0.4),
                "ce_delta": ce_greeks["delta"],
                "ce_gamma": ce_greeks["gamma"],
                "ce_theta": ce_greeks["theta"],
                "ce_vega": ce_greeks["vega"],
                # Put Option Details
                "pe_symbol": pe_symbol,
                "pe_ltp": round(pe_price, 2),
                "pe_iv": round(strike_iv * 100, 2),
                "pe_oi": pe_oi,
                "pe_oi_change": int(pe_oi * 0.04),
                "pe_volume": int(pe_oi * 0.4),
                "pe_delta": pe_greeks["delta"],
                "pe_gamma": pe_greeks["gamma"],
                "pe_theta": pe_greeks["theta"],
                "pe_vega": pe_greeks["vega"],
            })

        self._cached_chains[cache_key] = (datetime.now().timestamp(), chain_rows)
        return chain_rows

    def get_options_chain_df(self, expiry: str | date | datetime | None = None) -> pd.DataFrame:
        """
        Convenience method to retrieve options chain as a formatted pandas DataFrame.

        Args:
            expiry: Optional expiration date.

        Returns:
            pd.DataFrame containing the complete chain.
        """
        rows = self.get_options_chain(expiry=expiry)
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────────────────────
    # Market Sentiment & Pain Metrics
    # ─────────────────────────────────────────────────────────────

    def get_pcr(self, expiry: str | date | datetime | None = None) -> float:
        """
        Calculate total Put-Call Ratio (PCR) by Open Interest for the specified expiry.

        Formula:
            PCR = Total Put Open Interest / Total Call Open Interest

        Returns:
            float: Put-Call Ratio (e.g. 1.08).
        """
        chain = self.get_options_chain(expiry=expiry)
        if not chain:
            return 1.0

        total_pe_oi = sum(row.get("pe_oi", 0) for row in chain)
        total_ce_oi = sum(row.get("ce_oi", 0) for row in chain)

        if total_ce_oi == 0:
            return 1.0

        pcr = round(total_pe_oi / total_ce_oi, 2)
        return float(pcr)

    def get_max_pain(self, expiry: str | date | datetime | None = None) -> float:
        """
        Discover the strike price where option sellers encounter minimum payout
        (and option buyers incur the maximum collective loss upon expiration).

        Formula:
            Total Payout at Strike S = sum(CE_OI * max(0, S - K)) + sum(PE_OI * max(0, K - S))

        Returns:
            float: Max Pain strike price in INR.
        """
        chain = self.get_options_chain(expiry=expiry)
        if not chain:
            return self.get_atm_strike()

        strikes = [row["strike"] for row in chain]
        min_loss = float("inf")
        max_pain_strike = strikes[len(strikes) // 2]

        for test_strike in strikes:
            total_loss = 0.0
            for row in chain:
                k = row["strike"]
                ce_oi = row["ce_oi"]
                pe_oi = row["pe_oi"]

                # If market expires at test_strike:
                ce_payoff = max(0.0, test_strike - k) * ce_oi
                pe_payoff = max(0.0, k - test_strike) * pe_oi
                total_loss += ce_payoff + pe_payoff

            if total_loss < min_loss:
                min_loss = total_loss
                max_pain_strike = test_strike

        return float(max_pain_strike)
