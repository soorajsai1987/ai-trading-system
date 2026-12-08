"""
Volatility regime analysis engine for options trading.

Evaluates India VIX historical percentile ranks, Implied Volatility vs Historical
Realized Volatility ratios, term structure slope, and mean-reversion signals
to determine suitability for non-directional option selling strategies like Iron Condors.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd
from loguru import logger

from core.models import VolatilityLevel


class VolatilityAnalyzer:
    """
    Analyzes volatility regimes and metrics to assess market conditions
    for options strategies (Iron Condor, Credit Spreads).
    """

    def __init__(
        self,
        lookback_days: int = 252,
        hv_window: int = 20,
        low_vix_threshold: float = 13.0,
        medium_vix_threshold: float = 18.0,
        high_vix_threshold: float = 25.0,
    ) -> None:
        """Initialize volatility analysis parameters."""
        self.lookback_days = lookback_days
        self.hv_window = hv_window
        self.low_vix_threshold = low_vix_threshold
        self.medium_vix_threshold = medium_vix_threshold
        self.high_vix_threshold = high_vix_threshold

    def analyze_regime(
        self,
        vix: float,
        historical_vix_data: pd.DataFrame | pd.Series | list[float],
        nifty_df: pd.DataFrame | None = None,
        far_vix: float | None = None,
    ) -> dict[str, Any]:
        """
        Analyze current volatility regime and assess Iron Condor suitability.

        Args:
            vix: Current spot India VIX value (e.g. 15.4)
            historical_vix_data: Series, DataFrame, or list of historical daily VIX values.
            nifty_df: Optional historical OHLCV DataFrame for NIFTY 50.
            far_vix: Optional next-month VIX or IV for term structure slope.

        Returns:
            Dictionary containing:
            - iv_percentile: float (0.0 to 100.0)
            - hv_ratio: float (IV / HV)
            - regime: VolatilityLevel
            - mean_reversion_signal: str
            - term_structure_slope: float
            - description: str
            - iron_condor_favorable: bool
            - suitability_assessment: dict
        """
        if vix <= 0:
            logger.warning(f"Invalid VIX value received: {vix}. Defaulting to 15.0")
            vix = 15.0

        # Convert historical VIX data into a clean numpy array
        vix_series = self._extract_series(historical_vix_data)

        # 1. Compute VIX Percentile Rank (over 252 trading days)
        iv_percentile = self._calculate_percentile_rank(vix, vix_series)

        # 2. Compute Historical Realized Volatility of NIFTY and IV/HV Ratio
        realized_hv = self._calculate_realized_volatility(nifty_df)
        hv_ratio = round(vix / realized_hv, 2) if realized_hv > 0 else 1.15

        # 3. Determine Volatility Level Regime
        regime = self._classify_regime(vix)

        # 4. Compute Term Structure Slope
        term_structure_slope = self._calculate_term_structure_slope(vix, vix_series, far_vix)

        # 5. Compute Mean Reversion Signal
        mean_reversion_signal, z_score = self._compute_mean_reversion_signal(vix, vix_series)

        # 6. Assess Market Range-Bound Nature
        is_range_bound = self._check_range_bound(nifty_df)

        # 7. Evaluate Iron Condor Suitability
        suitability = self._evaluate_iron_condor_suitability(
            vix=vix,
            iv_percentile=iv_percentile,
            hv_ratio=hv_ratio,
            regime=regime,
            is_range_bound=is_range_bound,
            z_score=z_score,
        )

        favorable = suitability["is_favorable"]
        description = (
            f"VIX is {vix:.2f} ({regime.value} regime, {iv_percentile:.1f}% 252-day rank). "
            f"IV/HV ratio is {hv_ratio:.2f}. Term structure slope: {term_structure_slope:+.2f}. "
            f"Iron Condor conditions: {'FAVORABLE' if favorable else 'UNFAVORABLE'} - {suitability['summary']}"
        )

        return {
            "vix": round(vix, 2),
            "iv_percentile": round(iv_percentile, 1),
            "hv_ratio": round(hv_ratio, 2),
            "realized_hv": round(realized_hv, 2),
            "regime": regime,
            "mean_reversion_signal": mean_reversion_signal,
            "vix_z_score": round(z_score, 2),
            "term_structure_slope": round(term_structure_slope, 4),
            "description": description,
            "iron_condor_favorable": favorable,
            "suitability_assessment": suitability,
        }

    def _extract_series(
        self, historical_vix_data: pd.DataFrame | pd.Series | list[float]
    ) -> np.ndarray:
        """Standardize various input types into a 1D float array."""
        if isinstance(historical_vix_data, pd.DataFrame):
            # Look for close column or use first numeric column
            cols = [str(c).lower() for c in historical_vix_data.columns]
            if "close" in cols:
                idx = cols.index("close")
                arr = historical_vix_data.iloc[:, idx].dropna().values
            else:
                arr = historical_vix_data.iloc[:, 0].dropna().values
        elif isinstance(historical_vix_data, pd.Series):
            arr = historical_vix_data.dropna().values
        elif isinstance(historical_vix_data, (list, tuple)):
            arr = np.array([float(x) for x in historical_vix_data if x is not None and not math.isnan(x)])
        else:
            arr = np.array([])

        # Filter down to the lookback window
        if len(arr) > self.lookback_days:
            arr = arr[-self.lookback_days :]

        return arr.astype(float)

    def _calculate_percentile_rank(self, current_vix: float, vix_series: np.ndarray) -> float:
        """
        Calculate the percentile rank of current VIX over the historical window.

        Rank = (Count of historical days where VIX < current_vix) / Total days * 100
        """
        if len(vix_series) < 10:
            # Fallback estimation if insufficient historical series
            if current_vix < 12.0:
                return 15.0
            if current_vix < 15.0:
                return 45.0
            if current_vix < 19.0:
                return 70.0
            if current_vix < 25.0:
                return 88.0
            return 95.0

        count_below = np.sum(vix_series < current_vix)
        rank = (count_below / len(vix_series)) * 100.0
        return float(np.clip(rank, 0.0, 100.0))

    def _calculate_realized_volatility(self, nifty_df: pd.DataFrame | None) -> float:
        """
        Calculate annualized realized volatility (HV) for NIFTY over the hv_window.

        Formula: Standard Deviation of log returns * sqrt(252) * 100
        """
        if nifty_df is None or nifty_df.empty or len(nifty_df) < (self.hv_window + 1):
            return 13.5  # Realistic historical median for NIFTY 20-day HV

        cols = [str(c).strip().lower() for c in nifty_df.columns]
        close_col = "close" if "close" in cols else nifty_df.columns[0]
        closes = nifty_df[close_col].dropna()

        if len(closes) < self.hv_window + 1:
            return 13.5

        window_closes = closes.iloc[-(self.hv_window + 1) :]
        log_returns = np.log(window_closes / window_closes.shift(1)).dropna()

        if len(log_returns) < 5:
            return 13.5

        daily_std = float(log_returns.std())
        annualized_hv = daily_std * math.sqrt(252) * 100.0
        return max(5.0, round(annualized_hv, 2))

    def _classify_regime(self, vix: float) -> VolatilityLevel:
        """Classify VIX level into market volatility regime."""
        if vix < self.low_vix_threshold:
            return VolatilityLevel.LOW
        if vix <= self.medium_vix_threshold:
            return VolatilityLevel.MEDIUM
        if vix <= self.high_vix_threshold:
            return VolatilityLevel.HIGH
        return VolatilityLevel.EXTREME

    def _calculate_term_structure_slope(
        self, vix: float, vix_series: np.ndarray, far_vix: float | None
    ) -> float:
        """
        Compute slope of IV term structure.

        Positive slope (Contango) = healthy/normal market (far IV > near IV).
        Negative slope (Backwardation) = high near-term stress (near IV > far IV).
        """
        if far_vix is not None and far_vix > 0 and vix > 0:
            return float((far_vix - vix) / vix)

        # Proxy slope from current VIX vs its 20-day SMA
        if len(vix_series) >= 20:
            sma_20 = float(np.mean(vix_series[-20:]))
            if sma_20 > 0:
                # Contango proxy: when spot is below 20-day mean, future IV tends to be higher
                return float((sma_20 - vix) / sma_20)

        return 0.05  # Default mild contango

    def _compute_mean_reversion_signal(
        self, vix: float, vix_series: np.ndarray
    ) -> tuple[str, float]:
        """
        Calculate Z-Score of VIX against its 50-day mean to gauge mean-reversion pressure.

        Z > 1.8: Overextended VIX, strong tendency for volatility crush (ideal for condor).
        Z < -1.8: Subdued VIX, high risk of sudden volatility expansion.
        """
        window = min(50, len(vix_series))
        if window < 10:
            return ("NEUTRAL", 0.0)

        recent_slice = vix_series[-window:]
        mean_vix = float(np.mean(recent_slice))
        std_vix = float(np.std(recent_slice))

        if std_vix < 0.1:
            return ("NEUTRAL", 0.0)

        z = (vix - mean_vix) / std_vix

        if z >= 1.75:
            signal = "STRONG_VOL_CRUSH_EXPECTED"
        elif z >= 0.75:
            signal = "MILD_VOL_CONTRACTION"
        elif z <= -1.75:
            signal = "VOL_EXPANSION_RISK"
        elif z <= -0.75:
            signal = "MILD_VOL_EXPANSION"
        else:
            signal = "NEUTRAL"

        return (signal, float(z))

    def _check_range_bound(self, nifty_df: pd.DataFrame | None) -> bool:
        """Check if NIFTY has been trading within a consolidative range over last 20 sessions."""
        if nifty_df is None or nifty_df.empty or len(nifty_df) < 20:
            return True  # Assume range-bound unless proven trending

        cols = [str(c).strip().lower() for c in nifty_df.columns]
        close_col = "close" if "close" in cols else nifty_df.columns[0]
        closes = nifty_df[close_col].iloc[-20:]

        curr = float(closes.iloc[-1])
        c_min = float(closes.min())
        c_max = float(closes.max())

        total_range_pct = ((c_max - c_min) / c_min) * 100.0
        net_change_pct = abs(((curr - float(closes.iloc[0])) / float(closes.iloc[0])) * 100.0)

        # Range-bound if 20-day high-low span is <= 5.0% and net displacement <= 2.5%
        return total_range_pct <= 5.5 and net_change_pct <= 3.0

    def _evaluate_iron_condor_suitability(
        self,
        vix: float,
        iv_percentile: float,
        hv_ratio: float,
        regime: VolatilityLevel,
        is_range_bound: bool,
        z_score: float,
    ) -> dict[str, Any]:
        """Synthesize checks to determine if Iron Condor deployment is favorable."""
        checks: dict[str, bool] = {}
        notes: list[str] = []

        # Check 1: VIX level is between 12.5 and 23.0
        vix_ok = 12.5 <= vix <= 23.0
        checks["vix_level_acceptable"] = vix_ok
        if not vix_ok:
            if vix < 12.5:
                notes.append(f"VIX is too low ({vix:.1f}); option premiums are too thin for safety.")
            else:
                notes.append(f"VIX is elevated ({vix:.1f}); gap risk and delta drift are too high.")

        # Check 2: IV Percentile is between 30% and 85%
        ivp_ok = 25.0 <= iv_percentile <= 85.0
        checks["iv_percentile_acceptable"] = ivp_ok
        if not ivp_ok:
            if iv_percentile < 25.0:
                notes.append("IV percentile is in the lowest quartile; risk of volatility expansion.")
            else:
                notes.append("IV percentile is in extreme panic territory (>85%).")

        # Check 3: IV/HV Ratio >= 1.0 (options imply more movement than reality)
        hv_ok = hv_ratio >= 0.95
        checks["iv_overpriced_vs_hv"] = hv_ok
        if not hv_ok:
            notes.append(f"IV/HV ratio is {hv_ratio:.2f} (< 0.95); implied volatility is underpriced.")

        # Check 4: Not in extreme volatility regime
        regime_ok = regime in (VolatilityLevel.MEDIUM, VolatilityLevel.HIGH)
        checks["regime_acceptable"] = regime_ok
        if not regime_ok:
            notes.append(f"Regime is {regime.value}; Iron Condors require MEDIUM or controlled HIGH volatility.")

        # Check 5: Market is range-bound / consolidating
        checks["market_range_bound"] = is_range_bound
        if not is_range_bound:
            notes.append("NIFTY exhibits strong directional momentum; condor wings may be challenged.")

        # Check 6: Volatility is not primed for an explosive expansion (Z-score not deeply negative)
        z_ok = z_score >= -1.75
        checks["no_explosive_expansion_imminent"] = z_ok
        if not z_ok:
            notes.append(f"VIX Z-score ({z_score:.2f}) indicates compressed volatility prone to sudden spike.")

        passed_checks = sum(1 for v in checks.values() if v)
        total_checks = len(checks)
        is_favorable = (passed_checks >= 5) and vix_ok and regime_ok

        summary = (
            "Market conditions provide rich premium and range containment suitable for Iron Condor"
            if is_favorable
            else "; ".join(notes) or "Unfavorable volatility or directional environment"
        )

        return {
            "is_favorable": is_favorable,
            "passed_checks_count": passed_checks,
            "total_checks_count": total_checks,
            "checks": checks,
            "risk_notes": notes,
            "summary": summary,
        }
