"""
Technical analysis engine for equity swing trading.

Calculates technical indicators using pandas-ta and generates weighted multi-factor
signals including trend confirmation, relative strength, resistance breakouts,
volume expansion, and momentum oscillators.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta as ta
from loguru import logger

from core.models import (
    MarketTrend,
    SignalStrength,
    TechnicalAnalysisResult,
    TechnicalSignal,
)


class TechnicalAnalyzer:
    """
    Computes technical indicators and synthesizes discrete technical signals
    into a composite score and trend assessment for equity swing trades.
    """

    def __init__(
        self,
        sma_fast_len: int = 50,
        sma_slow_len: int = 200,
        rsi_len: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        atr_len: int = 14,
        volume_sma_len: int = 20,
    ) -> None:
        """Initialize indicator configuration parameters."""
        self.sma_fast_len = sma_fast_len
        self.sma_slow_len = sma_slow_len
        self.rsi_len = rsi_len
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.atr_len = atr_len
        self.volume_sma_len = volume_sma_len

        # Indicator weights for composite score (must sum to 1.0)
        self.signal_weights: dict[str, float] = {
            "price_above_rising_50sma": 0.20,
            "relative_strength_vs_nifty": 0.15,
            "breakout_above_resistance": 0.15,
            "volume_above_average": 0.15,
            "higher_highs_higher_lows": 0.15,
            "rsi_confirmation": 0.10,
            "macd_confirmation": 0.10,
        }

    def analyze(
        self,
        symbol: str,
        df: pd.DataFrame,
        nifty_df: pd.DataFrame | None = None,
    ) -> TechnicalAnalysisResult:
        """
        Run full technical indicator calculation and signal evaluation.

        Args:
            symbol: Trading symbol (e.g. 'RELIANCE', 'TCS')
            df: OHLCV DataFrame for the stock (must contain open, high, low, close, volume)
            nifty_df: Optional benchmark OHLCV DataFrame for relative strength calculation

        Returns:
            TechnicalAnalysisResult with signals, composite score, trend, support/resistance.
        """
        if df.empty or len(df) < 20:
            logger.warning(f"Insufficient historical bars ({len(df)}) for symbol {symbol}")
            return self._build_empty_result(symbol)

        # Standardize column names to lowercase
        data = df.copy()
        data.columns = [str(c).strip().lower() for c in data.columns]

        required_cols = {"open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(data.columns)
        if missing_cols:
            logger.error(f"Missing required columns in DataFrame for {symbol}: {missing_cols}")
            return self._build_empty_result(symbol)

        # Ensure datetime index or sort by index
        if not data.index.is_monotonic_increasing:
            data = data.sort_index()

        # Compute technical indicators
        indicators = self._compute_indicators(data)

        # Run signal checks
        signals: list[TechnicalSignal] = []

        sig_50sma = self._check_price_above_rising_50sma(data, indicators)
        signals.append(sig_50sma)

        sig_rs = self._check_relative_strength_vs_nifty(data, nifty_df)
        signals.append(sig_rs)

        sig_breakout, resistance_level = self._check_breakout_above_resistance(data)
        signals.append(sig_breakout)

        sig_vol = self._check_volume_above_average(data, indicators)
        signals.append(sig_vol)

        sig_hh_hl, support_level = self._check_higher_highs_higher_lows(data, indicators)
        signals.append(sig_hh_hl)

        sig_rsi = self._check_rsi_confirmation(indicators)
        signals.append(sig_rsi)

        sig_macd = self._check_macd_confirmation(indicators)
        signals.append(sig_macd)

        # Calculate composite score from signals
        overall_score = self._calculate_overall_score(signals)

        # Determine overall trend direction
        trend_direction = self._determine_trend(data, indicators)

        # Extract relative strength metric
        rs_value = sig_rs.value if sig_rs.value != 0.0 else None

        # Volume confirmation flag
        volume_confirmation = sig_vol.signal in (
            SignalStrength.BULLISH,
            SignalStrength.STRONG_BULLISH,
        )

        return TechnicalAnalysisResult(
            symbol=symbol,
            signals=signals,
            overall_score=round(overall_score, 2),
            trend_direction=trend_direction,
            support_level=support_level,
            resistance_level=resistance_level,
            relative_strength_vs_nifty=round(rs_value, 4) if rs_value is not None else None,
            volume_confirmation=volume_confirmation,
        )

    def _compute_indicators(self, data: pd.DataFrame) -> dict[str, pd.Series]:
        """Compute all required indicators using pandas-ta with fallback logic."""
        close = data["close"]
        high = data["high"]
        low = data["low"]
        volume = data["volume"]

        indicators: dict[str, pd.Series] = {}

        # 1. 50 SMA
        try:
            sma_50 = ta.sma(close, length=self.sma_fast_len)
            indicators["sma_50"] = sma_50 if sma_50 is not None else close.rolling(self.sma_fast_len).mean()
        except Exception as exc:
            logger.debug(f"Fallback to rolling SMA(50): {exc}")
            indicators["sma_50"] = close.rolling(self.sma_fast_len).mean()

        # 2. 200 SMA
        try:
            sma_200 = ta.sma(close, length=self.sma_slow_len)
            indicators["sma_200"] = sma_200 if sma_200 is not None else close.rolling(self.sma_slow_len).mean()
        except Exception as exc:
            logger.debug(f"Fallback to rolling SMA(200): {exc}")
            indicators["sma_200"] = close.rolling(self.sma_slow_len).mean()

        # 3. RSI(14)
        try:
            rsi = ta.rsi(close, length=self.rsi_len)
            if rsi is not None:
                indicators["rsi"] = rsi
            else:
                indicators["rsi"] = self._calculate_rsi_fallback(close, self.rsi_len)
        except Exception as exc:
            logger.debug(f"Fallback RSI(14): {exc}")
            indicators["rsi"] = self._calculate_rsi_fallback(close, self.rsi_len)

        # 4. MACD(12, 26, 9)
        try:
            macd_df = ta.macd(close, fast=self.macd_fast, slow=self.macd_slow, signal=self.macd_signal)
            if macd_df is not None and not macd_df.empty:
                indicators["macd_line"] = macd_df.iloc[:, 0]
                indicators["macd_histogram"] = macd_df.iloc[:, 1]
                indicators["macd_signal"] = macd_df.iloc[:, 2]
            else:
                self._compute_macd_fallback(close, indicators)
        except Exception as exc:
            logger.debug(f"Fallback MACD: {exc}")
            self._compute_macd_fallback(close, indicators)

        # 5. ATR(14)
        try:
            atr = ta.atr(high=high, low=low, close=close, length=self.atr_len)
            if atr is not None:
                indicators["atr"] = atr
            else:
                indicators["atr"] = self._calculate_atr_fallback(high, low, close, self.atr_len)
        except Exception as exc:
            logger.debug(f"Fallback ATR: {exc}")
            indicators["atr"] = self._calculate_atr_fallback(high, low, close, self.atr_len)

        # 6. Volume SMA(20)
        try:
            vol_sma = ta.sma(volume, length=self.volume_sma_len)
            indicators["volume_sma"] = vol_sma if vol_sma is not None else volume.rolling(self.volume_sma_len).mean()
        except Exception as exc:
            logger.debug(f"Fallback Volume SMA: {exc}")
            indicators["volume_sma"] = volume.rolling(self.volume_sma_len).mean()

        return indicators

    def _check_price_above_rising_50sma(
        self, data: pd.DataFrame, indicators: dict[str, pd.Series]
    ) -> TechnicalSignal:
        """Check if price is above SMA(50) and SMA(50) has a rising slope."""
        name = "price_above_rising_50sma"
        sma_50 = indicators.get("sma_50")
        if sma_50 is None or sma_50.dropna().empty or len(sma_50.dropna()) < 6:
            return TechnicalSignal(
                name=name,
                value=0.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="Insufficient data to compute 50 SMA slope",
            )

        curr_close = float(data["close"].iloc[-1])
        curr_sma = float(sma_50.iloc[-1])
        prev_sma_5 = float(sma_50.iloc[-6])  # 5 bars ago

        if np.isnan(curr_sma) or np.isnan(prev_sma_5):
            return TechnicalSignal(
                name=name,
                value=0.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="50 SMA value not ready (NaN)",
            )

        slope_pct = ((curr_sma - prev_sma_5) / prev_sma_5) * 100
        price_diff_pct = ((curr_close - curr_sma) / curr_sma) * 100

        if curr_close > curr_sma and slope_pct > 0.2:
            signal = SignalStrength.STRONG_BULLISH if slope_pct > 0.5 else SignalStrength.BULLISH
            strength = min(1.0, 0.7 + (slope_pct / 5.0))
            desc = (
                f"Price {curr_close:.2f} is {price_diff_pct:+.1f}% above rising 50 SMA "
                f"(5-bar slope: {slope_pct:+.2f}%)"
            )
        elif curr_close > curr_sma and slope_pct <= 0:
            signal = SignalStrength.NEUTRAL
            strength = 0.5
            desc = f"Price above 50 SMA ({price_diff_pct:+.1f}%) but 50 SMA slope is flat/declining ({slope_pct:+.2f}%)"
        elif curr_close < curr_sma and slope_pct < -0.2:
            signal = SignalStrength.BEARISH
            strength = 0.3
            desc = f"Price below falling 50 SMA ({price_diff_pct:+.1f}%, slope: {slope_pct:+.2f}%)"
        else:
            signal = SignalStrength.NEUTRAL
            strength = 0.4
            desc = f"Price near 50 SMA ({price_diff_pct:+.1f}%)"

        return TechnicalSignal(
            name=name,
            value=round(price_diff_pct, 2),
            signal=signal,
            strength=round(strength, 2),
            description=desc,
        )

    def _check_relative_strength_vs_nifty(
        self, data: pd.DataFrame, nifty_df: pd.DataFrame | None
    ) -> TechnicalSignal:
        """Compare stock price performance vs benchmark (NIFTY) over lookback window."""
        name = "relative_strength_vs_nifty"
        if nifty_df is None or nifty_df.empty or len(nifty_df) < 20 or len(data) < 20:
            return TechnicalSignal(
                name=name,
                value=0.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="Benchmark NIFTY data not provided or insufficient bars",
            )

        lookback = min(50, len(data) - 1, len(nifty_df) - 1)
        stock_curr = float(data["close"].iloc[-1])
        stock_prev = float(data["close"].iloc[-lookback])
        stock_ret = ((stock_curr - stock_prev) / stock_prev) * 100

        nifty_cols = [str(c).strip().lower() for c in nifty_df.columns]
        close_col = "close" if "close" in nifty_cols else nifty_df.columns[3]
        nifty_curr = float(nifty_df[close_col].iloc[-1])
        nifty_prev = float(nifty_df[close_col].iloc[-lookback])
        nifty_ret = ((nifty_curr - nifty_prev) / nifty_prev) * 100

        rs_spread = stock_ret - nifty_ret  # Excess return in %

        if rs_spread >= 10.0:
            signal = SignalStrength.STRONG_BULLISH
            strength = min(1.0, 0.8 + (rs_spread / 50.0))
            desc = f"Exceptional outperformance vs NIFTY (+{rs_spread:.1f}% excess return over {lookback} bars)"
        elif rs_spread >= 3.0:
            signal = SignalStrength.BULLISH
            strength = 0.75
            desc = f"Outperforming NIFTY (+{rs_spread:.1f}% excess return over {lookback} bars)"
        elif rs_spread >= -3.0:
            signal = SignalStrength.NEUTRAL
            strength = 0.5
            desc = f"Performing in-line with NIFTY ({rs_spread:+.1f}% spread)"
        elif rs_spread >= -10.0:
            signal = SignalStrength.BEARISH
            strength = 0.35
            desc = f"Underperforming NIFTY ({rs_spread:.1f}% excess return)"
        else:
            signal = SignalStrength.STRONG_BEARISH
            strength = 0.2
            desc = f"Severe underperformance vs NIFTY ({rs_spread:.1f}% spread)"

        return TechnicalSignal(
            name=name,
            value=round(rs_spread, 2),
            signal=signal,
            strength=round(strength, 2),
            description=desc,
        )

    def _check_breakout_above_resistance(
        self, data: pd.DataFrame
    ) -> tuple[TechnicalSignal, float | None]:
        """Check if current price has broken out above recent swing resistance."""
        name = "breakout_above_resistance"
        lookback = min(20, len(data) - 1)
        if lookback < 5:
            return (
                TechnicalSignal(
                    name=name,
                    value=0.0,
                    signal=SignalStrength.NEUTRAL,
                    strength=0.5,
                    description="Insufficient bars for resistance breakout detection",
                ),
                None,
            )

        # Resistance is the highest high in the prior lookback window (excluding latest bar)
        prior_highs = data["high"].iloc[-(lookback + 1) : -1]
        resistance = float(prior_highs.max())
        curr_close = float(data["close"].iloc[-1])
        curr_high = float(data["high"].iloc[-1])

        breakout_pct = ((curr_close - resistance) / resistance) * 100

        if curr_close > resistance:
            if breakout_pct >= 1.0:
                signal = SignalStrength.STRONG_BULLISH
                strength = 0.9
                desc = f"Clean breakout above {lookback}-bar resistance ({resistance:.2f}) by +{breakout_pct:.1f}%"
            else:
                signal = SignalStrength.BULLISH
                strength = 0.75
                desc = f"Breaking out above resistance ({resistance:.2f}) at {curr_close:.2f}"
        elif curr_high >= resistance and curr_close < resistance:
            signal = SignalStrength.NEUTRAL
            strength = 0.55
            desc = f"Tested resistance at {resistance:.2f} but closed below ({curr_close:.2f})"
        elif -2.0 <= breakout_pct < 0:
            signal = SignalStrength.NEUTRAL
            strength = 0.6
            desc = f"Consolidating near resistance ({resistance:.2f}), {breakout_pct:+.1f}% below"
        else:
            signal = SignalStrength.BEARISH
            strength = 0.35
            desc = f"Trading {breakout_pct:+.1f}% below resistance ({resistance:.2f})"

        return (
            TechnicalSignal(
                name=name,
                value=round(breakout_pct, 2),
                signal=signal,
                strength=round(strength, 2),
                description=desc,
            ),
            round(resistance, 2),
        )

    def _check_volume_above_average(
        self, data: pd.DataFrame, indicators: dict[str, pd.Series]
    ) -> TechnicalSignal:
        """Check if current bar volume expands meaningfully above its 20-period average."""
        name = "volume_above_average"
        vol_sma = indicators.get("volume_sma")
        if vol_sma is None or vol_sma.dropna().empty:
            return TechnicalSignal(
                name=name,
                value=1.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="Volume SMA not available",
            )

        curr_vol = float(data["volume"].iloc[-1])
        avg_vol = float(vol_sma.iloc[-1])
        curr_close = float(data["close"].iloc[-1])
        prev_close = float(data["close"].iloc[-2]) if len(data) >= 2 else curr_close

        if avg_vol <= 0:
            ratio = 1.0
        else:
            ratio = curr_vol / avg_vol

        is_up_day = curr_close >= prev_close

        if ratio >= 2.0 and is_up_day:
            signal = SignalStrength.STRONG_BULLISH
            strength = 0.95
            desc = f"Institutional accumulation: Volume is {ratio:.1f}x of 20 SMA on an up day"
        elif ratio >= 1.3 and is_up_day:
            signal = SignalStrength.BULLISH
            strength = 0.8
            desc = f"Above-average volume ({ratio:.1f}x) confirming upward momentum"
        elif ratio >= 1.3 and not is_up_day:
            signal = SignalStrength.BEARISH
            strength = 0.3
            desc = f"Heavy selling volume ({ratio:.1f}x of 20 SMA) on a down day"
        elif 0.8 <= ratio < 1.3:
            signal = SignalStrength.NEUTRAL
            strength = 0.5
            desc = f"Average volume ({ratio:.1f}x of 20 SMA)"
        else:
            signal = SignalStrength.NEUTRAL
            strength = 0.4
            desc = f"Subdued volume ({ratio:.1f}x of 20 SMA)"

        return TechnicalSignal(
            name=name,
            value=round(ratio, 2),
            signal=signal,
            strength=round(strength, 2),
            description=desc,
        )

    def _check_higher_highs_higher_lows(
        self, data: pd.DataFrame, indicators: dict[str, pd.Series]
    ) -> tuple[TechnicalSignal, float | None]:
        """Analyze swing structure to verify higher highs and higher lows pattern."""
        name = "higher_highs_higher_lows"
        lookback = min(30, len(data))
        if lookback < 12:
            return (
                TechnicalSignal(
                    name=name,
                    value=0.0,
                    signal=SignalStrength.NEUTRAL,
                    strength=0.5,
                    description="Insufficient bars for swing structure analysis",
                ),
                None,
            )

        subset = data.iloc[-lookback:]
        # Partition the window into two halves to compare prior swing with recent swing
        half = lookback // 2
        p1 = subset.iloc[:half]
        p2 = subset.iloc[half:]

        high_1, low_1 = float(p1["high"].max()), float(p1["low"].min())
        high_2, low_2 = float(p2["high"].max()), float(p2["low"].min())

        is_higher_high = high_2 > high_1
        is_higher_low = low_2 > low_1

        # Fallback support level: recent swing low or 50 SMA
        support_level = round(low_2, 2)
        sma_50 = indicators.get("sma_50")
        if sma_50 is not None and not np.isnan(sma_50.iloc[-1]):
            # If 50 SMA is below price and close to low_2, it reinforces support
            support_level = round(min(low_2, float(sma_50.iloc[-1])), 2)

        if is_higher_high and is_higher_low:
            signal = SignalStrength.STRONG_BULLISH
            strength = 0.85
            desc = (
                f"Bullish price structure: Higher High ({high_2:.1f} > {high_1:.1f}) and "
                f"Higher Low ({low_2:.1f} > {low_1:.1f})"
            )
        elif not is_higher_high and is_higher_low:
            signal = SignalStrength.BULLISH
            strength = 0.65
            desc = f"Ascending structure: Higher Low established ({low_2:.1f} > {low_1:.1f})"
        elif is_higher_high and not is_higher_low:
            signal = SignalStrength.NEUTRAL
            strength = 0.5
            desc = "Expanding range: Higher High but Lower Low detected"
        else:
            signal = SignalStrength.BEARISH
            strength = 0.3
            desc = f"Bearish structure: Lower High ({high_2:.1f} < {high_1:.1f}) and Lower Low ({low_2:.1f} < {low_1:.1f})"

        return (
            TechnicalSignal(
                name=name,
                value=1.0 if (is_higher_high and is_higher_low) else 0.0,
                signal=signal,
                strength=round(strength, 2),
                description=desc,
            ),
            support_level,
        )

    def _check_rsi_confirmation(self, indicators: dict[str, pd.Series]) -> TechnicalSignal:
        """Check if RSI(14) confirms bullish momentum without being dangerously overbought."""
        name = "rsi_confirmation"
        rsi = indicators.get("rsi")
        if rsi is None or rsi.dropna().empty:
            return TechnicalSignal(
                name=name,
                value=50.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="RSI not available",
            )

        curr_rsi = float(rsi.iloc[-1])
        prev_rsi = float(rsi.iloc[-2]) if len(rsi) >= 2 else curr_rsi
        rsi_rising = curr_rsi >= prev_rsi

        if 55.0 <= curr_rsi <= 68.0 and rsi_rising:
            signal = SignalStrength.STRONG_BULLISH
            strength = 0.9
            desc = f"Prime bullish momentum zone: RSI is {curr_rsi:.1f} and rising"
        elif 50.0 <= curr_rsi < 55.0 and rsi_rising:
            signal = SignalStrength.BULLISH
            strength = 0.75
            desc = f"RSI crossed above neutral 50 centerline ({curr_rsi:.1f}) with upward slope"
        elif curr_rsi > 70.0:
            signal = SignalStrength.NEUTRAL
            strength = 0.5
            desc = f"RSI is overbought ({curr_rsi:.1f}); strong trend but risk of pullback"
        elif 40.0 <= curr_rsi < 50.0:
            signal = SignalStrength.NEUTRAL
            strength = 0.45
            desc = f"RSI in neutral-bearish zone ({curr_rsi:.1f})"
        else:
            signal = SignalStrength.BEARISH
            strength = 0.25
            desc = f"Weak momentum: RSI is {curr_rsi:.1f}"

        return TechnicalSignal(
            name=name,
            value=round(curr_rsi, 2),
            signal=signal,
            strength=round(strength, 2),
            description=desc,
        )

    def _check_macd_confirmation(self, indicators: dict[str, pd.Series]) -> TechnicalSignal:
        """Check MACD line vs Signal line and histogram expansion."""
        name = "macd_confirmation"
        macd_line = indicators.get("macd_line")
        macd_signal = indicators.get("macd_signal")
        macd_hist = indicators.get("macd_histogram")

        if macd_line is None or macd_signal is None or macd_hist is None:
            return TechnicalSignal(
                name=name,
                value=0.0,
                signal=SignalStrength.NEUTRAL,
                strength=0.5,
                description="MACD not available",
            )

        curr_m = float(macd_line.iloc[-1])
        curr_s = float(macd_signal.iloc[-1])
        curr_h = float(macd_hist.iloc[-1])
        prev_h = float(macd_hist.iloc[-2]) if len(macd_hist) >= 2 else curr_h

        hist_expanding = curr_h > prev_h

        if curr_m > curr_s and curr_h > 0 and hist_expanding:
            signal = SignalStrength.STRONG_BULLISH
            strength = 0.9
            desc = f"Bullish MACD: Line ({curr_m:.2f}) > Signal ({curr_s:.2f}) with expanding positive histogram"
        elif curr_m > curr_s and curr_h > 0:
            signal = SignalStrength.BULLISH
            strength = 0.75
            desc = f"MACD is positive ({curr_m:.2f} > {curr_s:.2f})"
        elif curr_m > curr_s and curr_h <= 0:
            signal = SignalStrength.NEUTRAL
            strength = 0.55
            desc = "MACD line crossed above signal line below zero"
        elif curr_m < curr_s and hist_expanding:
            signal = SignalStrength.NEUTRAL
            strength = 0.45
            desc = "MACD below signal line but histogram contracting (bearish momentum waning)"
        else:
            signal = SignalStrength.BEARISH
            strength = 0.25
            desc = f"Bearish MACD: Line ({curr_m:.2f}) < Signal ({curr_s:.2f})"

        return TechnicalSignal(
            name=name,
            value=round(curr_h, 3),
            signal=signal,
            strength=round(strength, 2),
            description=desc,
        )

    def _calculate_overall_score(self, signals: list[TechnicalSignal]) -> float:
        """
        Calculate weighted average score (0 to 100) from discrete signals.

        Signal strength mapping:
        - STRONG_BULLISH: 90 - 100
        - BULLISH: 70 - 85
        - NEUTRAL: 45 - 55
        - BEARISH: 20 - 35
        - STRONG_BEARISH: 0 - 15
        """
        signal_map = {s.name: s for s in signals}
        weighted_sum = 0.0
        total_weight = 0.0

        for name, weight in self.signal_weights.items():
            sig = signal_map.get(name)
            if sig is None:
                continue

            if sig.signal == SignalStrength.STRONG_BULLISH:
                base = 90.0 + (sig.strength * 10.0)
            elif sig.signal == SignalStrength.BULLISH:
                base = 70.0 + (sig.strength * 15.0)
            elif sig.signal == SignalStrength.NEUTRAL:
                base = 45.0 + (sig.strength * 10.0)
            elif sig.signal == SignalStrength.BEARISH:
                base = 20.0 + (sig.strength * 15.0)
            else:  # STRONG_BEARISH
                base = 5.0 + (sig.strength * 10.0)

            weighted_sum += base * weight
            total_weight += weight

        if total_weight <= 0:
            return 50.0

        return max(0.0, min(100.0, weighted_sum / total_weight))

    def _determine_trend(self, data: pd.DataFrame, indicators: dict[str, pd.Series]) -> MarketTrend:
        """Classify prevailing trend direction."""
        close = float(data["close"].iloc[-1])
        sma_50 = indicators.get("sma_50")
        sma_200 = indicators.get("sma_200")

        val_50 = float(sma_50.iloc[-1]) if sma_50 is not None and not np.isnan(sma_50.iloc[-1]) else None
        val_200 = float(sma_200.iloc[-1]) if sma_200 is not None and not np.isnan(sma_200.iloc[-1]) else None

        if val_50 is not None and val_200 is not None:
            if close > val_50 > val_200:
                return MarketTrend.TRENDING_UP
            if close < val_50 < val_200:
                return MarketTrend.TRENDING_DOWN
        elif val_50 is not None:
            if close > val_50:
                return MarketTrend.TRENDING_UP
            if close < val_50:
                return MarketTrend.TRENDING_DOWN

        return MarketTrend.SIDEWAYS

    def _build_empty_result(self, symbol: str) -> TechnicalAnalysisResult:
        """Return neutral placeholder result when data is insufficient."""
        return TechnicalAnalysisResult(
            symbol=symbol,
            signals=[],
            overall_score=0.0,
            trend_direction=MarketTrend.SIDEWAYS,
            support_level=None,
            resistance_level=None,
            relative_strength_vs_nifty=None,
            volume_confirmation=False,
        )

    @staticmethod
    def _calculate_rsi_fallback(series: pd.Series, period: int = 14) -> pd.Series:
        """Fallback computation of Relative Strength Index."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        
        # When loss is 0 and gain > 0, RSI is 100; if both 0, 50; else standard formula
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        # Fill where avg_loss == 0 with 100.0 if avg_gain > 0 else 50.0
        rsi = rsi.where(~(avg_loss == 0), np.where(avg_gain > 0, 100.0, 50.0))
        return rsi.fillna(50.0)

    @staticmethod
    def _compute_macd_fallback(series: pd.Series, indicators: dict[str, pd.Series]) -> None:
        """Fallback computation of MACD line, signal, and histogram."""
        ema_fast = series.ewm(span=12, adjust=False).mean()
        ema_slow = series.ewm(span=26, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram = macd_line - signal_line

        indicators["macd_line"] = macd_line
        indicators["macd_signal"] = signal_line
        indicators["macd_histogram"] = histogram

    @staticmethod
    def _calculate_atr_fallback(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Fallback computation of Average True Range."""
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period, min_periods=period).mean()
