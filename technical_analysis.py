"""
Advanced technical-analysis engine for XAU/USD.
Uses a layered ensemble of trend, momentum, breakout, Ichimoku,
regime detection, and volume confirmation.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd


class TechnicalAnalyzer:
    def __init__(self, lookback_period: int = 100):
        self.lookback_period = lookback_period

    def analyze(self, df: pd.DataFrame) -> Dict:
        """Run the full advanced technical-analysis pipeline."""
        if len(df) < self.lookback_period:
            return {"error": "Insufficient data"}

        open_price = df["Open"].values.astype(float)
        close = df["Close"].values.astype(float)
        high = df["High"].values.astype(float)
        low = df["Low"].values.astype(float)
        volume = df["Volume"].values.astype(float)

        moving_averages = self._analyze_moving_averages(close)
        momentum = self._analyze_momentum(high, low, close)
        volatility = self._analyze_volatility(close, high, low)
        trend = self._analyze_trend(high, low, close, volatility["ATR_14"])
        regime = self._analyze_regime(volatility, trend, momentum)
        ichimoku = self._analyze_ichimoku(high, low, close)
        breakout = self._analyze_breakout(high, low, close, volatility)
        patterns = self._analyze_patterns(open_price, high, low, close)
        volume_analysis = self._analyze_volume(volume, close)
        support_resistance = self._analyze_support_resistance(
            high,
            low,
            close,
            volume,
            volatility["ATR_14"],
        )

        multi_timeframe = self._analyze_multi_timeframe(high, low, close)

        return {
            "moving_averages": moving_averages,
            "momentum": momentum,
            "volatility": volatility,
            "trend": trend,
            "regime_analysis": regime,
            "ichimoku": ichimoku,
            "breakout_analysis": breakout,
            "pattern_analysis": patterns,
            "support_resistance": support_resistance,
            "volume_analysis": volume_analysis,
            "multi_timeframe": multi_timeframe,
        }

    def _analyze_moving_averages(self, close: np.ndarray) -> Dict:
        """Trend structure using SMA and EMA alignment."""
        sma_20 = np.mean(close[-20:])
        sma_50 = np.mean(close[-50:])
        sma_100 = np.mean(close[-100:])
        sma_200 = np.mean(close[-200:]) if len(close) >= 200 else np.mean(close)

        ema_9 = self._ema(close, 9)[-1]
        ema_21 = self._ema(close, 21)[-1]
        ema_50 = self._ema(close, 50)[-1]
        ema_100 = self._ema(close, 100)[-1]

        current_price = close[-1]
        bullish_checks = [
            current_price > sma_20,
            current_price > sma_50,
            current_price > sma_200,
            ema_9 > ema_21 > ema_50,
            sma_50 > sma_100,
            sma_100 > sma_200,
        ]
        bearish_checks = [
            current_price < sma_20,
            current_price < sma_50,
            current_price < sma_200,
            ema_9 < ema_21 < ema_50,
            sma_50 < sma_100,
            sma_100 < sma_200,
        ]

        ma_signal_strength = self._score_from_checks(bullish_checks, bearish_checks)

        return {
            "SMA_20": float(sma_20),
            "SMA_50": float(sma_50),
            "SMA_100": float(sma_100),
            "SMA_200": float(sma_200),
            "EMA_9": float(ema_9),
            "EMA_21": float(ema_21),
            "EMA_50": float(ema_50),
            "EMA_100": float(ema_100),
            "current_price": float(current_price),
            "above_SMA20": bool(current_price > sma_20),
            "above_SMA50": bool(current_price > sma_50),
            "above_SMA200": bool(current_price > sma_200),
            "ema_stack_bullish": bool(ema_9 > ema_21 > ema_50),
            "ema_stack_bearish": bool(ema_9 < ema_21 < ema_50),
            "ma_signal_strength": float(ma_signal_strength),
        }

    def _analyze_momentum(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Dict:
        """Momentum ensemble using RSI, MACD, Stochastic, and CCI."""
        rsi = float(self._rsi(close, 14)[-1])
        macd, macd_signal = self._macd(close)
        macd_value = float(macd[-1]) if len(macd) else 0.0
        macd_signal_value = float(macd_signal[-1]) if len(macd_signal) else 0.0
        macd_hist = macd_value - macd_signal_value

        stoch_k, stoch_d = self._stochastic(high, low, close, 14, 3)
        cci = self._cci(high, low, close, 20)

        rsi_component = np.clip((rsi - 50.0) / 18.0, -1.0, 1.0)
        hist_scale = max(np.std(close[-20:]) * 0.25, 1e-6)
        macd_component = np.clip(macd_hist / hist_scale, -1.0, 1.0)
        stoch_component = np.clip(((stoch_k - 50.0) / 35.0), -1.0, 1.0)
        cci_component = np.clip(cci / 150.0, -1.0, 1.0)

        momentum_score = np.clip(
            (rsi_component * 0.35)
            + (macd_component * 0.30)
            + (stoch_component * 0.20)
            + (cci_component * 0.15),
            -1.0,
            1.0,
        )

        return {
            "RSI_14": rsi,
            "RSI_signal": self._interpret_rsi(rsi),
            "MACD": macd_value,
            "MACD_Signal": macd_signal_value,
            "MACD_Histogram": float(macd_hist),
            "MACD_signal": "BULLISH" if macd_hist >= 0 else "BEARISH",
            "Stochastic_K": float(stoch_k),
            "Stochastic_D": float(stoch_d),
            "CCI_20": float(cci),
            "momentum_score": float(momentum_score),
        }

    def _analyze_volatility(
        self,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
    ) -> Dict:
        """Volatility structure with Bollinger, ATR, and squeeze regime."""
        sma_20 = np.mean(close[-20:])
        std_20 = np.std(close[-20:])
        upper = sma_20 + (std_20 * 2.0)
        lower = sma_20 - (std_20 * 2.0)

        atr = self._atr(high, low, close, 14)
        current_price = close[-1]
        bb_range = upper - lower
        bb_position = (current_price - lower) / bb_range if bb_range > 0 else 0.5
        bb_position = float(np.clip(bb_position, 0.0, 1.0))

        keltner_middle = self._ema(close, 20)[-1]
        keltner_upper = keltner_middle + (atr * 1.5)
        keltner_lower = keltner_middle - (atr * 1.5)
        squeeze_on = upper < keltner_upper and lower > keltner_lower

        return {
            "BB_Upper": float(upper),
            "BB_Middle": float(sma_20),
            "BB_Lower": float(lower),
            "BB_Width_Pct": float(bb_range / current_price) if current_price else 0.0,
            "BB_Position": bb_position,
            "ATR_14": float(atr),
            "Normalized_ATR": float(atr / current_price) if current_price else 0.0,
            "Keltner_Upper": float(keltner_upper),
            "Keltner_Lower": float(keltner_lower),
            "Squeeze_On": bool(squeeze_on),
            "Price_at_BB_Upper": bool(current_price >= upper),
            "Price_at_BB_Lower": bool(current_price <= lower),
        }

    def _analyze_trend(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        atr: float,
    ) -> Dict:
        """Trend direction using EMA slope, ADX, DI, and a supertrend-style filter."""
        ema_21 = self._ema(close, 21)
        ema_50 = self._ema(close, 50)
        ema_slope_period = 8
        ema_slope = (
            (ema_21[-1] - ema_21[-1 - ema_slope_period])
            / max(abs(ema_21[-1 - ema_slope_period]), 1e-10)
        )

        adx, plus_di, minus_di = self._adx(high, low, close, 14)
        supertrend_line, supertrend_bias = self._supertrend_like(
            high,
            low,
            close,
            atr,
            multiplier=2.5,
        )
        regression_slope = self._normalized_slope(close[-30:])

        if (
            close[-1] >= ema_21[-1] >= ema_50[-1]
            and plus_di >= minus_di
            and supertrend_bias == "BULLISH"
        ):
            trend_direction = "UPTREND"
        elif (
            close[-1] <= ema_21[-1] <= ema_50[-1]
            and minus_di > plus_di
            and supertrend_bias == "BEARISH"
        ):
            trend_direction = "DOWNTREND"
        else:
            trend_direction = "SIDEWAYS"

        if adx >= 30:
            trend_strength = "STRONG"
        elif adx >= 22:
            trend_strength = "MODERATE"
        else:
            trend_strength = "WEAK"

        trend_score = self._calculate_trend_score(trend_direction, adx, ema_slope, regression_slope)

        return {
            "Trend_Direction": trend_direction,
            "Trend_Strength": trend_strength,
            "Recent_Change": float(close[-1] - close[-20]),
            "ADX": float(adx),
            "PLUS_DI": float(plus_di),
            "MINUS_DI": float(minus_di),
            "EMA21_Slope": float(ema_slope),
            "Regression_Slope": float(regression_slope),
            "Supertrend_Line": float(supertrend_line),
            "Supertrend_Bias": supertrend_bias,
            "trend_score": float(trend_score),
        }

    def _analyze_regime(self, volatility: Dict, trend: Dict, momentum: Dict) -> Dict:
        """Detect whether market favors trend following or mean reversion."""
        adx = trend.get("ADX", 20.0)
        normalized_atr = volatility.get("Normalized_ATR", 0.01)
        squeeze_on = volatility.get("Squeeze_On", False)
        momentum_score = abs(momentum.get("momentum_score", 0.0))

        if squeeze_on and adx > 22:
            regime = "BREAKOUT_SETUP"
            regime_score = 0.82
        elif adx > 25 and momentum_score > 0.35:
            regime = "TRENDING"
            regime_score = 0.78
        elif adx < 18 and normalized_atr < 0.012:
            regime = "MEAN_REVERSION"
            regime_score = 0.42
        else:
            regime = "TRANSITION"
            regime_score = 0.60

        return {
            "Market_Regime": regime,
            "regime_score": float(regime_score),
            "trend_friendly": bool(regime in {"BREAKOUT_SETUP", "TRENDING", "TRANSITION"}),
        }

    def _analyze_ichimoku(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
    ) -> Dict:
        """Ichimoku cloud trend filter."""
        tenkan = (np.max(high[-9:]) + np.min(low[-9:])) / 2.0
        kijun = (np.max(high[-26:]) + np.min(low[-26:])) / 2.0
        span_a = (tenkan + kijun) / 2.0
        span_b = (np.max(high[-52:]) + np.min(low[-52:])) / 2.0

        if close[-1] > max(span_a, span_b) and tenkan >= kijun:
            cloud_bias = "BULLISH"
            cloud_score = 0.85
        elif close[-1] < min(span_a, span_b) and tenkan <= kijun:
            cloud_bias = "BEARISH"
            cloud_score = 0.15
        else:
            cloud_bias = "NEUTRAL"
            cloud_score = 0.50

        return {
            "Tenkan": float(tenkan),
            "Kijun": float(kijun),
            "Span_A": float(span_a),
            "Span_B": float(span_b),
            "Cloud_Bias": cloud_bias,
            "cloud_score": float(cloud_score),
        }

    def _analyze_breakout(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volatility: Dict,
    ) -> Dict:
        """Breakout and compression analysis with Donchian channels."""
        donchian_upper = float(np.max(high[-20:]))
        donchian_lower = float(np.min(low[-20:]))
        current_price = float(close[-1])
        atr = max(volatility.get("ATR_14", 1.0), 1e-6)
        bb_width_pct = volatility.get("BB_Width_Pct", 0.03)

        upper_break_distance = (current_price - donchian_upper) / atr
        lower_break_distance = (donchian_lower - current_price) / atr

        if current_price >= donchian_upper:
            breakout_bias = "BULLISH"
            breakout_score = 0.86
        elif current_price <= donchian_lower:
            breakout_bias = "BEARISH"
            breakout_score = 0.14
        else:
            breakout_bias = "NEUTRAL"
            breakout_score = 0.50

        compression_score = float(np.clip(1.0 - (bb_width_pct / 0.05), 0.0, 1.0))

        return {
            "Donchian_Upper_20": donchian_upper,
            "Donchian_Lower_20": donchian_lower,
            "Breakout_Bias": breakout_bias,
            "breakout_score": float(breakout_score),
            "Compression_Score": compression_score,
            "Upper_Break_Distance_ATR": float(upper_break_distance),
            "Lower_Break_Distance_ATR": float(lower_break_distance),
        }

    def _analyze_patterns(
        self,
        open_price: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
    ) -> Dict:
        """Simple candlestick and swing-structure confirmation."""
        higher_highs = high[-1] > high[-2] > high[-3]
        higher_lows = low[-1] > low[-2] > low[-3]
        lower_highs = high[-1] < high[-2] < high[-3]
        lower_lows = low[-1] < low[-2] < low[-3]

        bullish_engulfing = (
            close[-1] > open_price[-1]
            and close[-2] < open_price[-2]
            and close[-1] >= open_price[-2]
            and open_price[-1] <= close[-2]
        )
        bearish_engulfing = (
            close[-1] < open_price[-1]
            and close[-2] > open_price[-2]
            and close[-1] <= open_price[-2]
            and open_price[-1] >= close[-2]
        )

        candle_range = max(high[-1] - low[-1], 1e-6)
        lower_wick = min(open_price[-1], close[-1]) - low[-1]
        upper_wick = high[-1] - max(open_price[-1], close[-1])

        bullish_rejection = lower_wick / candle_range > 0.45 and close[-1] > open_price[-1]
        bearish_rejection = upper_wick / candle_range > 0.45 and close[-1] < open_price[-1]

        bullish_checks = [higher_highs, higher_lows, bullish_engulfing, bullish_rejection]
        bearish_checks = [lower_highs, lower_lows, bearish_engulfing, bearish_rejection]
        pattern_score = self._score_from_checks(bullish_checks, bearish_checks)

        if pattern_score >= 0.62:
            pattern_bias = "BULLISH"
        elif pattern_score <= 0.38:
            pattern_bias = "BEARISH"
        else:
            pattern_bias = "NEUTRAL"

        return {
            "Higher_Highs": bool(higher_highs),
            "Higher_Lows": bool(higher_lows),
            "Lower_Highs": bool(lower_highs),
            "Lower_Lows": bool(lower_lows),
            "Bullish_Engulfing": bool(bullish_engulfing),
            "Bearish_Engulfing": bool(bearish_engulfing),
            "Bullish_Rejection": bool(bullish_rejection),
            "Bearish_Rejection": bool(bearish_rejection),
            "Pattern_Bias": pattern_bias,
            "pattern_score": float(pattern_score),
        }

    def _analyze_support_resistance(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        atr: float,
    ) -> Dict:
        """Support and resistance using pivots, swings, VWAP, and fibs."""
        pivot = (high[-1] + low[-1] + close[-1]) / 3.0
        r1 = (2.0 * pivot) - low[-1]
        r2 = pivot + (high[-1] - low[-1])
        s1 = (2.0 * pivot) - high[-1]
        s2 = pivot - (high[-1] - low[-1])

        recent_high = np.max(high[-30:])
        recent_low = np.min(low[-30:])
        swing_range = max(recent_high - recent_low, 1e-6)
        fib_38 = recent_high - (swing_range * 0.382)
        fib_61 = recent_high - (swing_range * 0.618)

        current_price = close[-1]
        atr_safe = max(float(atr), 1e-6)
        vwap = self._vwap(high, low, close, volume)

        support_zone = float(np.mean([s1, s2, recent_low, fib_61]))
        resistance_zone = float(np.mean([r1, r2, recent_high, fib_38]))
        optimal_buy_zone = float(np.clip((support_zone * 0.70) + (vwap * 0.30), support_zone, pivot))
        optimal_sell_zone = float(
            np.clip((resistance_zone * 0.70) + (vwap * 0.30), pivot, resistance_zone)
        )

        return {
            "Pivot": float(pivot),
            "Resistance_1": float(r1),
            "Resistance_2": float(r2),
            "Support_1": float(s1),
            "Support_2": float(s2),
            "Recent_High_30": float(recent_high),
            "Recent_Low_30": float(recent_low),
            "Fib_38_2": float(fib_38),
            "Fib_61_8": float(fib_61),
            "VWAP": float(vwap),
            "Support_Zone": support_zone,
            "Resistance_Zone": resistance_zone,
            "Optimal_Buy_Zone": optimal_buy_zone,
            "Optimal_Sell_Zone": optimal_sell_zone,
            "Current_Price": float(current_price),
            "Distance_to_R1": float(r1 - current_price),
            "Distance_to_S1": float(current_price - s1),
            "Support_Distance_ATR": float((current_price - support_zone) / atr_safe),
            "Resistance_Distance_ATR": float((resistance_zone - current_price) / atr_safe),
        }

    def _analyze_volume(self, volume: np.ndarray, close: np.ndarray) -> Dict:
        """Volume confirmation using participation, OBV, and VWAP slope."""
        avg_volume = np.mean(volume[-20:])
        current_volume = volume[-1]
        volume_ratio = current_volume / max(avg_volume, 1e-6)

        if volume_ratio > 1.25:
            volume_trend = "HIGH"
        elif volume_ratio < 0.85:
            volume_trend = "LOW"
        else:
            volume_trend = "NORMAL"

        price_change = close[-1] - close[-2]
        obv = self._obv(close, volume)
        obv_slope = self._normalized_slope(obv[-20:])

        if price_change > 0 and obv_slope >= 0:
            volume_bias = "BULLISH"
        elif price_change < 0 and obv_slope <= 0:
            volume_bias = "BEARISH"
        else:
            volume_bias = "NEUTRAL"

        volume_score = float(
            np.clip((volume_ratio * 0.40) + ((abs(obv_slope) * 15.0) * 0.60), 0.0, 1.0)
        )

        return {
            "Current_Volume": float(current_volume),
            "Average_Volume_20": float(avg_volume),
            "Volume_Trend": volume_trend,
            "Volume_Bias": volume_bias,
            "Volume_Ratio": float(volume_ratio),
            "OBV": float(obv[-1]),
            "OBV_Slope": float(obv_slope),
            "volume_score": volume_score,
        }

    def _analyze_multi_timeframe(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
    ) -> Dict:
        """Bias check across compressed windows from the same stream."""
        fast_bias = self._simple_bias(close[-24:], 8, 21)
        medium_bias = self._simple_bias(close[-72:], 13, 34)
        slow_bias = self._simple_bias(close[-120:], 21, 55)

        bullish_votes = sum(bias == "BULLISH" for bias in [fast_bias, medium_bias, slow_bias])
        bearish_votes = sum(bias == "BEARISH" for bias in [fast_bias, medium_bias, slow_bias])

        if bullish_votes >= 2:
            bias = "BULLISH"
            score = 0.82
        elif bearish_votes >= 2:
            bias = "BEARISH"
            score = 0.18
        else:
            bias = "MIXED"
            score = 0.50

        return {
            "Fast_Bias": fast_bias,
            "Medium_Bias": medium_bias,
            "Slow_Bias": slow_bias,
            "Consensus_Bias": bias,
            "consensus_score": float(score),
        }

    def _rsi(self, data: np.ndarray, period: int) -> np.ndarray:
        """Relative Strength Index."""
        delta = np.diff(data)
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)

        avg_gain = np.mean(gain[-period:])
        avg_loss = np.mean(loss[-period:])
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100.0 - (100.0 / (1.0 + rs))

        return np.array([rsi])

    def _macd(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """MACD line and signal line."""
        ema_12 = self._ema(data, 12)
        ema_26 = self._ema(data, 26)
        macd = ema_12 - ema_26
        macd_signal = self._ema(macd, 9)

        return macd, macd_signal

    def _stochastic(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        k_period: int,
        d_period: int,
    ) -> Tuple[float, float]:
        """Stochastic oscillator."""
        lowest_low = np.min(low[-k_period:])
        highest_high = np.max(high[-k_period:])
        if highest_high == lowest_low:
            k_value = 50.0
        else:
            k_value = ((close[-1] - lowest_low) / (highest_high - lowest_low)) * 100.0

        k_series = []
        for index in range(len(close) - d_period, len(close)):
            start = max(0, index - k_period + 1)
            local_low = np.min(low[start:index + 1])
            local_high = np.max(high[start:index + 1])
            if local_high == local_low:
                k_series.append(50.0)
            else:
                k_series.append(((close[index] - local_low) / (local_high - local_low)) * 100.0)

        d_value = float(np.mean(k_series))
        return float(k_value), d_value

    def _cci(self, high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> float:
        """Commodity Channel Index."""
        typical_price = (high + low + close) / 3.0
        recent_tp = typical_price[-period:]
        sma_tp = np.mean(recent_tp)
        mean_deviation = np.mean(np.abs(recent_tp - sma_tp)) + 1e-10
        return float((recent_tp[-1] - sma_tp) / (0.015 * mean_deviation))

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """Exponential moving average."""
        multiplier = 2.0 / (period + 1.0)
        ema = np.zeros(len(data))
        ema[0] = data[0]

        for index in range(1, len(data)):
            ema[index] = (data[index] * multiplier) + (ema[index - 1] * (1.0 - multiplier))

        return ema

    def _atr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> float:
        """Average true range."""
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]
        true_range = np.maximum.reduce(
            [
                high - low,
                np.abs(high - prev_close),
                np.abs(low - prev_close),
            ]
        )
        return float(np.mean(true_range[-period:]))

    def _adx(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int,
    ) -> Tuple[float, float, float]:
        """Approximate ADX using rolling means."""
        up_move = high[1:] - high[:-1]
        down_move = low[:-1] - low[1:]

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        prev_close = close[:-1]
        true_range = np.maximum.reduce(
            [
                high[1:] - low[1:],
                np.abs(high[1:] - prev_close),
                np.abs(low[1:] - prev_close),
            ]
        )

        atr = self._rolling_mean(true_range, period)
        plus_dm_smooth = self._rolling_mean(plus_dm, period)
        minus_dm_smooth = self._rolling_mean(minus_dm, period)

        plus_di = 100.0 * (plus_dm_smooth / (atr + 1e-10))
        minus_di = 100.0 * (minus_dm_smooth / (atr + 1e-10))
        dx = 100.0 * (np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10))
        adx = self._rolling_mean(dx, period)

        adx_value = float(adx[-1]) if len(adx) else 20.0
        plus_di_value = float(plus_di[-1]) if len(plus_di) else 0.0
        minus_di_value = float(minus_di[-1]) if len(minus_di) else 0.0

        return adx_value, plus_di_value, minus_di_value

    def _supertrend_like(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        atr: float,
        multiplier: float,
    ) -> Tuple[float, str]:
        """Lightweight supertrend-style direction filter."""
        hl2 = (high[-1] + low[-1]) / 2.0
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)

        if close[-1] > upper_band:
            return float(lower_band), "BULLISH"
        if close[-1] < lower_band:
            return float(upper_band), "BEARISH"

        if close[-1] >= self._ema(close, 21)[-1]:
            return float(lower_band), "BULLISH"
        return float(upper_band), "BEARISH"

    def _vwap(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
    ) -> float:
        """Volume weighted average price."""
        typical_price = (high + low + close) / 3.0
        volume_sum = np.sum(volume[-50:])
        if volume_sum <= 0:
            return float(close[-1])
        return float(np.sum(typical_price[-50:] * volume[-50:]) / volume_sum)

    def _obv(self, close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """On-balance volume."""
        obv = np.zeros(len(close))
        for index in range(1, len(close)):
            if close[index] > close[index - 1]:
                obv[index] = obv[index - 1] + volume[index]
            elif close[index] < close[index - 1]:
                obv[index] = obv[index - 1] - volume[index]
            else:
                obv[index] = obv[index - 1]
        return obv

    def _rolling_mean(self, data: np.ndarray, period: int) -> np.ndarray:
        """Rolling mean helper that always returns at least one value."""
        if len(data) == 0:
            return np.array([0.0])
        if len(data) < period:
            return np.array([float(np.mean(data))])
        weights = np.ones(period) / period
        return np.convolve(data, weights, mode="valid")

    def _normalized_slope(self, data: np.ndarray) -> float:
        """Slope normalized by price level for comparability."""
        if len(data) < 2:
            return 0.0
        x_axis = np.arange(len(data))
        slope = np.polyfit(x_axis, data, 1)[0]
        return float(slope / max(abs(data[-1]), 1e-10))

    def _simple_bias(self, close: np.ndarray, fast_period: int, slow_period: int) -> str:
        """Fast bias helper used by multi-timeframe consensus."""
        if len(close) < slow_period:
            return "MIXED"
        fast = self._ema(close, fast_period)[-1]
        slow = self._ema(close, slow_period)[-1]
        if close[-1] > fast > slow:
            return "BULLISH"
        if close[-1] < fast < slow:
            return "BEARISH"
        return "MIXED"

    def _interpret_rsi(self, rsi: float) -> str:
        if rsi > 70:
            return "OVERBOUGHT"
        if rsi < 30:
            return "OVERSOLD"
        if rsi >= 50:
            return "BULLISH"
        return "BEARISH"

    def _score_from_checks(self, bullish_checks, bearish_checks) -> float:
        """Convert bullish and bearish boolean checks into a 0-1 score."""
        bullish = sum(bool(item) for item in bullish_checks) / max(len(bullish_checks), 1)
        bearish = sum(bool(item) for item in bearish_checks) / max(len(bearish_checks), 1)
        raw_score = 0.5 + ((bullish - bearish) / 2.0)
        return float(np.clip(raw_score, 0.0, 1.0))

    def _calculate_trend_score(
        self,
        trend_direction: str,
        adx: float,
        ema_slope: float,
        regression_slope: float,
    ) -> float:
        """Normalize trend quality to a 0-1 score."""
        if trend_direction == "UPTREND":
            direction_bias = 1.0
        elif trend_direction == "DOWNTREND":
            direction_bias = -1.0
        else:
            direction_bias = 0.0

        adx_component = np.clip(adx / 40.0, 0.0, 1.0)
        slope_component = np.clip((abs(ema_slope) * 300.0) + (abs(regression_slope) * 450.0), 0.0, 1.0)
        directional_strength = (adx_component * 0.60) + (slope_component * 0.40)

        return float(np.clip(0.5 + ((direction_bias * directional_strength) / 2.0), 0.0, 1.0))
