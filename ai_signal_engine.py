"""
AI signal engine for XAU/USD.
Uses an advanced technical ensemble plus a separate fundamental forecast layer.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import config as user_config
except ImportError:  # pragma: no cover - safe fallback for standalone use
    user_config = None


class SignalStrength(Enum):
    VERY_STRONG = 5
    STRONG = 4
    MODERATE = 3
    WEAK = 2
    VERY_WEAK = 1


@dataclass
class Signal:
    direction: str
    confidence: float
    strength: SignalStrength
    entry_price: float
    stop_loss: float
    take_profit: float
    reasoning: List[str]
    technical_score: float
    fundamental_score: float
    risk_reward_ratio: float
    should_send: bool
    signal_quality: float
    optimal_entry_price: float
    combined_score: float


class AISignalEngine:
    def __init__(self):
        self.weights = getattr(
            user_config,
            "AI_WEIGHTS",
            {
                "technical": 0.50,
                "fundamental": 0.30,
                "sentiment": 0.15,
                "volatility": 0.05,
            },
        )
        self.technical_ensemble_weights = getattr(
            user_config,
            "TECHNICAL_ENSEMBLE_WEIGHTS",
            {
                "moving_averages": 0.16,
                "momentum": 0.18,
                "trend": 0.20,
                "ichimoku": 0.12,
                "breakout": 0.12,
                "pattern": 0.08,
                "volume": 0.07,
                "regime": 0.07,
            },
        )
        self.thresholds = getattr(
            user_config,
            "SIGNAL_THRESHOLDS",
            {
                "strong_buy": 0.74,
                "buy": 0.62,
                "hold": 0.50,
                "sell": 0.38,
                "strong_sell": 0.26,
            },
        )
        self.atr_multiplier_sl = getattr(user_config, "STOP_LOSS_ATR_MULTIPLIER", 1.4)
        self.atr_multiplier_tp = getattr(user_config, "TAKE_PROFIT_ATR_MULTIPLIER", 2.8)
        self.min_actionable_confidence = getattr(
            user_config,
            "ACTIONABLE_SIGNAL_CONFIDENCE",
            88.0,
        )
        self.min_signal_quality = getattr(user_config, "MIN_SIGNAL_QUALITY", 0.70)
        self.min_risk_reward_ratio = getattr(user_config, "MIN_RISK_REWARD_RATIO", 1.80)
        self.max_entry_distance_atr = getattr(user_config, "MAX_ENTRY_DISTANCE_ATR", 0.35)

    def generate_signal(
        self,
        technical_data: Dict,
        fundamental_data: Dict,
        current_price: float,
    ) -> Signal:
        """Generate a conservative trade signal from technical and fundamental layers."""
        if technical_data.get("error"):
            return self._build_hold_signal(current_price, [technical_data["error"]])

        technical_score = self._calculate_technical_score(technical_data)
        fundamental_score = self._calculate_fundamental_score(fundamental_data)
        sentiment_score = self._calculate_sentiment_score(fundamental_data)
        volatility_score = self._calculate_volatility_score(technical_data)

        combined_score = (
            technical_score * self.weights["technical"]
            + fundamental_score * self.weights["fundamental"]
            + sentiment_score * self.weights["sentiment"]
            + volatility_score * self.weights["volatility"]
        )

        raw_direction, directional_edge = self._determine_direction_and_edge(combined_score)
        optimal_entry_price = self._calculate_optimal_entry(raw_direction, technical_data, current_price)
        stop_loss, take_profit = self._calculate_trade_levels(
            raw_direction,
            optimal_entry_price,
            technical_data,
        )
        risk_reward_ratio = self._calculate_risk_reward_ratio(optimal_entry_price, stop_loss, take_profit)
        entry_quality = self._calculate_entry_quality(
            raw_direction,
            current_price,
            optimal_entry_price,
            technical_data,
        )
        confluence_score = self._calculate_confluence_score(
            raw_direction,
            technical_data,
            fundamental_data,
            technical_score,
            fundamental_score,
            sentiment_score,
        )
        signal_quality = self._calculate_signal_quality(entry_quality, confluence_score, risk_reward_ratio)
        confidence = self._calculate_confidence(
            directional_edge,
            entry_quality,
            confluence_score,
            signal_quality,
        )
        should_send, hold_reason = self._is_actionable(
            raw_direction,
            confidence,
            signal_quality,
            risk_reward_ratio,
            current_price,
            optimal_entry_price,
            technical_data,
            fundamental_data,
        )

        final_direction = raw_direction if should_send else "HOLD"
        final_entry = current_price if should_send else optimal_entry_price
        if final_direction == "HOLD":
            stop_loss = current_price
            take_profit = current_price
            risk_reward_ratio = 0.0

        reasoning = self._generate_reasoning(
            technical_score=technical_score,
            fundamental_score=fundamental_score,
            sentiment_score=sentiment_score,
            technical_data=technical_data,
            fundamental_data=fundamental_data,
            raw_direction=raw_direction,
            final_direction=final_direction,
            should_send=should_send,
            confidence=confidence,
            signal_quality=signal_quality,
            confluence_score=confluence_score,
            risk_reward_ratio=risk_reward_ratio,
            current_price=current_price,
            optimal_entry_price=optimal_entry_price,
            hold_reason=hold_reason,
        )
        strength = self._determine_signal_strength(confidence if should_send else 45.0)

        return Signal(
            direction=final_direction,
            confidence=confidence,
            strength=strength,
            entry_price=final_entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reasoning=reasoning,
            technical_score=technical_score,
            fundamental_score=fundamental_score,
            risk_reward_ratio=risk_reward_ratio,
            should_send=should_send,
            signal_quality=signal_quality,
            optimal_entry_price=optimal_entry_price,
            combined_score=combined_score,
        )

    def _calculate_technical_score(self, technical_data: Dict) -> float:
        """Calculate directional technical score (0-1) from ensemble layers."""
        moving_averages = technical_data.get("moving_averages", {})
        momentum = technical_data.get("momentum", {})
        trend = technical_data.get("trend", {})
        ichimoku = technical_data.get("ichimoku", {})
        breakout = technical_data.get("breakout_analysis", {})
        patterns = technical_data.get("pattern_analysis", {})
        volume = technical_data.get("volume_analysis", {})
        regime = technical_data.get("regime_analysis", {})
        multi_timeframe = technical_data.get("multi_timeframe", {})

        components = {
            "moving_averages": moving_averages.get("ma_signal_strength", 0.5),
            "momentum": (momentum.get("momentum_score", 0.0) + 1.0) / 2.0,
            "trend": trend.get("trend_score", 0.5),
            "ichimoku": ichimoku.get("cloud_score", 0.5),
            "breakout": breakout.get("breakout_score", 0.5),
            "pattern": patterns.get("pattern_score", 0.5),
            "volume": self._directional_volume_score(volume),
            "regime": self._regime_alignment_score(regime, multi_timeframe),
        }
        components["regime"] = (components["regime"] * 0.6) + (multi_timeframe.get("consensus_score", 0.5) * 0.4)

        weighted_score = 0.0
        total_weight = 0.0
        for key, value in components.items():
            weight = self.technical_ensemble_weights.get(key, 0.0)
            weighted_score += value * weight
            total_weight += weight

        if total_weight <= 0:
            return 0.5
        return float(np.clip(weighted_score / total_weight, 0.0, 1.0))

    def _calculate_fundamental_score(self, fundamental_data: Dict) -> float:
        """Calculate normalized gold-specific fundamental score (0-1)."""
        econ_data = fundamental_data.get("economic_indicators", {})
        geo_data = fundamental_data.get("geopolitical_risk", {})
        fed_data = fundamental_data.get("fed_sentiment", {})
        forecast = fundamental_data.get("fundamental_forecast", {})

        gold_headwinds = econ_data.get("gold_headwinds", 0)
        gold_tailwinds = econ_data.get("gold_tailwinds", 0)
        econ_score = np.clip(((gold_tailwinds - gold_headwinds) / 3.0 + 1.0) / 2.0, 0.0, 1.0)

        geo_score = np.clip(geo_data.get("overall_geopolitical_risk", 0.5), 0.0, 1.0)

        fed_stance = fed_data.get("policy_stance", "NEUTRAL")
        if fed_stance == "DOVISH":
            fed_score = 0.68
        elif fed_stance == "HAWKISH":
            fed_score = 0.32
        else:
            fed_score = 0.50

        forecast_bias = forecast.get("forecast_bias", "NEUTRAL")
        if forecast_bias == "BULLISH":
            forecast_score = 0.72
        elif forecast_bias == "BEARISH":
            forecast_score = 0.28
        else:
            forecast_score = 0.50

        score = (econ_score * 0.35) + (geo_score * 0.20) + (fed_score * 0.15) + (forecast_score * 0.30)
        return float(np.clip(score, 0.0, 1.0))

    def _calculate_sentiment_score(self, fundamental_data: Dict) -> float:
        """Calculate gold-specific news sentiment score (0-1)."""
        news_data = fundamental_data.get("news_sentiment", {})
        gold_bias = news_data.get("gold_bias_score", 0.0)
        return float(np.clip((gold_bias + 1.0) / 2.0, 0.0, 1.0))

    def _calculate_volatility_score(self, technical_data: Dict) -> float:
        """Assess whether volatility regime is suitable for entries."""
        volatility_data = technical_data.get("volatility", {})
        breakout = technical_data.get("breakout_analysis", {})
        bb_width_pct = volatility_data.get("BB_Width_Pct", 0.03)
        compression_score = breakout.get("Compression_Score", 0.5)

        if 0.010 <= bb_width_pct <= 0.055:
            base_score = 0.72
        elif bb_width_pct < 0.010:
            base_score = 0.46
        else:
            base_score = 0.56

        return float(np.clip((base_score * 0.70) + (compression_score * 0.30), 0.0, 1.0))

    def _determine_direction_and_edge(self, combined_score: float) -> Tuple[str, float]:
        """Direction is based on score bands; edge measures directional conviction."""
        if combined_score >= self.thresholds["strong_buy"]:
            return "BUY", combined_score
        if combined_score >= self.thresholds["buy"]:
            return "BUY", combined_score
        if combined_score <= self.thresholds["strong_sell"]:
            return "SELL", 1.0 - combined_score
        if combined_score <= self.thresholds["sell"]:
            return "SELL", 1.0 - combined_score
        return "HOLD", 0.50

    def _calculate_optimal_entry(self, direction: str, technical_data: Dict, current_price: float) -> float:
        """Compute preferred entry zone instead of blindly chasing price."""
        if direction == "HOLD":
            return float(current_price)

        levels = technical_data.get("support_resistance", {})
        volatility = technical_data.get("volatility", {})
        atr = volatility.get("ATR_14", 10.0)
        bb_middle = volatility.get("BB_Middle", current_price)
        vwap = levels.get("VWAP", current_price)

        if direction == "BUY":
            support_zone = levels.get("Optimal_Buy_Zone", current_price - (atr * 0.25))
            entry = (support_zone * 0.55) + (bb_middle * 0.20) + (vwap * 0.25)
            return float(min(current_price, entry + (atr * 0.08)))

        resistance_zone = levels.get("Optimal_Sell_Zone", current_price + (atr * 0.25))
        entry = (resistance_zone * 0.55) + (bb_middle * 0.20) + (vwap * 0.25)
        return float(max(current_price, entry - (atr * 0.08)))

    def _calculate_trade_levels(
        self,
        direction: str,
        entry_price: float,
        technical_data: Dict,
    ) -> Tuple[float, float]:
        """Set stops and targets around structure and ATR."""
        if direction == "HOLD":
            return entry_price, entry_price

        levels = technical_data.get("support_resistance", {})
        volatility = technical_data.get("volatility", {})
        atr = volatility.get("ATR_14", 10.0)

        if direction == "BUY":
            support_1 = levels.get("Support_1", entry_price - (atr * self.atr_multiplier_sl))
            support_2 = levels.get("Support_2", support_1 - atr)
            resistance_1 = levels.get("Resistance_1", entry_price + (atr * self.atr_multiplier_tp))
            resistance_2 = levels.get("Resistance_2", resistance_1 + atr)
            stop_loss = min(entry_price - (atr * self.atr_multiplier_sl), support_2 - (atr * 0.15))
            take_profit = max(entry_price + (atr * self.atr_multiplier_tp), resistance_2)
            return float(stop_loss), float(take_profit)

        resistance_1 = levels.get("Resistance_1", entry_price + (atr * self.atr_multiplier_sl))
        resistance_2 = levels.get("Resistance_2", resistance_1 + atr)
        support_1 = levels.get("Support_1", entry_price - (atr * self.atr_multiplier_tp))
        support_2 = levels.get("Support_2", support_1 - atr)
        stop_loss = max(entry_price + (atr * self.atr_multiplier_sl), resistance_2 + (atr * 0.15))
        take_profit = min(entry_price - (atr * self.atr_multiplier_tp), support_2)
        return float(stop_loss), float(take_profit)

    def _calculate_risk_reward_ratio(self, entry_price: float, stop_loss: float, take_profit: float) -> float:
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        if risk <= 0:
            return 0.0
        return float(reward / risk)

    def _calculate_entry_quality(
        self,
        direction: str,
        current_price: float,
        optimal_entry_price: float,
        technical_data: Dict,
    ) -> float:
        """Score how close price is to the preferred execution zone."""
        if direction == "HOLD":
            return 0.0

        volatility = technical_data.get("volatility", {})
        momentum = technical_data.get("momentum", {})
        breakout = technical_data.get("breakout_analysis", {})
        atr = max(volatility.get("ATR_14", 10.0), 1e-6)
        bb_position = volatility.get("BB_Position", 0.5)
        rsi = momentum.get("RSI_14", 50.0)
        compression = breakout.get("Compression_Score", 0.5)

        distance_atr = abs(current_price - optimal_entry_price) / atr
        distance_score = np.clip(1.0 - (distance_atr / 1.2), 0.0, 1.0)

        if direction == "BUY":
            zone_score = 1.0 if 0.18 <= bb_position <= 0.58 else 0.58
            rsi_score = 1.0 if 48.0 <= rsi <= 67.0 else 0.58
        else:
            zone_score = 1.0 if 0.42 <= bb_position <= 0.82 else 0.58
            rsi_score = 1.0 if 33.0 <= rsi <= 52.0 else 0.58

        breakout_bonus = 0.75 if compression >= 0.60 else 0.55
        score = (distance_score * 0.48) + (zone_score * 0.22) + (rsi_score * 0.20) + (breakout_bonus * 0.10)
        return float(np.clip(score, 0.0, 1.0))

    def _calculate_confluence_score(
        self,
        direction: str,
        technical_data: Dict,
        fundamental_data: Dict,
        technical_score: float,
        fundamental_score: float,
        sentiment_score: float,
    ) -> float:
        """Measure how many layers agree with the trade direction."""
        if direction == "HOLD":
            return 0.0

        moving_averages = technical_data.get("moving_averages", {})
        momentum = technical_data.get("momentum", {})
        trend = technical_data.get("trend", {})
        volume = technical_data.get("volume_analysis", {})
        regime = technical_data.get("regime_analysis", {})
        ichimoku = technical_data.get("ichimoku", {})
        breakout = technical_data.get("breakout_analysis", {})
        patterns = technical_data.get("pattern_analysis", {})
        multi_timeframe = technical_data.get("multi_timeframe", {})
        forecast = fundamental_data.get("fundamental_forecast", {})

        trend_alignment = 1.0 if trend.get("Trend_Direction") == ("UPTREND" if direction == "BUY" else "DOWNTREND") else 0.25
        adx_score = np.clip(trend.get("ADX", 20.0) / 40.0, 0.0, 1.0)
        ma_score = self._directional_score(moving_averages.get("ma_signal_strength", 0.5), direction)
        momentum_score = self._directional_score((momentum.get("momentum_score", 0.0) + 1.0) / 2.0, direction)
        ichimoku_score = self._directional_score(ichimoku.get("cloud_score", 0.5), direction)
        breakout_score = self._directional_score(breakout.get("breakout_score", 0.5), direction)
        pattern_score = self._directional_score(patterns.get("pattern_score", 0.5), direction)
        mtf_score = self._directional_score(multi_timeframe.get("consensus_score", 0.5), direction)
        technical_alignment = self._directional_score(technical_score, direction)

        volume_alignment = self._directional_volume_alignment(volume, direction)
        regime_alignment = 0.88 if regime.get("trend_friendly", False) else 0.50

        if direction == "SELL":
            fundamental_alignment = 1.0 - fundamental_score
            sentiment_alignment = 1.0 - sentiment_score
        else:
            fundamental_alignment = fundamental_score
            sentiment_alignment = sentiment_score

        forecast_bias = forecast.get("forecast_bias", "NEUTRAL")
        if forecast_bias == direction:
            forecast_alignment = 0.90
        elif forecast_bias == "NEUTRAL":
            forecast_alignment = 0.55
        else:
            forecast_alignment = 0.25

        score = (
            ((trend_alignment * 0.55) + (adx_score * 0.45)) * 0.18
            + momentum_score * 0.14
            + ma_score * 0.12
            + ichimoku_score * 0.10
            + breakout_score * 0.10
            + pattern_score * 0.08
            + mtf_score * 0.08
            + technical_alignment * 0.07
            + volume_alignment * 0.05
            + regime_alignment * 0.03
            + ((fundamental_alignment * 0.50) + (sentiment_alignment * 0.20) + (forecast_alignment * 0.30)) * 0.05
        )
        return float(np.clip(score, 0.0, 1.0))

    def _calculate_signal_quality(
        self,
        entry_quality: float,
        confluence_score: float,
        risk_reward_ratio: float,
    ) -> float:
        """Final execution quality score used for filtering alerts."""
        rr_score = np.clip(risk_reward_ratio / (self.min_risk_reward_ratio * 1.5), 0.0, 1.0)
        score = (entry_quality * 0.33) + (confluence_score * 0.47) + (rr_score * 0.20)
        return float(np.clip(score, 0.0, 1.0))

    def _calculate_confidence(
        self,
        directional_edge: float,
        entry_quality: float,
        confluence_score: float,
        signal_quality: float,
    ) -> float:
        """Calibrate confidence so only very clean setups approach 90%."""
        confidence = (
            directional_edge * 100.0 * 0.28
            + confluence_score * 100.0 * 0.32
            + entry_quality * 100.0 * 0.18
            + signal_quality * 100.0 * 0.22
        )
        return float(np.clip(confidence, 35.0, 93.0))

    def _is_actionable(
        self,
        direction: str,
        confidence: float,
        signal_quality: float,
        risk_reward_ratio: float,
        current_price: float,
        optimal_entry_price: float,
        technical_data: Dict,
        fundamental_data: Dict,
    ) -> Tuple[bool, Optional[str]]:
        """Strict alert filter to avoid noisy trades and news conflicts."""
        if direction == "HOLD":
            return False, "Directional edge is not strong enough yet."

        volatility = technical_data.get("volatility", {})
        atr = max(volatility.get("ATR_14", 10.0), 1e-6)
        entry_distance_atr = abs(current_price - optimal_entry_price) / atr
        fundamental_alert = fundamental_data.get("fundamental_alert", {})
        forecast = fundamental_data.get("fundamental_forecast", {})

        if confidence < self.min_actionable_confidence:
            return False, f"Confidence {confidence:.1f}% is below the actionable threshold."
        if signal_quality < self.min_signal_quality:
            return False, f"Signal quality {signal_quality:.2f} is below the execution filter."
        if risk_reward_ratio < self.min_risk_reward_ratio:
            return False, f"Risk/reward {risk_reward_ratio:.2f} is too weak for execution."
        if entry_distance_atr > self.max_entry_distance_atr:
            return False, f"Current price is {entry_distance_atr:.2f} ATR away from the optimal entry zone."

        forecast_bias = forecast.get("forecast_bias", "NEUTRAL")
        if fundamental_alert.get("should_alert") and forecast_bias not in {"NEUTRAL", direction}:
            return False, "High-impact fundamental flow is currently against the technical direction."

        return True, None

    def _determine_signal_strength(self, confidence: float) -> SignalStrength:
        if confidence >= 89:
            return SignalStrength.VERY_STRONG
        if confidence >= 82:
            return SignalStrength.STRONG
        if confidence >= 72:
            return SignalStrength.MODERATE
        if confidence >= 58:
            return SignalStrength.WEAK
        return SignalStrength.VERY_WEAK

    def _generate_reasoning(
        self,
        technical_score: float,
        fundamental_score: float,
        sentiment_score: float,
        technical_data: Dict,
        fundamental_data: Dict,
        raw_direction: str,
        final_direction: str,
        should_send: bool,
        confidence: float,
        signal_quality: float,
        confluence_score: float,
        risk_reward_ratio: float,
        current_price: float,
        optimal_entry_price: float,
        hold_reason: Optional[str],
    ) -> List[str]:
        """Generate human-readable reasoning for the signal."""
        reasons: List[str] = []

        moving_averages = technical_data.get("moving_averages", {})
        momentum = technical_data.get("momentum", {})
        trend = technical_data.get("trend", {})
        regime = technical_data.get("regime_analysis", {})
        ichimoku = technical_data.get("ichimoku", {})
        multi_timeframe = technical_data.get("multi_timeframe", {})
        forecast = fundamental_data.get("fundamental_forecast", {})
        fundamental_alert = fundamental_data.get("fundamental_alert", {})

        price_side = "above" if moving_averages.get("above_SMA200") else "below"
        reasons.append(
            f"Price is {price_side} the 200-day SMA and MA structure score is {moving_averages.get('ma_signal_strength', 0.0):.2f}."
        )
        reasons.append(
            f"RSI {momentum.get('RSI_14', 0.0):.1f}, MACD {momentum.get('MACD_signal', 'N/A')}, trend {trend.get('Trend_Direction', 'SIDEWAYS')} with ADX {trend.get('ADX', 0.0):.1f}."
        )
        reasons.append(
            f"Ichimoku cloud is {ichimoku.get('Cloud_Bias', 'NEUTRAL')} and market regime is {regime.get('Market_Regime', 'TRANSITION')}."
        )
        reasons.append(
            f"Multi-timeframe bias is {multi_timeframe.get('Consensus_Bias', 'MIXED')}."
        )
        reasons.append(
            f"Technical {technical_score:.2f}, fundamental {fundamental_score:.2f}, sentiment {sentiment_score:.2f}."
        )
        reasons.append(
            f"{forecast.get('label', 'FUNDAMENTAL PROGNOZ')}: {forecast.get('forecast_bias', 'NEUTRAL')} ({forecast.get('confidence', 50.0):.0f}%) - {forecast.get('summary', '')}"
        )

        if fundamental_alert.get("should_alert"):
            reasons.append(f"High-impact macro trigger detected: {fundamental_alert.get('headline', 'N/A')}.")

        if raw_direction != "HOLD":
            reasons.append(
                f"Preferred {raw_direction} entry zone is around {optimal_entry_price:.2f}; current price is {current_price:.2f}."
            )
            reasons.append(
                f"Confidence {confidence:.1f}%, confluence {confluence_score * 100.0:.0f}%, signal quality {signal_quality * 100.0:.0f}%."
            )

        if should_send:
            reasons.append(f"ACTIONABLE {final_direction} setup confirmed with risk/reward {risk_reward_ratio:.2f}.")
        else:
            reasons.append(hold_reason or "Waiting for a cleaner setup before sending an alert.")

        return reasons

    def _directional_score(self, score: float, direction: str) -> float:
        """Convert a 0-1 directional score into the selected trade direction."""
        return score if direction == "BUY" else 1.0 - score

    def _directional_volume_score(self, volume: Dict) -> float:
        """Map volume bias into a technical score."""
        volume_bias = volume.get("Volume_Bias", "NEUTRAL")
        volume_score = volume.get("volume_score", 0.5)
        if volume_bias == "BULLISH":
            return float(np.clip(0.5 + (volume_score / 2.0), 0.0, 1.0))
        if volume_bias == "BEARISH":
            return float(np.clip(0.5 - (volume_score / 2.0), 0.0, 1.0))
        return 0.5

    def _directional_volume_alignment(self, volume: Dict, direction: str) -> float:
        """Direction-specific alignment for volume confirmation."""
        bias = volume.get("Volume_Bias", "NEUTRAL")
        if bias == direction:
            return 0.90
        if bias == "NEUTRAL":
            return 0.55
        return 0.25

    def _regime_alignment_score(self, regime: Dict, multi_timeframe: Dict) -> float:
        """Score whether the current market regime suits the strategy."""
        base_score = regime.get("regime_score", 0.5)
        if multi_timeframe.get("Consensus_Bias") == "MIXED":
            return float(np.clip(base_score - 0.08, 0.0, 1.0))
        return float(np.clip(base_score + 0.05, 0.0, 1.0))

    def _build_hold_signal(self, current_price: float, reasons: List[str]) -> Signal:
        """Fallback response used when analysis data is incomplete."""
        return Signal(
            direction="HOLD",
            confidence=35.0,
            strength=SignalStrength.VERY_WEAK,
            entry_price=current_price,
            stop_loss=current_price,
            take_profit=current_price,
            reasoning=reasons,
            technical_score=0.0,
            fundamental_score=0.0,
            risk_reward_ratio=0.0,
            should_send=False,
            signal_quality=0.0,
            optimal_entry_price=current_price,
            combined_score=0.0,
        )
