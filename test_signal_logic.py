"""
Offline regression checks for the advanced signal and forecast logic.
These tests do not require network access.
"""

from ai_signal_engine import AISignalEngine
from fundamental_analysis import FundamentalAnalyzer


def _build_technical_data(
    trend_direction="UPTREND",
    adx=34.0,
    ma_strength=0.90,
    momentum_score=0.65,
    rsi=58.0,
    macd_signal="BULLISH",
    bb_position=0.42,
    atr=10.0,
    current_price=2300.0,
    optimal_buy_zone=2298.0,
    optimal_sell_zone=2303.0,
    support_1=2288.0,
    resistance_1=2325.0,
    support_2=2280.0,
    resistance_2=2335.0,
    volume_trend="HIGH",
    volume_bias="BUY",
    cloud_score=0.84,
    breakout_score=0.78,
    pattern_score=0.76,
    mtf_score=0.82,
    regime_score=0.80,
):
    return {
        "moving_averages": {
            "ma_signal_strength": ma_strength,
            "above_SMA200": trend_direction == "UPTREND",
        },
        "momentum": {
            "momentum_score": momentum_score,
            "RSI_14": rsi,
            "MACD_signal": macd_signal,
        },
        "volatility": {
            "ATR_14": atr,
            "BB_Position": bb_position,
            "BB_Middle": current_price,
            "BB_Width_Pct": 0.025,
        },
        "trend": {
            "Trend_Direction": trend_direction,
            "ADX": adx,
            "trend_score": 0.84 if trend_direction == "UPTREND" else 0.16,
        },
        "ichimoku": {
            "Cloud_Bias": "BULLISH" if trend_direction == "UPTREND" else "BEARISH",
            "cloud_score": cloud_score,
        },
        "breakout_analysis": {
            "breakout_score": breakout_score,
            "Compression_Score": 0.74,
        },
        "pattern_analysis": {
            "pattern_score": pattern_score,
        },
        "support_resistance": {
            "Support_1": support_1,
            "Support_2": support_2,
            "Resistance_1": resistance_1,
            "Resistance_2": resistance_2,
            "Optimal_Buy_Zone": optimal_buy_zone,
            "Optimal_Sell_Zone": optimal_sell_zone,
            "VWAP": current_price - 1.0 if trend_direction == "UPTREND" else current_price + 1.0,
        },
        "volume_analysis": {
            "Volume_Trend": volume_trend,
            "Volume_Bias": volume_bias,
            "volume_score": 0.78,
        },
        "regime_analysis": {
            "Market_Regime": "TRENDING",
            "regime_score": regime_score,
            "trend_friendly": True,
        },
        "multi_timeframe": {
            "Consensus_Bias": "BULLISH" if trend_direction == "UPTREND" else "BEARISH",
            "consensus_score": mtf_score,
        },
    }


def _build_fundamental_data(
    gold_tailwinds=2,
    gold_headwinds=0,
    geo_risk=0.72,
    stance="DOVISH",
    news_gold_bias=0.55,
    bullish_percentage=65.0,
    bearish_percentage=20.0,
    forecast_bias="BULLISH",
    alert_enabled=False,
):
    return {
        "economic_indicators": {
            "gold_tailwinds": gold_tailwinds,
            "gold_headwinds": gold_headwinds,
        },
        "geopolitical_risk": {
            "overall_geopolitical_risk": geo_risk,
        },
        "fed_sentiment": {
            "policy_stance": stance,
        },
        "news_sentiment": {
            "gold_bias_score": news_gold_bias,
            "bullish_percentage": bullish_percentage,
            "bearish_percentage": bearish_percentage,
            "sentiment_score": news_gold_bias,
            "recent_news": [],
        },
        "fundamental_forecast": {
            "label": "FUNDAMENTAL PROGNOZ",
            "forecast_bias": forecast_bias,
            "confidence": 82.0,
            "summary": "Mock forecast",
        },
        "fundamental_alert": {
            "should_alert": alert_enabled,
            "headline": "Mock headline",
            "impact_level": "HIGH",
        },
    }


def test_actionable_buy_setup():
    engine = AISignalEngine()
    technical = _build_technical_data(
        adx=38.0,
        ma_strength=0.98,
        momentum_score=0.92,
        rsi=63.0,
        cloud_score=0.92,
        breakout_score=0.90,
        pattern_score=0.88,
        mtf_score=0.90,
        regime_score=0.88,
        resistance_2=2365.0,
    )
    fundamental = _build_fundamental_data(
        gold_tailwinds=2,
        gold_headwinds=0,
        geo_risk=0.84,
        stance="DOVISH",
        news_gold_bias=0.82,
        forecast_bias="BULLISH",
    )

    signal = engine.generate_signal(technical, fundamental, current_price=2300.0)

    assert signal.should_send is True
    assert signal.direction == "BUY"
    assert signal.confidence >= 88.0


def test_wait_when_price_is_too_far_from_entry_zone():
    engine = AISignalEngine()
    technical = _build_technical_data(current_price=2320.0)
    fundamental = _build_fundamental_data()

    signal = engine.generate_signal(technical, fundamental, current_price=2320.0)

    assert signal.should_send is False
    assert signal.direction == "HOLD"
    assert "entry zone" in " ".join(signal.reasoning).lower()


def test_hold_when_confluence_is_weak():
    engine = AISignalEngine()
    technical = _build_technical_data(
        trend_direction="SIDEWAYS",
        adx=16.0,
        ma_strength=0.55,
        momentum_score=0.05,
        rsi=50.0,
        macd_signal="BEARISH",
        bb_position=0.52,
        volume_trend="LOW",
        volume_bias="SELL",
        cloud_score=0.50,
        breakout_score=0.50,
        pattern_score=0.50,
        mtf_score=0.50,
        regime_score=0.42,
    )
    fundamental = _build_fundamental_data(
        gold_tailwinds=1,
        gold_headwinds=1,
        geo_risk=0.45,
        stance="NEUTRAL",
        news_gold_bias=0.0,
        bullish_percentage=40.0,
        bearish_percentage=35.0,
        forecast_bias="NEUTRAL",
    )

    signal = engine.generate_signal(technical, fundamental, current_price=2300.0)

    assert signal.should_send is False
    assert signal.direction == "HOLD"


def test_hold_when_high_impact_fundamental_flow_conflicts():
    engine = AISignalEngine()
    technical = _build_technical_data()
    fundamental = _build_fundamental_data(
        forecast_bias="BEARISH",
        alert_enabled=True,
        news_gold_bias=-0.45,
    )

    signal = engine.generate_signal(technical, fundamental, current_price=2300.0)

    assert signal.should_send is False
    assert signal.direction == "HOLD"
    assert "fundamental" in " ".join(signal.reasoning).lower()


def test_fundamental_alert_builder():
    analyzer = FundamentalAnalyzer()
    news_sentiment = {
        "recent_news": [
            {
                "title": "Fed preview ahead of CPI release",
                "published": "2026-04-27T10:00:00+00:00",
                "impact_score": 0.92,
                "category": "inflation",
            }
        ]
    }
    forecast = {
        "label": "FUNDAMENTAL PROGNOZ",
        "forecast_bias": "BULLISH",
        "confidence": 78.0,
        "summary": "Macro flow favors gold.",
    }

    alert = analyzer._build_fundamental_alert(news_sentiment, forecast)

    assert alert["should_alert"] is True
    assert alert["impact_level"] in {"HIGH", "MEDIUM"}
