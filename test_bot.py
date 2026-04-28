"""
Quick integration tests for the XAU/USD signal bot components.
"""

import config

from ai_signal_engine import AISignalEngine
from fundamental_analysis import FundamentalAnalyzer
from market_data import MarketDataProvider
from technical_analysis import TechnicalAnalyzer


def _fetch_market_data():
    provider = MarketDataProvider(config.TRADING_SYMBOL)
    return provider.fetch(
        period=config.MARKET_DATA_PERIOD,
        interval=config.MARKET_DATA_INTERVAL,
    )


def test_technical_analysis():
    """Test technical analysis engine."""
    print("\n" + "=" * 60)
    print("TESTING TECHNICAL ANALYSIS ENGINE")
    print("=" * 60)

    try:
        df = _fetch_market_data()
        if df.empty:
            print("[FAIL] Failed to fetch data")
            return False

        print(f"[OK] Fetched {len(df)} candles")
        print(f"Current Price: ${df['Close'].iloc[-1]:.2f}")

        analyzer = TechnicalAnalyzer(config.TECHNICAL_LOOKBACK_PERIOD)
        results = analyzer.analyze(df)

        ma = results.get("moving_averages", {})
        print("\nMoving Averages:")
        print(f"SMA 20: ${ma.get('SMA_20', 0):.2f}")
        print(f"SMA 50: ${ma.get('SMA_50', 0):.2f}")
        print(f"SMA 200: ${ma.get('SMA_200', 0):.2f}")
        print(f"MA Signal Strength: {ma.get('ma_signal_strength', 0):.1%}")

        momentum = results.get("momentum", {})
        print("\nMomentum:")
        print(f"RSI (14): {momentum.get('RSI_14', 0):.1f}")
        print(f"MACD Signal: {momentum.get('MACD_signal', 'N/A')}")
        print(f"Momentum Score: {momentum.get('momentum_score', 0):.2f}")

        trend = results.get("trend", {})
        print("\nTrend:")
        print(f"Direction: {trend.get('Trend_Direction', 'N/A')}")
        print(f"Strength: {trend.get('Trend_Strength', 'N/A')}")
        print(f"ADX: {trend.get('ADX', 0):.1f}")

        print("\nAdvanced Layers:")
        print(f"Ichimoku: {results.get('ichimoku', {}).get('Cloud_Bias', 'N/A')}")
        print(f"Regime: {results.get('regime_analysis', {}).get('Market_Regime', 'N/A')}")
        print(f"Breakout Bias: {results.get('breakout_analysis', {}).get('Breakout_Bias', 'N/A')}")
        print(f"MTF Bias: {results.get('multi_timeframe', {}).get('Consensus_Bias', 'N/A')}")

        print("\n[OK] Technical analysis test passed")
        return True

    except Exception as error:
        print(f"[FAIL] Technical analysis test failed: {error}")
        return False


def test_fundamental_analysis():
    """Test fundamental analysis engine."""
    print("\n" + "=" * 60)
    print("TESTING FUNDAMENTAL ANALYSIS ENGINE")
    print("=" * 60)

    try:
        analyzer = FundamentalAnalyzer()
        results = analyzer.analyze()

        geo = results.get("geopolitical_risk", {})
        print("\nGeopolitical Risk:")
        print(f"Overall Risk: {geo.get('overall_geopolitical_risk', 0):.1%}")
        print(f"Risk Level: {geo.get('risk_level', 'N/A')}")
        print(f"Gold Impact: {geo.get('gold_impact', 'N/A')}")

        news = results.get("news_sentiment", {})
        print("\nNews Sentiment:")
        print(f"Bullish: {news.get('bullish_percentage', 0):.0f}%")
        print(f"Bearish: {news.get('bearish_percentage', 0):.0f}%")
        print(f"Sentiment Score: {news.get('sentiment_score', 0):.2f}")

        econ = results.get("economic_indicators", {})
        print("\nEconomic Indicators:")
        print(f"Gold Tailwinds: {econ.get('gold_tailwinds', 0)}")
        print(f"Gold Headwinds: {econ.get('gold_headwinds', 0)}")

        forecast = results.get("fundamental_forecast", {})
        alert = results.get("fundamental_alert", {})
        print("\nFundamental Forecast:")
        print(f"Bias: {forecast.get('forecast_bias', 'N/A')}")
        print(f"Confidence: {forecast.get('confidence', 0):.0f}%")
        print(f"Risk Level: {forecast.get('risk_level', 'N/A')}")
        print(f"Headline: {forecast.get('headline', 'N/A')}")
        print(f"High Impact Alert: {alert.get('should_alert', False)}")

        print("\n[OK] Fundamental analysis test passed")
        return True

    except Exception as error:
        print(f"[FAIL] Fundamental analysis test failed: {error}")
        return False


def test_ai_signal_engine():
    """Test AI signal generation."""
    print("\n" + "=" * 60)
    print("TESTING AI SIGNAL ENGINE")
    print("=" * 60)

    try:
        df = _fetch_market_data()
        if df.empty:
            print("[FAIL] Failed to fetch data")
            return False

        current_price = float(df["Close"].iloc[-1])

        tech_analyzer = TechnicalAnalyzer(config.TECHNICAL_LOOKBACK_PERIOD)
        tech_data = tech_analyzer.analyze(df)

        fund_analyzer = FundamentalAnalyzer()
        fund_data = fund_analyzer.analyze()

        ai_engine = AISignalEngine()
        signal = ai_engine.generate_signal(tech_data, fund_data, current_price)

        print(f"\nSignal: {signal.direction}")
        print(f"Confidence: {signal.confidence:.1f}%")
        print(f"Strength: {signal.strength.name}")
        print(f"Actionable: {signal.should_send}")
        print(f"Signal Quality: {signal.signal_quality:.2%}")
        print(f"Entry: ${signal.entry_price:.2f}")
        print(f"Optimal Entry Zone: ${signal.optimal_entry_price:.2f}")
        print(f"Stop Loss: ${signal.stop_loss:.2f}")
        print(f"Take Profit: ${signal.take_profit:.2f}")
        print(f"Risk/Reward: {signal.risk_reward_ratio:.2f}")

        print("\nReasoning:")
        for reason in signal.reasoning:
            print(f"- {reason}")

        print("\n[OK] AI signal engine test passed")
        return True

    except Exception as error:
        print(f"[FAIL] AI signal engine test failed: {error}")
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("GOLD SIGNAL BOT - COMPONENT TESTS")
    print("=" * 60)

    results = {
        "Technical Analysis": test_technical_analysis(),
        "Fundamental Analysis": test_fundamental_analysis(),
        "AI Signal Engine": test_ai_signal_engine(),
    }

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    for test_name, result in results.items():
        status = "[OK] PASSED" if result else "[FAIL] FAILED"
        print(f"{test_name}: {status}")

    all_passed = all(results.values())
    print("\n" + "=" * 60)
    if all_passed:
        print("[OK] ALL TESTS PASSED - BOT IS READY TO USE")
    else:
        print("[FAIL] SOME TESTS FAILED - PLEASE CHECK ERRORS ABOVE")
    print("=" * 60)

    return all_passed


if __name__ == "__main__":
    run_all_tests()
