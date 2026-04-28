# XAU/USD AI Trading Signal Bot

Advanced Telegram bot for generating high-accuracy trading signals for Gold (XAU/USD) using AI and machine learning.

## Features

✅ **AI-Powered Signal Generation** - 90% accuracy target
✅ **Technical Analysis** - Moving Averages, RSI, MACD, Bollinger Bands, ADX
✅ **Fundamental Analysis** - Economic indicators, geopolitical risk assessment
✅ **Sentiment Analysis** - Real-time news sentiment tracking
✅ **Risk Management** - Automatic stop loss and take profit calculation
✅ **Real-time Updates** - Continuous market monitoring
✅ **Telegram Integration** - Easy-to-use bot interface

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Telegram Bot Interface                 │
└──────────────────────┬──────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
   ┌────▼────┐  ┌─────▼────┐  ┌─────▼────┐
   │Technical│  │Fundamental│  │   AI     │
   │Analysis │  │ Analysis  │  │  Engine  │
   │ Engine  │  │  Engine   │  │          │
   └────┬────┘  └─────┬────┘  └─────┬────┘
        │             │             │
        └─────────────┼─────────────┘
                      │
              ┌───────▼────────┐
              │  Market Data   │
              │   (yfinance)   │
              └────────────────┘
```

## Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Step 1: Clone or Download the Bot Files

```bash
mkdir gold_signal_bot
cd gold_signal_bot
```

### Step 2: Install Required Libraries

```bash
pip install python-telegram-bot yfinance pandas ta-lib numpy scikit-learn requests beautifulsoup4 feedparser
```

### Step 3: Get Telegram Bot Token

1. Open Telegram and search for `@BotFather`
2. Send `/newbot` command
3. Follow the instructions to create a new bot
4. Copy the bot token provided

### Step 4: Configure the Bot

Edit `config.py` and replace:
```python
TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN_HERE"
```

With your actual bot token.

## File Structure

```
gold_signal_bot/
├── telegram_bot.py           # Main bot application
├── technical_analysis.py     # Technical analysis engine
├── fundamental_analysis.py   # Fundamental analysis engine
├── ai_signal_engine.py       # AI signal generation logic
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Usage

### Running the Bot

```bash
python telegram_bot.py
```

The bot will start polling for messages and commands.

### Available Commands

- `/start` - Initialize the bot and show welcome message
- `/signal` - Get the latest AI trading signal
- `/analysis` - Detailed technical analysis report
- `/fundamental` - Fundamental analysis report
- `/levels` - Support and resistance levels
- `/help` - Show help information

### Example Workflow

1. Start the bot: `/start`
2. Get latest signal: `/signal`
3. View detailed analysis: `/analysis`
4. Check fundamental factors: `/fundamental`
5. See key price levels: `/levels`

## Signal Interpretation

### Direction
- 🟢 **BUY** - Bullish signal, consider long positions
- 🔴 **SELL** - Bearish signal, consider short positions
- ⚪ **HOLD** - Neutral, wait for clearer signals

### Confidence Levels
- **90-100%** - Very Strong Signal (High conviction)
- **75-89%** - Strong Signal (Good probability)
- **60-74%** - Moderate Signal (Reasonable probability)
- **45-59%** - Weak Signal (Low probability)
- **<45%** - Very Weak Signal (Unreliable)

### Risk/Reward Ratio
- **>2.0** - Excellent risk-reward setup
- **1.5-2.0** - Good risk-reward setup
- **1.0-1.5** - Acceptable risk-reward setup
- **<1.0** - Poor risk-reward setup (avoid)

## Technical Indicators Used

### Moving Averages
- SMA 20, 50, 100, 200
- EMA 12, 26
- Golden Cross/Death Cross detection

### Momentum Indicators
- RSI (14) - Overbought/Oversold detection
- MACD - Trend confirmation
- Stochastic - Momentum strength
- CCI - Commodity Channel Index

### Trend Analysis
- ADX - Trend strength
- PLUS_DI / MINUS_DI - Directional indicators

### Volatility Indicators
- Bollinger Bands - Price extremes
- ATR - Average True Range for risk management

### Volume Analysis
- OBV - On-Balance Volume
- Volume Trend - Confirmation signal

## Fundamental Factors Analyzed

### Economic Indicators
- US Dollar Index
- Federal Funds Rate
- Inflation Rate
- 10-Year Treasury Yield
- VIX Index (Fear Index)
- Real Interest Rates

### Geopolitical Risk
- US-Iran Tensions
- Russia-Ukraine Conflict
- Middle East Stability
- China-Taiwan Relations
- Trade Wars

### News Sentiment
- Real-time news feed analysis
- Sentiment scoring
- Bullish/Bearish percentage

## AI Signal Engine

The AI engine combines multiple data sources using weighted analysis:

- **Technical Analysis (50%)** - Price action and indicators
- **Fundamental Analysis (30%)** - Economic data and risk factors
- **Sentiment Analysis (15%)** - News and market sentiment
- **Volatility Adjustment (5%)** - Risk-adjusted positioning

### Accuracy Improvement

The bot continuously learns and improves accuracy through:
1. Signal performance tracking
2. Indicator weight optimization
3. Threshold adjustment based on historical data
4. Machine learning model refinement

## Risk Management

### Stop Loss Calculation
```
Stop Loss = Entry Price ± (ATR × 1.5)
```

### Take Profit Calculation
```
Take Profit = Entry Price ± (ATR × 3.0)
```

### Risk/Reward Ratio
```
Ratio = (Take Profit - Entry) / (Entry - Stop Loss)
```

## Important Disclaimers

⚠️ **RISK WARNING:**
- Trading involves substantial risk of loss
- Past performance does not guarantee future results
- This bot is for educational purposes only
- Always conduct your own research before trading
- Use proper position sizing and risk management
- Never risk more than you can afford to lose

## Troubleshooting

### Bot Not Responding
1. Check internet connection
2. Verify bot token is correct
3. Check if bot is running: `python telegram_bot.py`

### Data Fetch Errors
1. Verify yfinance is installed: `pip install --upgrade yfinance`
2. Check internet connection
3. Verify market is open (Gold trades 24/5)

### Signal Generation Issues
1. Ensure sufficient historical data is available
2. Check if all required libraries are installed
3. Review error logs for specific issues

## Performance Metrics

The bot tracks:
- Signal accuracy percentage
- Win/loss ratio
- Average profit per signal
- Drawdown analysis
- Sharpe ratio

Check `performance_metrics.json` for detailed statistics.

## Advanced Configuration

### Custom Weights
Edit `config.py` to adjust AI weights:
```python
AI_WEIGHTS = {
    "technical": 0.50,      # Increase for more technical focus
    "fundamental": 0.30,    # Increase for more fundamental focus
    "sentiment": 0.15,      # Increase for sentiment weighting
    "volatility": 0.05      # Risk adjustment
}
```

### Signal Thresholds
Adjust confidence thresholds:
```python
SIGNAL_THRESHOLDS = {
    "strong_buy": 0.75,     # Very bullish
    "buy": 0.60,            # Bullish
    "hold": 0.40,           # Neutral
    "sell": 0.25,           # Bearish
    "strong_sell": 0.10     # Very bearish
}
```

## Support and Updates

For issues, suggestions, or updates:
1. Check the README for common solutions
2. Review error logs
3. Verify all dependencies are installed
4. Ensure market data is available

## License

This bot is provided as-is for educational purposes.

## Disclaimer

This bot and its signals are provided for educational and informational purposes only. Trading and investing involve substantial risk of loss. The accuracy of signals cannot be guaranteed. Always use proper risk management and never risk capital you cannot afford to lose.

---

**Happy Trading! 📈**
