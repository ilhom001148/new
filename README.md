# XAU/USD AI Trading Signal Bot

Telegram bot for generating XAU/USD (gold) trading signals using technical analysis, fundamental analysis, and an AI scoring layer.

## Features

- AI-scored BUY/SELL signal generation
- Technical analysis with momentum, trend, Ichimoku, and support/resistance
- Fundamental news and sentiment monitoring
- Telegram commands for live signal, analysis, and levels
- Background alert broadcasting with duplicate-alert cooldowns

## Requirements

- Python 3.10+
- A Telegram bot token from `@BotFather`

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with:

```env
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
```

## Run

```bash
python telegram_bot.py
```

## Main Files

- `telegram_bot.py` - Telegram bot entry point and alert loop
- `ai_signal_engine.py` - signal scoring and trade setup generation
- `technical_analysis.py` - technical indicators and market-structure analysis
- `fundamental_analysis.py` - news sentiment and macro/fundamental logic
- `market_data.py` - market data fetching
- `config.py` - runtime configuration

## Notes

- Runtime state files and secrets are excluded from Git tracking.
- The original project notes are also available in `XAU_USD AI Trading Signal Bot.md`.
