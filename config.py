"""
Configuration file for Gold Signal Bot
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Telegram Bot Configuration
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN_HERE")

# Trading Parameters
TRADING_SYMBOL = "GC=F"  # Gold Futures
TRADING_PAIR = "XAU/USD"

# Analysis Parameters
TECHNICAL_LOOKBACK_PERIOD = 100  # Days
FUNDAMENTAL_UPDATE_INTERVAL = 3600  # Seconds (1 hour)
MARKET_DATA_PERIOD = "180d"
MARKET_DATA_INTERVAL = "1h"

# Signal Generation Parameters
SIGNAL_UPDATE_INTERVAL = 300  # Seconds (5 minutes)
CONFIDENCE_THRESHOLD = 0.60  # 60% minimum confidence for signal
ACTIONABLE_SIGNAL_CONFIDENCE = 88.0  # Only alert on near-90% quality setups
MIN_SIGNAL_QUALITY = 0.70
MIN_RISK_REWARD_RATIO = 1.80
MAX_ENTRY_DISTANCE_ATR = 0.35
SIGNAL_COOLDOWN_SECONDS = 1800  # 30 minutes between duplicate alerts

# Risk Management
STOP_LOSS_ATR_MULTIPLIER = 1.5
TAKE_PROFIT_ATR_MULTIPLIER = 3.0
MAX_POSITION_SIZE = 1.0  # Lots

# Weights for AI Signal Engine
AI_WEIGHTS = {
    "technical": 0.50,
    "fundamental": 0.30,
    "sentiment": 0.15,
    "volatility": 0.05
}

TECHNICAL_ENSEMBLE_WEIGHTS = {
    "moving_averages": 0.16,
    "momentum": 0.18,
    "trend": 0.20,
    "ichimoku": 0.12,
    "breakout": 0.12,
    "pattern": 0.08,
    "volume": 0.07,
    "regime": 0.07,
}

# Signal Thresholds
SIGNAL_THRESHOLDS = {
    "strong_buy": 0.74,
    "buy": 0.62,
    "hold": 0.50,
    "sell": 0.38,
    "strong_sell": 0.26
}

# News Sources
NEWS_SOURCES = [
    "https://feeds.bloomberg.com/markets/news.rss",
    "https://feeds.reuters.com/finance/generalNews",
    "https://feeds.cnbc.com/id/100003114/",
]

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FILE = "gold_signal_bot.log"

# Database Configuration (Optional)
USE_DATABASE = False
DATABASE_URL = "sqlite:///gold_signals.db"

# Notification Settings
SEND_NOTIFICATIONS = True
NOTIFICATION_CHANNELS = ["telegram"]  # Can add "email", "sms", etc.
SUBSCRIBERS_FILE = "telegram_subscribers.json"
SIGNAL_STATE_FILE = "last_signal_state.json"
FUNDAMENTAL_STATE_FILE = "last_fundamental_state.json"
FUNDAMENTAL_ALERT_COOLDOWN_SECONDS = 2700
HIGH_IMPACT_NEWS_LOOKBACK_HOURS = 12

# Performance Metrics
TRACK_PERFORMANCE = True
PERFORMANCE_LOG_FILE = "performance_metrics.json"

# Accuracy Target
TARGET_ACCURACY = 0.90  # 90%
