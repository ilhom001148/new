"""
Telegram bot for XAU/USD AI trading signals.
Sends strong technical signals and separate fundamental forecast alerts.
"""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

import config
from ai_signal_engine import AISignalEngine, Signal
from fundamental_analysis import FundamentalAnalyzer
from market_data import MarketDataProvider
from technical_analysis import TechnicalAnalyzer


logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class GoldSignalBot:
    def __init__(self):
        self.technical_analyzer = TechnicalAnalyzer(config.TECHNICAL_LOOKBACK_PERIOD)
        self.fundamental_analyzer = FundamentalAnalyzer()
        self.ai_engine = AISignalEngine()
        self.market_data_provider = MarketDataProvider(config.TRADING_SYMBOL)
        self.subscribers_file = Path(config.SUBSCRIBERS_FILE)
        self.signal_state_file = Path(config.SIGNAL_STATE_FILE)
        self.fundamental_state_file = Path(config.FUNDAMENTAL_STATE_FILE)
        self.subscribers = self._load_subscribers()
        self.signal_state = self._load_state(self.signal_state_file)
        self.fundamental_state = self._load_state(self.fundamental_state_file)
        self.monitor_task: Optional[asyncio.Task] = None

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Register the chat for automatic alerts."""
        chat_id = update.effective_chat.id
        self.subscribers.add(chat_id)
        self._save_subscribers()

        message = (
            "Bot ishga tushdi.\n"
            "Siz auto-signal va fundamental prognoz ogohlantirishlariga qo'shildingiz.\n"
            "Endi kuchli BUY/SELL setup bo'lsa yoki high-impact fundamental xabar chiqsa yuboraman.\n\n"
            "Buyruqlar:\n"
            "/signal - hozirgi texnik setup\n"
            "/analysis - batafsil tahlil\n"
            "/fundamental - fundamental prognoz\n"
            "/levels - support va resistance"
        )
        await update.message.reply_text(message)

    async def stop_alerts(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Unsubscribe the chat from alerts."""
        chat_id = update.effective_chat.id
        self.subscribers.discard(chat_id)
        self._save_subscribers()
        await update.message.reply_text("Auto-signal va fundamental alert obunasi o'chirildi.")

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show bot usage help."""
        await update.message.reply_text(
            "/start - auto-signal va prognoz obunasi\n"
            "/stop - auto-signalni to'xtatish\n"
            "/signal - hozirgi texnik signal\n"
            "/analysis - batafsil texnik + fundamental tahlil\n"
            "/fundamental - fundamental prognoz\n"
            "/levels - muhim narx darajalari\n"
            "/help - yordam"
        )

    async def signal_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Return the latest technical signal summary."""
        snapshot = await asyncio.to_thread(self._build_market_snapshot)
        await update.message.reply_text(self._format_signal(snapshot["signal"]))

    async def analysis_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Return a detailed view of the current technical and fundamental analysis."""
        snapshot = await asyncio.to_thread(self._build_market_snapshot)
        signal = snapshot["signal"]
        technical = snapshot["technical"]
        fundamental = snapshot["fundamental"]
        forecast = fundamental.get("fundamental_forecast", {})

        levels = technical.get("support_resistance", {})
        trend = technical.get("trend", {})
        ichimoku = technical.get("ichimoku", {})
        regime = technical.get("regime_analysis", {})
        multi_timeframe = technical.get("multi_timeframe", {})

        lines = [
            self._format_signal(signal),
            "",
            "Technical:",
            f"SMA200 side: {'above' if technical.get('moving_averages', {}).get('above_SMA200') else 'below'}",
            f"RSI: {technical.get('momentum', {}).get('RSI_14', 0.0):.1f}",
            f"MACD bias: {technical.get('momentum', {}).get('MACD_signal', 'N/A')}",
            f"Trend: {trend.get('Trend_Direction', 'N/A')}",
            f"ADX: {trend.get('ADX', 0.0):.1f}",
            f"Ichimoku: {ichimoku.get('Cloud_Bias', 'N/A')}",
            f"Regime: {regime.get('Market_Regime', 'N/A')}",
            f"MTF Bias: {multi_timeframe.get('Consensus_Bias', 'N/A')}",
            "",
            "Fundamental:",
            f"Prognoz: {forecast.get('forecast_bias', 'NEUTRAL')}",
            f"Confidence: {forecast.get('confidence', 0.0):.0f}%",
            f"Risk level: {forecast.get('risk_level', 'LOW')}",
            f"Headline: {forecast.get('headline', 'N/A')}",
            "",
            "Levels:",
            f"Support zone: {levels.get('Support_Zone', 0.0):.2f}",
            f"Resistance zone: {levels.get('Resistance_Zone', 0.0):.2f}",
        ]
        await update.message.reply_text("\n".join(lines))

    async def fundamental_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Return the current fundamental forecast and alert context."""
        snapshot = await asyncio.to_thread(self._build_market_snapshot)
        await update.message.reply_text(self._format_fundamental(snapshot["fundamental"]))

    async def levels_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Return support and resistance levels."""
        snapshot = await asyncio.to_thread(self._build_market_snapshot)
        levels = snapshot["technical"].get("support_resistance", {})
        await update.message.reply_text(
            "Current levels:\n"
            f"Pivot: {levels.get('Pivot', 0.0):.2f}\n"
            f"VWAP: {levels.get('VWAP', 0.0):.2f}\n"
            f"Support 1: {levels.get('Support_1', 0.0):.2f}\n"
            f"Support 2: {levels.get('Support_2', 0.0):.2f}\n"
            f"Resistance 1: {levels.get('Resistance_1', 0.0):.2f}\n"
            f"Resistance 2: {levels.get('Resistance_2', 0.0):.2f}\n"
            f"Optimal BUY zone: {levels.get('Optimal_Buy_Zone', 0.0):.2f}\n"
            f"Optimal SELL zone: {levels.get('Optimal_Sell_Zone', 0.0):.2f}"
        )

    async def post_init(self, application) -> None:
        """Start the background monitoring loop."""
        self.monitor_task = asyncio.create_task(self._monitor_market(application))
        LOGGER.info("Background monitor started.")

    async def post_shutdown(self, application) -> None:
        """Stop the background monitoring loop."""
        if self.monitor_task is None:
            return

        self.monitor_task.cancel()
        try:
            await self.monitor_task
        except asyncio.CancelledError:
            pass
        LOGGER.info("Background monitor stopped.")

    async def _monitor_market(self, application) -> None:
        """Continuously poll the market and send alerts."""
        while True:
            try:
                if self.subscribers:
                    snapshot = await asyncio.to_thread(self._build_market_snapshot)
                    signal = snapshot["signal"]
                    fundamental = snapshot["fundamental"]
                    fundamental_alert = fundamental.get("fundamental_alert", {})

                    if signal.should_send and self._should_broadcast_signal(signal):
                        await self._broadcast_signal(application, signal)

                    if fundamental_alert.get("should_alert") and self._should_broadcast_fundamental(fundamental_alert):
                        await self._broadcast_fundamental(application, fundamental)
            except Exception as error:  # pragma: no cover - runtime protection
                LOGGER.exception("Market monitor error: %s", error)

            await asyncio.sleep(config.SIGNAL_UPDATE_INTERVAL)

    async def _broadcast_signal(self, application, signal: Signal) -> None:
        """Send strong technical signal to all subscribers."""
        message = self._format_signal(signal)

        for chat_id in sorted(self.subscribers):
            try:
                await application.bot.send_message(chat_id=chat_id, text=message)
            except Exception as error:  # pragma: no cover - runtime protection
                LOGGER.warning("Failed to send signal to %s: %s", chat_id, error)

        self.signal_state = {
            "signature": self._signal_signature(signal),
            "timestamp": time.time(),
        }
        self._save_state(self.signal_state_file, self.signal_state)
        LOGGER.info("Broadcasted %s signal at %.2f", signal.direction, signal.entry_price)

    async def _broadcast_fundamental(self, application, fundamental: Dict) -> None:
        """Send fundamental forecast alert to all subscribers."""
        fundamental_alert = fundamental.get("fundamental_alert", {})
        message = self._format_fundamental(fundamental)

        for chat_id in sorted(self.subscribers):
            try:
                await application.bot.send_message(chat_id=chat_id, text=message)
            except Exception as error:  # pragma: no cover - runtime protection
                LOGGER.warning("Failed to send fundamental alert to %s: %s", chat_id, error)

        self.fundamental_state = {
            "alert_key": fundamental_alert.get("alert_key"),
            "timestamp": time.time(),
        }
        self._save_state(self.fundamental_state_file, self.fundamental_state)
        LOGGER.info("Broadcasted fundamental alert: %s", fundamental_alert.get("headline", "N/A"))

    def _should_broadcast_signal(self, signal: Signal) -> bool:
        """Prevent duplicate technical alerts during the cooldown window."""
        last_signature = self.signal_state.get("signature")
        last_timestamp = float(self.signal_state.get("timestamp", 0.0))
        signature = self._signal_signature(signal)
        now = time.time()

        if signature == last_signature and (now - last_timestamp) < config.SIGNAL_COOLDOWN_SECONDS:
            return False
        return True

    def _should_broadcast_fundamental(self, fundamental_alert: Dict) -> bool:
        """Prevent duplicate fundamental alerts during the cooldown window."""
        last_key = self.fundamental_state.get("alert_key")
        last_timestamp = float(self.fundamental_state.get("timestamp", 0.0))
        current_key = fundamental_alert.get("alert_key")
        now = time.time()

        if current_key == last_key and (now - last_timestamp) < config.FUNDAMENTAL_ALERT_COOLDOWN_SECONDS:
            return False
        return True

    def _signal_signature(self, signal: Signal) -> str:
        return (
            f"{signal.direction}|{round(signal.entry_price, 2)}|"
            f"{round(signal.confidence, 1)}|{round(signal.signal_quality, 2)}"
        )

    def _build_market_snapshot(self) -> Dict:
        """Fetch market data and run all analysis layers."""
        df = self.market_data_provider.fetch(
            period=config.MARKET_DATA_PERIOD,
            interval=config.MARKET_DATA_INTERVAL,
        )

        if df.empty:
            raise ValueError("Market data is empty.")

        technical = self.technical_analyzer.analyze(df)
        current_price = float(df["Close"].iloc[-1])
        fundamental = self.fundamental_analyzer.analyze()
        signal = self.ai_engine.generate_signal(technical, fundamental, current_price)

        return {
            "technical": technical,
            "fundamental": fundamental,
            "signal": signal,
        }

    def _format_signal(self, signal: Signal) -> str:
        """User-friendly technical signal summary."""
        lines: List[str] = [
            f"XAU/USD signal: {signal.direction}",
            f"Confidence: {signal.confidence:.1f}%",
            f"Signal quality: {signal.signal_quality * 100.0:.0f}%",
        ]

        if signal.should_send:
            lines.extend(
                [
                    f"Entry: {signal.entry_price:.2f}",
                    f"Stop loss: {signal.stop_loss:.2f}",
                    f"Take profit: {signal.take_profit:.2f}",
                    f"Risk/Reward: {signal.risk_reward_ratio:.2f}",
                ]
            )
        else:
            lines.append(f"Preferred entry zone: {signal.optimal_entry_price:.2f}")

        lines.append("")
        lines.append("Reasoning:")
        for reason in signal.reasoning[:8]:
            lines.append(f"- {reason}")

        return "\n".join(lines)

    def _format_fundamental(self, fundamental: Dict) -> str:
        """User-friendly fundamental forecast summary."""
        forecast = fundamental.get("fundamental_forecast", {})
        alert = fundamental.get("fundamental_alert", {})
        news = fundamental.get("news_sentiment", {})

        lines = [
            forecast.get("label", "FUNDAMENTAL PROGNOZ"),
            f"Bias: {forecast.get('forecast_bias', 'NEUTRAL')}",
            f"Confidence: {forecast.get('confidence', 0.0):.0f}%",
            f"Risk level: {forecast.get('risk_level', 'LOW')}",
            f"Headline: {forecast.get('headline', 'N/A')}",
            f"Summary: {forecast.get('summary', '')}",
            f"News sentiment: bullish {news.get('bullish_percentage', 0.0):.0f}% / bearish {news.get('bearish_percentage', 0.0):.0f}%",
        ]

        if alert.get("should_alert"):
            lines.extend(
                [
                    "",
                    "High-impact alert:",
                    f"Category: {alert.get('category', 'macro')}",
                    f"Impact: {alert.get('impact_level', 'MEDIUM')}",
                    f"Published: {alert.get('published', 'N/A')}",
                ]
            )

        return "\n".join(lines)

    def _load_subscribers(self) -> Set[int]:
        """Load subscribers from disk."""
        if not self.subscribers_file.exists():
            return set()
        try:
            data = json.loads(self.subscribers_file.read_text(encoding="utf-8"))
            return {int(chat_id) for chat_id in data}
        except (json.JSONDecodeError, OSError, ValueError):
            return set()

    def _save_subscribers(self) -> None:
        """Persist subscribers to disk."""
        self.subscribers_file.write_text(
            json.dumps(sorted(self.subscribers), indent=2),
            encoding="utf-8",
        )

    def _load_state(self, path: Path) -> Dict:
        """Load JSON state from disk."""
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_state(self, path: Path, payload: Dict) -> None:
        """Persist JSON state to disk."""
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    token = config.TELEGRAM_BOT_TOKEN.strip()
    if not token or token == "YOUR_TELEGRAM_BOT_TOKEN_HERE":
        raise ValueError("Set TELEGRAM_BOT_TOKEN in config.py before starting the bot.")

    bot = GoldSignalBot()
    application = (
        ApplicationBuilder()
        .token(token)
        .post_init(bot.post_init)
        .post_shutdown(bot.post_shutdown)
        .build()
    )

    application.add_handler(CommandHandler("start", bot.start))
    application.add_handler(CommandHandler("stop", bot.stop_alerts))
    application.add_handler(CommandHandler("signal", bot.signal_command))
    application.add_handler(CommandHandler("analysis", bot.analysis_command))
    application.add_handler(CommandHandler("fundamental", bot.fundamental_command))
    application.add_handler(CommandHandler("levels", bot.levels_command))
    application.add_handler(CommandHandler("help", bot.help_command))

    LOGGER.info("Telegram bot is starting.")
    application.run_polling()


if __name__ == "__main__":
    main()
