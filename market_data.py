"""
Market data provider for XAU/USD.
Uses yfinance first and falls back to Yahoo chart JSON when needed.
"""

from typing import Optional
from urllib.parse import quote

import pandas as pd
import requests
import time
import yfinance as yf


class MarketDataProvider:
    def __init__(self, symbol: str):
        self.symbol = symbol

    def fetch(self, period: str, interval: str) -> pd.DataFrame:
        """Fetch market data with a direct Yahoo API fallback."""
        dataframe = self._fetch_yfinance(period, interval)
        if dataframe is not None and not dataframe.empty:
            return dataframe

        dataframe = self._fetch_yahoo_chart(period, interval)
        if dataframe is not None and not dataframe.empty:
            return dataframe

        return pd.DataFrame()

    def _fetch_yfinance(self, period: str, interval: str) -> Optional[pd.DataFrame]:
        """Primary fetch path via yfinance."""
        try:
            dataframe = yf.Ticker(self.symbol).history(period=period, interval=interval)
            if dataframe is None or dataframe.empty:
                return None
            return self._normalize_dataframe(dataframe)
        except Exception:
            return None

    def _fetch_yahoo_chart(self, period: str, interval: str) -> Optional[pd.DataFrame]:
        """Fallback path via Yahoo chart JSON endpoint."""
        period_seconds = self._period_to_seconds(period)
        if period_seconds is None:
            return None

        end_timestamp = int(time.time())
        start_timestamp = end_timestamp - period_seconds
        symbol = quote(self.symbol, safe="")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?period1={start_timestamp}&period2={end_timestamp}"
            f"&interval={interval}&includePrePost=false&events=div%2Csplits"
        )

        try:
            response = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            payload = response.json()
        except Exception:
            return None

        result = payload.get("chart", {}).get("result")
        if not result:
            return None

        chart = result[0]
        timestamps = chart.get("timestamp") or []
        quote_data = chart.get("indicators", {}).get("quote", [])
        if not timestamps or not quote_data:
            return None

        quote_row = quote_data[0]
        dataframe = pd.DataFrame(
            {
                "Open": quote_row.get("open", []),
                "High": quote_row.get("high", []),
                "Low": quote_row.get("low", []),
                "Close": quote_row.get("close", []),
                "Volume": quote_row.get("volume", []),
            },
            index=pd.to_datetime(timestamps, unit="s", utc=True),
        )
        return self._normalize_dataframe(dataframe)

    def _normalize_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Keep only required columns and drop unusable rows."""
        expected_columns = ["Open", "High", "Low", "Close", "Volume"]
        normalized = dataframe.copy()
        normalized = normalized[expected_columns]
        normalized = normalized.dropna(subset=["Open", "High", "Low", "Close"])
        if "Volume" in normalized.columns:
            normalized["Volume"] = normalized["Volume"].fillna(0.0)
        return normalized

    def _period_to_seconds(self, period: str) -> Optional[int]:
        """Convert Yahoo-style period strings into seconds."""
        period = period.strip().lower()
        units = {
            "d": 24 * 60 * 60,
            "mo": 30 * 24 * 60 * 60,
            "y": 365 * 24 * 60 * 60,
        }

        for suffix, multiplier in units.items():
            if period.endswith(suffix):
                try:
                    value = int(period[: -len(suffix)])
                    return value * multiplier
                except ValueError:
                    return None
        return None
