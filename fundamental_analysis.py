"""
Fundamental-analysis and news-impact engine for XAU/USD.
Builds a gold-specific macro forecast and high-impact news alerts.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import feedparser
except ImportError:  # pragma: no cover - optional dependency fallback
    feedparser = None

try:
    import config as user_config
except ImportError:  # pragma: no cover - safe fallback for standalone use
    user_config = None


class FundamentalAnalyzer:
    def __init__(self):
        self.news_sources = getattr(
            user_config,
            "NEWS_SOURCES",
            [
                "https://feeds.bloomberg.com/markets/news.rss",
                "https://feeds.reuters.com/finance/generalNews",
                "https://feeds.cnbc.com/id/100003114/",
            ],
        )
        self.lookback_hours = getattr(user_config, "HIGH_IMPACT_NEWS_LOOKBACK_HOURS", 12)

        self.sentiment_keywords = {
            "bullish": ["rise", "surge", "gain", "strong", "bull", "positive", "growth", "up", "rally"],
            "bearish": ["fall", "drop", "decline", "weak", "bear", "negative", "loss", "down", "crash"],
            "gold_positive": [
                "safe haven",
                "inflation",
                "uncertainty",
                "crisis",
                "war",
                "geopolitical",
                "rate cut",
                "dovish",
                "weaker dollar",
                "lower yields",
            ],
            "gold_negative": [
                "strong dollar",
                "rate hike",
                "hawkish",
                "higher yields",
                "peace",
                "stability",
                "recovery",
                "strong payrolls",
            ],
        }
        self.event_keyword_map = {
            "fomc": ("fed_policy", 1.0),
            "federal reserve": ("fed_policy", 1.0),
            "powell": ("fed_policy", 0.95),
            "rate decision": ("fed_policy", 0.95),
            "rate cut": ("fed_policy", 0.92),
            "rate hike": ("fed_policy", 0.92),
            "cpi": ("inflation", 0.90),
            "pce": ("inflation", 0.90),
            "ppi": ("inflation", 0.82),
            "inflation": ("inflation", 0.80),
            "nonfarm payrolls": ("labor", 0.92),
            "nfp": ("labor", 0.92),
            "jobs report": ("labor", 0.86),
            "payrolls": ("labor", 0.82),
            "treasury yield": ("yields", 0.80),
            "bond yield": ("yields", 0.80),
            "dollar index": ("usd", 0.82),
            "strong dollar": ("usd", 0.90),
            "geopolitical": ("geopolitics", 0.85),
            "war": ("geopolitics", 0.90),
            "missile": ("geopolitics", 0.90),
            "tariff": ("geopolitics", 0.78),
            "recession": ("growth", 0.80),
            "gdp": ("growth", 0.82),
            "retail sales": ("growth", 0.78),
        }
        self.preview_keywords = [
            "ahead of",
            "preview",
            "expected",
            "forecast",
            "watching",
            "eyes on",
            "before",
        ]

    def analyze(self) -> Dict:
        """Run full fundamental analysis and build a forecast/alert package."""
        news_sentiment = self._analyze_news_sentiment()
        economic_indicators = self._get_economic_indicators()
        geopolitical_risk = self._assess_geopolitical_risk()
        fed_sentiment = self._assess_fed_sentiment()

        results = {
            "news_sentiment": news_sentiment,
            "economic_indicators": economic_indicators,
            "geopolitical_risk": geopolitical_risk,
            "fed_sentiment": fed_sentiment,
            "overall_sentiment_score": 0.0,
        }
        results["overall_sentiment_score"] = self._calculate_overall_sentiment(results)
        results["fundamental_forecast"] = self._build_fundamental_forecast(results)
        results["fundamental_alert"] = self._build_fundamental_alert(
            news_sentiment,
            results["fundamental_forecast"],
        )

        return results

    def _analyze_news_sentiment(self) -> Dict:
        """Analyze macro and gold-relevant news for sentiment and impact."""
        bullish_count = 0
        bearish_count = 0
        neutral_count = 0
        recent_news: List[Dict] = []

        if feedparser is None:
            return {
                "bullish_count": 0,
                "bearish_count": 0,
                "neutral_count": 0,
                "bullish_percentage": 0.0,
                "bearish_percentage": 0.0,
                "sentiment_score": 0.0,
                "gold_bias_score": 0.0,
                "recent_news": [],
            }

        for source in self.news_sources[:3]:
            try:
                feed = feedparser.parse(source)
                for entry in feed.entries[:15]:
                    title = entry.get("title", "")
                    summary = entry.get("summary", "")
                    text = f"{title} {summary}".lower()

                    if not self._is_relevant_to_gold(text):
                        continue

                    sentiment = self._classify_sentiment(text)
                    gold_bias, gold_bias_score = self._classify_gold_bias(text)
                    category, impact_score = self._detect_high_impact_event(text)
                    published = self._parse_entry_datetime(entry)
                    is_preview = any(keyword in text for keyword in self.preview_keywords)

                    if sentiment == "BULLISH":
                        bullish_count += 1
                    elif sentiment == "BEARISH":
                        bearish_count += 1
                    else:
                        neutral_count += 1

                    recent_news.append(
                        {
                            "title": title or "N/A",
                            "summary": summary[:220] if summary else "",
                            "sentiment": sentiment,
                            "gold_bias": gold_bias,
                            "gold_bias_score": float(gold_bias_score),
                            "category": category,
                            "impact_score": float(impact_score),
                            "published": published.isoformat() if published else "N/A",
                            "is_preview": bool(is_preview),
                        }
                    )
            except Exception:
                continue

        recent_news = sorted(
            recent_news,
            key=lambda item: item["impact_score"],
            reverse=True,
        )[:10]

        total = bullish_count + bearish_count + neutral_count
        if total == 0:
            total = 1

        weighted_gold_bias = 0.0
        weight_total = 0.0
        for news_item in recent_news:
            weight = max(news_item["impact_score"], 0.25)
            weighted_gold_bias += news_item["gold_bias_score"] * weight
            weight_total += weight

        weighted_gold_bias /= weight_total if weight_total else 1.0

        return {
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": neutral_count,
            "bullish_percentage": (bullish_count / total) * 100,
            "bearish_percentage": (bearish_count / total) * 100,
            "sentiment_score": (bullish_count - bearish_count) / total if total > 0 else 0.0,
            "gold_bias_score": float(np.clip(weighted_gold_bias, -1.0, 1.0)),
            "recent_news": recent_news,
        }

    def _build_fundamental_forecast(self, results: Dict) -> Dict:
        """Build a gold-specific macro forecast summary."""
        news = results["news_sentiment"]
        econ = results["economic_indicators"]
        geo = results["geopolitical_risk"]
        fed = results["fed_sentiment"]

        econ_score = (econ["gold_tailwinds"] - econ["gold_headwinds"]) / 3.0
        geo_score = (geo["overall_geopolitical_risk"] - 0.5) * 2.0
        fed_score = 0.0
        if fed["policy_stance"] == "DOVISH":
            fed_score = 0.55
        elif fed["policy_stance"] == "HAWKISH":
            fed_score = -0.55

        news_bias_score = news.get("gold_bias_score", 0.0)
        combined_score = np.clip(
            (econ_score * 0.35) + (geo_score * 0.20) + (fed_score * 0.20) + (news_bias_score * 0.25),
            -1.0,
            1.0,
        )

        if combined_score >= 0.18:
            forecast_bias = "BULLISH"
        elif combined_score <= -0.18:
            forecast_bias = "BEARISH"
        else:
            forecast_bias = "NEUTRAL"

        high_impact_count = sum(
            item["impact_score"] >= 0.78 for item in news.get("recent_news", [])
        )
        confidence = float(
            np.clip(52.0 + (abs(combined_score) * 32.0) + (high_impact_count * 3.0), 50.0, 91.0)
        )

        headline = "No major fundamental trigger detected."
        if news.get("recent_news"):
            headline = news["recent_news"][0]["title"]

        if forecast_bias == "BULLISH":
            summary = "Macro va yangilik oqimi hozircha oltin uchun qo'llab-quvvatlovchi."
        elif forecast_bias == "BEARISH":
            summary = "Macro va yangilik oqimi hozircha oltin uchun bosim beruvchi."
        else:
            summary = "Fundamental fon aralash, texnik tasdiq muhim."

        return {
            "label": "FUNDAMENTAL PROGNOZ",
            "forecast_bias": forecast_bias,
            "confidence": confidence,
            "combined_score": float(combined_score),
            "summary": summary,
            "headline": headline,
            "risk_level": "HIGH" if high_impact_count >= 2 else "MEDIUM" if high_impact_count == 1 else "LOW",
        }

    def _build_fundamental_alert(self, news_sentiment: Dict, forecast: Dict) -> Dict:
        """Turn strong macro headlines into a broadcastable alert."""
        now = datetime.now(timezone.utc)
        strongest_event: Optional[Dict] = None

        for item in news_sentiment.get("recent_news", []):
            published = self._safe_parse_iso_datetime(item.get("published"))
            is_recent = published is None or (now - published) <= timedelta(hours=self.lookback_hours)
            if not is_recent:
                continue
            if item.get("impact_score", 0.0) < 0.78:
                continue
            strongest_event = item
            break

        if strongest_event is None:
            return {
                "should_alert": False,
                "alert_key": None,
                "message": None,
                "impact_level": "LOW",
            }

        impact_level = "HIGH" if strongest_event["impact_score"] >= 0.90 else "MEDIUM"
        message = (
            f"FUNDAMENTAL PROGNOZ\n"
            f"Kategoriya: {strongest_event.get('category', 'macro')}\n"
            f"Bias: {forecast.get('forecast_bias', 'NEUTRAL')}\n"
            f"Ta'sir: {impact_level}\n"
            f"Sarlavha: {strongest_event.get('title', 'N/A')}\n"
            f"Izoh: {forecast.get('summary', '')}"
        )

        return {
            "should_alert": True,
            "alert_key": f"{strongest_event.get('title', 'N/A')}|{strongest_event.get('published', 'N/A')}",
            "impact_level": impact_level,
            "category": strongest_event.get("category", "macro"),
            "forecast_bias": forecast.get("forecast_bias", "NEUTRAL"),
            "headline": strongest_event.get("title", "N/A"),
            "published": strongest_event.get("published", "N/A"),
            "message": message,
            "confidence": forecast.get("confidence", 50.0),
        }

    def _classify_sentiment(self, text: str) -> str:
        """Classify plain-text sentiment."""
        bullish_score = sum(1 for keyword in self.sentiment_keywords["bullish"] if keyword in text)
        bearish_score = sum(1 for keyword in self.sentiment_keywords["bearish"] if keyword in text)

        if bullish_score > bearish_score:
            return "BULLISH"
        if bearish_score > bullish_score:
            return "BEARISH"
        return "NEUTRAL"

    def _classify_gold_bias(self, text: str) -> Tuple[str, float]:
        """Classify direct impact of the news on gold."""
        positive_score = sum(1 for keyword in self.sentiment_keywords["gold_positive"] if keyword in text)
        negative_score = sum(1 for keyword in self.sentiment_keywords["gold_negative"] if keyword in text)

        raw_score = (positive_score - negative_score) / max(positive_score + negative_score, 1)
        if raw_score > 0.15:
            return "BULLISH", float(np.clip(raw_score, -1.0, 1.0))
        if raw_score < -0.15:
            return "BEARISH", float(np.clip(raw_score, -1.0, 1.0))
        return "NEUTRAL", 0.0

    def _detect_high_impact_event(self, text: str) -> Tuple[str, float]:
        """Detect whether the article is a high-impact macro trigger."""
        best_category = "general"
        best_score = 0.0

        for keyword, (category, base_score) in self.event_keyword_map.items():
            if keyword in text and base_score > best_score:
                best_category = category
                best_score = base_score

        if any(keyword in text for keyword in self.preview_keywords):
            best_score = max(best_score, 0.75)

        return best_category, float(np.clip(best_score, 0.0, 1.0))

    def _is_relevant_to_gold(self, text: str) -> bool:
        """Relevance filter for gold and macro-sensitive news."""
        relevant_terms = [
            "gold",
            "xau",
            "precious metal",
            "fed",
            "fomc",
            "powell",
            "inflation",
            "cpi",
            "pce",
            "payrolls",
            "nfp",
            "dollar",
            "treasury",
            "yield",
            "geopolitical",
            "war",
        ]
        return any(term in text for term in relevant_terms)

    def _parse_entry_datetime(self, entry) -> Optional[datetime]:
        """Parse feedparser entry date fields into UTC datetime."""
        parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        if parsed is None:
            return None
        return datetime(*parsed[:6], tzinfo=timezone.utc)

    def _safe_parse_iso_datetime(self, raw_value: Optional[str]) -> Optional[datetime]:
        """Parse ISO datetime safely."""
        if not raw_value or raw_value == "N/A":
            return None
        try:
            return datetime.fromisoformat(raw_value)
        except ValueError:
            return None

    def _get_economic_indicators(self) -> Dict:
        """Get current economic indicators affecting gold."""
        indicators = {
            "US_Dollar_Index": 105.5,
            "Fed_Funds_Rate": 4.75,
            "Inflation_Rate": 3.2,
            "10Y_Treasury_Yield": 4.5,
            "VIX_Index": 18.5,
            "Real_Interest_Rates": 1.3,
        }

        signals = {
            "strong_dollar": indicators["US_Dollar_Index"] > 105,
            "high_rates": indicators["Fed_Funds_Rate"] > 4.5,
            "high_inflation": indicators["Inflation_Rate"] > 3.0,
            "high_volatility": indicators["VIX_Index"] > 20,
            "positive_real_rates": indicators["Real_Interest_Rates"] > 1.0,
        }

        return {
            "indicators": indicators,
            "signals": signals,
            "gold_headwinds": sum(
                [
                    signals["strong_dollar"],
                    signals["high_rates"],
                    signals["positive_real_rates"],
                ]
            ),
            "gold_tailwinds": sum(
                [
                    signals["high_inflation"],
                    signals["high_volatility"],
                ]
            ),
        }

    def _assess_geopolitical_risk(self) -> Dict:
        """Assess geopolitical risk factors."""
        risk_factors = {
            "US_Iran_tensions": 0.6,
            "Russia_Ukraine": 0.4,
            "Middle_East_Stability": 0.5,
            "China_Taiwan": 0.3,
            "Trade_Wars": 0.4,
        }
        overall_risk = sum(risk_factors.values()) / len(risk_factors)

        return {
            "risk_factors": risk_factors,
            "overall_geopolitical_risk": overall_risk,
            "risk_level": "HIGH" if overall_risk > 0.6 else "MEDIUM" if overall_risk > 0.4 else "LOW",
            "gold_impact": "POSITIVE" if overall_risk > 0.5 else "NEGATIVE",
        }

    def _assess_fed_sentiment(self) -> Dict:
        """Assess Federal Reserve sentiment and policy direction."""
        return {
            "policy_stance": "NEUTRAL",
            "rate_outlook": "STABLE",
            "next_meeting_expectations": "NO_CHANGE",
            "long_term_direction": "NEUTRAL",
            "gold_impact": "NEUTRAL",
        }

    def _calculate_overall_sentiment(self, results: Dict) -> float:
        """
        Calculate overall fundamental sentiment score (-1 to 1).
        """
        score = 0.0
        news_score = results["news_sentiment"]["sentiment_score"]
        score += news_score * 0.25

        econ = results["economic_indicators"]
        econ_score = (econ["gold_tailwinds"] - econ["gold_headwinds"]) / 3.0
        score += econ_score * 0.35

        geo_score = 1.0 if results["geopolitical_risk"]["gold_impact"] == "POSITIVE" else -1.0
        score += geo_score * 0.20

        fed_score = 0.0
        if results["fed_sentiment"]["policy_stance"] == "DOVISH":
            fed_score = 1.0
        elif results["fed_sentiment"]["policy_stance"] == "HAWKISH":
            fed_score = -1.0
        score += fed_score * 0.20

        return float(np.clip(score, -1.0, 1.0))
