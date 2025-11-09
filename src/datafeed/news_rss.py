"""
News RSS feed parser and risk filter.

Fetches economic calendar events from official RSS feeds and blocks trading
around high-impact events.
"""

from datetime import datetime, timedelta
from typing import Any, Optional

import feedparser
import pytz
import requests
from dateutil import parser as date_parser

from src.utils.cache import NewsCache
from src.utils.logger import get_logger
from src.utils.retry import retry_on_exception

logger = get_logger(__name__)


class NewsRSSFeed:
    """RSS feed parser for economic news events."""
    
    def __init__(
        self,
        rss_urls: list[str],
        high_impact_keywords: list[str],
        currency_map: dict[str, list[str]],
        pause_minutes_before: int = 10,
        pause_minutes_after: int = 10,
        cache_hours: float = 24,
        timezone: str = "Asia/Yerevan",
    ):
        """
        Initialize news RSS feed parser.
        
        Args:
            rss_urls: List of RSS feed URLs
            high_impact_keywords: Keywords indicating high-impact events
            currency_map: Map of symbols to relevant currencies
            pause_minutes_before: Minutes to pause trading before event
            pause_minutes_after: Minutes to pause trading after event
            cache_hours: Cache TTL in hours
            timezone: Timezone for event times
        """
        self.rss_urls = rss_urls
        self.high_impact_keywords = high_impact_keywords
        self.currency_map = currency_map
        self.pause_before = timedelta(minutes=pause_minutes_before)
        self.pause_after = timedelta(minutes=pause_minutes_after)
        self.timezone = pytz.timezone(timezone)
        
        # Cache for deduplication
        self.cache = NewsCache(ttl_hours=cache_hours)
        
        # Store upcoming high-impact events
        self.high_impact_events: list[dict[str, Any]] = []
        
        logger.info(
            f"News RSS feed initialized with {len(rss_urls)} feeds, "
            f"blocking ±{pause_minutes_before}/{pause_minutes_after} minutes"
        )
    
    @retry_on_exception(max_attempts=3, exceptions=(requests.RequestException,))
    def fetch_feed(self, url: str) -> list[dict[str, Any]]:
        """
        Fetch and parse RSS feed.
        
        Args:
            url: RSS feed URL
            
        Returns:
            List of news items
        """
        try:
            feed = feedparser.parse(url)
            
            if feed.bozo:  # Parse error
                logger.warning(f"RSS feed parse error for {url}: {feed.bozo_exception}")
                return []
            
            items = []
            for entry in feed.entries:
                # Extract basic info
                title = entry.get("title", "")
                description = entry.get("description", "") or entry.get("summary", "")
                link = entry.get("link", "")
                
                # Parse timestamp
                pub_date_str = entry.get("published", "") or entry.get("updated", "")
                if pub_date_str:
                    try:
                        timestamp = date_parser.parse(pub_date_str)
                        if timestamp.tzinfo is None:
                            timestamp = self.timezone.localize(timestamp)
                        else:
                            timestamp = timestamp.astimezone(self.timezone)
                    except Exception as e:
                        logger.debug(f"Failed to parse date '{pub_date_str}': {e}")
                        timestamp = datetime.now(self.timezone)
                else:
                    timestamp = datetime.now(self.timezone)
                
                items.append({
                    "title": title,
                    "description": description,
                    "link": link,
                    "timestamp": timestamp,
                    "source": url,
                })
            
            logger.debug(f"Fetched {len(items)} items from {url}")
            return items
            
        except Exception as e:
            logger.error(f"Failed to fetch RSS feed {url}: {e}")
            return []
    
    def is_high_impact(self, title: str, description: str) -> bool:
        """
        Check if event is high-impact based on keywords.
        
        Args:
            title: Event title
            description: Event description
            
        Returns:
            True if high-impact
        """
        text = f"{title} {description}".lower()
        
        for keyword in self.high_impact_keywords:
            if keyword.lower() in text:
                return True
        
        return False
    
    def is_relevant_to_symbol(self, title: str, description: str, symbol: str) -> bool:
        """
        Check if event is relevant to a trading symbol.
        
        Args:
            title: Event title
            description: Event description
            symbol: Trading symbol
            
        Returns:
            True if relevant
        """
        currencies = self.currency_map.get(symbol, [])
        if not currencies:
            # If not in map, assume relevant (conservative)
            return True
        
        text = f"{title} {description}".upper()
        
        for currency in currencies:
            if currency.upper() in text:
                return True
        
        return False
    
    def update(self) -> int:
        """
        Update news events from all feeds.
        
        Returns:
            Number of new high-impact events found
        """
        all_items: list[dict[str, Any]] = []
        
        # Fetch from all feeds
        for url in self.rss_urls:
            items = self.fetch_feed(url)
            all_items.extend(items)
        
        # Filter for new high-impact events
        new_events = 0
        now = datetime.now(self.timezone)
        
        for item in all_items:
            # Check if already seen
            if self.cache.is_seen(item["title"], item["timestamp"].isoformat()):
                continue
            
            # Check if high-impact
            if not self.is_high_impact(item["title"], item["description"]):
                continue
            
            # Check if upcoming (within next 24 hours)
            time_until = item["timestamp"] - now
            if timedelta(0) <= time_until <= timedelta(hours=24):
                self.high_impact_events.append(item)
                self.cache.mark_seen(item["title"], item["timestamp"].isoformat())
                new_events += 1
                
                logger.info(
                    f"High-impact event detected: {item['title']} "
                    f"at {item['timestamp'].strftime('%Y-%m-%d %H:%M')}"
                )
        
        # Remove past events
        self.high_impact_events = [
            event for event in self.high_impact_events
            if event["timestamp"] + self.pause_after > now
        ]
        
        return new_events
    
    def is_trading_blocked(self, symbol: str, check_time: Optional[datetime] = None) -> tuple[bool, Optional[str]]:
        """
        Check if trading is blocked due to upcoming news event.
        
        Args:
            symbol: Trading symbol
            check_time: Time to check (default: now)
            
        Returns:
            Tuple of (is_blocked, reason)
        """
        if check_time is None:
            check_time = datetime.now(self.timezone)
        elif check_time.tzinfo is None:
            check_time = self.timezone.localize(check_time)
        else:
            check_time = check_time.astimezone(self.timezone)
        
        for event in self.high_impact_events:
            # Check if event is relevant to symbol
            if not self.is_relevant_to_symbol(event["title"], event["description"], symbol):
                continue
            
            # Check if within block window
            event_time = event["timestamp"]
            block_start = event_time - self.pause_before
            block_end = event_time + self.pause_after
            
            if block_start <= check_time <= block_end:
                reason = (
                    f"High-impact news: {event['title']} "
                    f"at {event_time.strftime('%H:%M')}"
                )
                return True, reason
        
        return False, None
    
    def get_next_event(self, symbol: str) -> Optional[dict[str, Any]]:
        """
        Get next upcoming high-impact event for symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Event dictionary or None
        """
        now = datetime.now(self.timezone)
        upcoming_events = [
            event for event in self.high_impact_events
            if event["timestamp"] > now
            and self.is_relevant_to_symbol(event["title"], event["description"], symbol)
        ]
        
        if not upcoming_events:
            return None
        
        # Return soonest event
        return min(upcoming_events, key=lambda e: e["timestamp"])
    
    def get_cache_stats(self) -> dict[str, int]:
        """Get cache statistics."""
        return self.cache.get_stats()

