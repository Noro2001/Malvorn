"""
Simple in-memory caching utilities.

Used for deduplicating news items and caching expensive computations.
"""

import hashlib
import time
from typing import Any, Optional

from cachetools import TTLCache

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SimpleCache:
    """Simple time-based cache with TTL."""
    
    def __init__(self, maxsize: int = 1000, ttl: float = 3600):
        """
        Initialize cache.
        
        Args:
            maxsize: Maximum number of items
            ttl: Time-to-live in seconds
        """
        self.cache: TTLCache = TTLCache(maxsize=maxsize, ttl=ttl)
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get item from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        try:
            value = self.cache[key]
            self.hits += 1
            return value
        except KeyError:
            self.misses += 1
            return None
    
    def set(self, key: str, value: Any) -> None:
        """
        Set item in cache.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        self.cache[key] = value
    
    def clear(self) -> None:
        """Clear all cached items."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        logger.info("Cache cleared")
    
    def get_stats(self) -> dict[str, int]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with hits, misses, and size
        """
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self.cache),
            "hit_rate": self.hits / (self.hits + self.misses) if (self.hits + self.misses) > 0 else 0,
        }


class NewsCache:
    """Cache specifically for news items to prevent duplicate processing."""
    
    def __init__(self, ttl_hours: float = 24):
        """
        Initialize news cache.
        
        Args:
            ttl_hours: Time-to-live in hours
        """
        self.cache = SimpleCache(maxsize=10000, ttl=ttl_hours * 3600)
    
    def _make_key(self, title: str, timestamp: str) -> str:
        """
        Create a unique key for a news item.
        
        Args:
            title: News title
            timestamp: Publication timestamp
            
        Returns:
            MD5 hash of title+timestamp
        """
        content = f"{title}|{timestamp}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def is_seen(self, title: str, timestamp: str) -> bool:
        """
        Check if news item has been seen before.
        
        Args:
            title: News title
            timestamp: Publication timestamp
            
        Returns:
            True if already seen, False otherwise
        """
        key = self._make_key(title, timestamp)
        return self.cache.get(key) is not None
    
    def mark_seen(self, title: str, timestamp: str) -> None:
        """
        Mark news item as seen.
        
        Args:
            title: News title
            timestamp: Publication timestamp
        """
        key = self._make_key(title, timestamp)
        self.cache.set(key, time.time())
    
    def get_stats(self) -> dict[str, int]:
        """Get cache statistics."""
        return self.cache.get_stats()

