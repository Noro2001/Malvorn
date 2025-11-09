"""
Trading time window and holiday utilities.

Manages trading hours, weekends, and holiday calendars.
"""

from datetime import datetime, time
from typing import Optional

import pytz

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TradingTimeBox:
    """Manages trading time windows and restrictions."""
    
    def __init__(
        self,
        enabled: bool = True,
        start_time: str = "09:00",
        end_time: str = "21:00",
        timezone: str = "Asia/Yerevan",
        exclude_weekends: bool = True,
        holidays: Optional[list[str]] = None,
    ):
        """
        Initialize trading time box.
        
        Args:
            enabled: Whether time restrictions are enabled
            start_time: Start time in HH:MM format
            end_time: End time in HH:MM format
            timezone: Timezone name (e.g., "Asia/Yerevan")
            exclude_weekends: Whether to exclude weekends
            holidays: List of holiday dates in YYYY-MM-DD format
        """
        self.enabled = enabled
        self.timezone = pytz.timezone(timezone)
        self.exclude_weekends = exclude_weekends
        self.holidays = set(holidays or [])
        
        # Parse time strings
        self.start_time = self._parse_time(start_time)
        self.end_time = self._parse_time(end_time)
        
        logger.info(
            f"Trading time box initialized: {start_time}-{end_time} {timezone}, "
            f"weekends={'excluded' if exclude_weekends else 'included'}, "
            f"holidays={len(self.holidays)}"
        )
    
    def _parse_time(self, time_str: str) -> time:
        """
        Parse time string in HH:MM format.
        
        Args:
            time_str: Time string
            
        Returns:
            time object
        """
        hour, minute = map(int, time_str.split(":"))
        return time(hour=hour, minute=minute)
    
    def is_trading_allowed(self, dt: Optional[datetime] = None) -> bool:
        """
        Check if trading is allowed at given datetime.
        
        Args:
            dt: Datetime to check (default: now in configured timezone)
            
        Returns:
            True if trading is allowed, False otherwise
        """
        if not self.enabled:
            return True
        
        # Use current time if not provided
        if dt is None:
            dt = datetime.now(self.timezone)
        elif dt.tzinfo is None:
            # Localize naive datetime
            dt = self.timezone.localize(dt)
        else:
            # Convert to configured timezone
            dt = dt.astimezone(self.timezone)
        
        # Check weekend
        if self.exclude_weekends and dt.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        
        # Check holiday
        date_str = dt.strftime("%Y-%m-%d")
        if date_str in self.holidays:
            return False
        
        # Check time window
        current_time = dt.time()
        if self.start_time <= self.end_time:
            # Normal case: e.g., 09:00 to 21:00
            return self.start_time <= current_time <= self.end_time
        else:
            # Overnight case: e.g., 22:00 to 06:00
            return current_time >= self.start_time or current_time <= self.end_time
    
    def seconds_until_open(self, dt: Optional[datetime] = None) -> float:
        """
        Calculate seconds until trading window opens.
        
        Args:
            dt: Datetime to check from (default: now)
            
        Returns:
            Seconds until trading opens, 0 if already open
        """
        if not self.enabled or self.is_trading_allowed(dt):
            return 0.0
        
        if dt is None:
            dt = datetime.now(self.timezone)
        elif dt.tzinfo is None:
            dt = self.timezone.localize(dt)
        else:
            dt = dt.astimezone(self.timezone)
        
        # Calculate next opening time
        next_open = dt.replace(
            hour=self.start_time.hour,
            minute=self.start_time.minute,
            second=0,
            microsecond=0,
        )
        
        # If we're past today's opening, check tomorrow
        if dt.time() > self.start_time:
            next_open = next_open.replace(day=next_open.day + 1)
        
        # Skip weekends and holidays
        while not self._is_valid_trading_day(next_open):
            next_open = next_open.replace(day=next_open.day + 1)
        
        return (next_open - dt).total_seconds()
    
    def _is_valid_trading_day(self, dt: datetime) -> bool:
        """
        Check if a day is a valid trading day.
        
        Args:
            dt: Datetime to check
            
        Returns:
            True if valid trading day
        """
        if self.exclude_weekends and dt.weekday() >= 5:
            return False
        
        date_str = dt.strftime("%Y-%m-%d")
        if date_str in self.holidays:
            return False
        
        return True
    
    def get_reason_blocked(self, dt: Optional[datetime] = None) -> Optional[str]:
        """
        Get reason why trading is blocked.
        
        Args:
            dt: Datetime to check (default: now)
            
        Returns:
            Reason string or None if not blocked
        """
        if not self.enabled:
            return None
        
        if dt is None:
            dt = datetime.now(self.timezone)
        elif dt.tzinfo is None:
            dt = self.timezone.localize(dt)
        else:
            dt = dt.astimezone(self.timezone)
        
        # Check weekend
        if self.exclude_weekends and dt.weekday() >= 5:
            return f"Weekend ({dt.strftime('%A')})"
        
        # Check holiday
        date_str = dt.strftime("%Y-%m-%d")
        if date_str in self.holidays:
            return f"Holiday ({date_str})"
        
        # Check time window
        current_time = dt.time()
        if self.start_time <= self.end_time:
            if not (self.start_time <= current_time <= self.end_time):
                return f"Outside trading hours ({self.start_time}-{self.end_time})"
        else:
            if not (current_time >= self.start_time or current_time <= self.end_time):
                return f"Outside trading hours ({self.start_time}-{self.end_time})"
        
        return None

