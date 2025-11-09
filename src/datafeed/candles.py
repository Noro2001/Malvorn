"""
OHLC candle data management.

Handles retrieval, resampling, and synchronization of multi-timeframe data.
"""

from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd
import pytz

from src.broker.mt5_client import MT5Client
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CandleManager:
    """Manages OHLC candle data for multiple timeframes."""
    
    def __init__(
        self,
        mt5_client: MT5Client,
        symbol: str,
        timeframes: list[str],
        lookback_bars: int = 500,
    ):
        """
        Initialize candle manager.
        
        Args:
            mt5_client: MT5 client instance
            symbol: Trading symbol
            timeframes: List of timeframes to track
            lookback_bars: Number of historical bars to maintain
        """
        self.mt5_client = mt5_client
        self.symbol = symbol
        self.timeframes = timeframes
        self.lookback_bars = lookback_bars
        
        # Cache for candle data
        self.data: dict[str, pd.DataFrame] = {}
        
        logger.info(f"Candle manager initialized for {symbol} on {timeframes}")
    
    def update(self) -> bool:
        """
        Update candle data for all timeframes.
        
        Returns:
            True if all updates successful
        """
        success = True
        
        for tf in self.timeframes:
            df = self.mt5_client.get_bars(
                symbol=self.symbol,
                timeframe=tf,
                count=self.lookback_bars,
            )
            
            if df is not None and len(df) > 0:
                self.data[tf] = df
                logger.debug(f"Updated {len(df)} bars for {self.symbol} {tf}")
            else:
                logger.error(f"Failed to update candles for {self.symbol} {tf}")
                success = False
        
        return success
    
    def get_data(self, timeframe: str) -> Optional[pd.DataFrame]:
        """
        Get candle data for a timeframe.
        
        Args:
            timeframe: Timeframe (M5, M15, etc.)
            
        Returns:
            DataFrame with OHLCV data or None if not available
        """
        return self.data.get(timeframe)
    
    def get_latest_price(self) -> Optional[float]:
        """
        Get latest close price.
        
        Returns:
            Latest close price or None
        """
        # Use smallest timeframe for most recent price
        if not self.timeframes:
            return None
        
        df = self.data.get(self.timeframes[0])
        if df is None or len(df) == 0:
            return None
        
        return df["Close"].iloc[-1]
    
    def get_latest_candle(self, timeframe: str) -> Optional[pd.Series]:
        """
        Get latest candle for a timeframe.
        
        Args:
            timeframe: Timeframe
            
        Returns:
            Series with latest candle data or None
        """
        df = self.data.get(timeframe)
        if df is None or len(df) == 0:
            return None
        
        return df.iloc[-1]
    
    def resample(self, source_tf: str, target_tf: str) -> Optional[pd.DataFrame]:
        """
        Resample data from source to target timeframe.
        
        Args:
            source_tf: Source timeframe (must be smaller)
            target_tf: Target timeframe
            
        Returns:
            Resampled DataFrame or None
        """
        source_data = self.data.get(source_tf)
        if source_data is None:
            logger.error(f"Source data not available for {source_tf}")
            return None
        
        # Map timeframe to pandas frequency
        tf_map = {
            "M1": "1T",
            "M5": "5T",
            "M15": "15T",
            "M30": "30T",
            "H1": "1H",
            "H4": "4H",
            "D1": "1D",
            "W1": "1W",
            "MN1": "1MS",
        }
        
        target_freq = tf_map.get(target_tf)
        if target_freq is None:
            logger.error(f"Invalid target timeframe: {target_tf}")
            return None
        
        # Resample OHLCV data
        resampled = source_data.resample(target_freq).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        })
        
        # Drop incomplete bars
        resampled = resampled.dropna()
        
        return resampled
    
    def is_new_candle(self, timeframe: str, last_timestamp: Optional[datetime] = None) -> bool:
        """
        Check if a new candle has formed.
        
        Args:
            timeframe: Timeframe to check
            last_timestamp: Last known candle timestamp
            
        Returns:
            True if new candle formed
        """
        df = self.data.get(timeframe)
        if df is None or len(df) == 0:
            return False
        
        current_timestamp = df.index[-1]
        
        if last_timestamp is None:
            return True
        
        return current_timestamp > last_timestamp
    
    def get_synchronized_data(self) -> dict[str, pd.DataFrame]:
        """
        Get synchronized data across all timeframes.
        
        Ensures all timeframes end at the same time (aligned candles).
        
        Returns:
            Dictionary of synchronized DataFrames
        """
        if not self.data:
            return {}
        
        # Find the earliest last timestamp across all timeframes
        last_times = [df.index[-1] for df in self.data.values() if len(df) > 0]
        if not last_times:
            return {}
        
        sync_time = min(last_times)
        
        # Trim all dataframes to sync_time
        synchronized = {}
        for tf, df in self.data.items():
            synchronized[tf] = df[df.index <= sync_time]
        
        return synchronized
    
    def validate_data_quality(self) -> dict[str, Any]:
        """
        Validate data quality across timeframes.
        
        Returns:
            Dictionary with validation results
        """
        results = {}
        
        for tf, df in self.data.items():
            if df is None or len(df) == 0:
                results[tf] = {"valid": False, "reason": "No data"}
                continue
            
            issues = []
            
            # Check for NaN values
            if df.isnull().any().any():
                issues.append("Contains NaN values")
            
            # Check for duplicate timestamps
            if df.index.duplicated().any():
                issues.append("Duplicate timestamps")
            
            # Check chronological order
            if not df.index.is_monotonic_increasing:
                issues.append("Not chronological")
            
            # Check OHLC logic (High >= Open, Close; Low <= Open, Close)
            if ((df["High"] < df["Open"]) | (df["High"] < df["Close"])).any():
                issues.append("Invalid High values")
            if ((df["Low"] > df["Open"]) | (df["Low"] > df["Close"])).any():
                issues.append("Invalid Low values")
            
            results[tf] = {
                "valid": len(issues) == 0,
                "bars": len(df),
                "start": df.index[0].isoformat(),
                "end": df.index[-1].isoformat(),
                "issues": issues if issues else None,
            }
        
        return results

