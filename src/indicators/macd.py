"""
Moving Average Convergence Divergence (MACD) indicator.

Trend-following momentum indicator based on moving average crossovers.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_macd(
    data: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate MACD indicator.
    
    Args:
        data: DataFrame with 'Close' column
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line EMA period
        
    Returns:
        Tuple of (MACD line, signal line, histogram)
    """
    if len(data) < slow + signal:
        logger.warning(f"Insufficient data for MACD calculation: {len(data)} < {slow + signal}")
        empty = pd.Series(index=data.index, dtype=float)
        return empty, empty, empty
    
    # Calculate EMAs
    ema_fast = data["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = data["Close"].ewm(span=slow, adjust=False).mean()
    
    # MACD line
    macd_line = ema_fast - ema_slow
    
    # Signal line
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    
    # Histogram
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def get_macd_signal(macd: float, signal: float, prev_macd: float, prev_signal: float) -> int:
    """
    Get MACD trading signal based on crossover.
    
    Args:
        macd: Current MACD value
        signal: Current signal value
        prev_macd: Previous MACD value
        prev_signal: Previous signal value
        
    Returns:
        +1 (bullish crossover), -1 (bearish crossover), 0 (no crossover)
    """
    if pd.isna(macd) or pd.isna(signal) or pd.isna(prev_macd) or pd.isna(prev_signal):
        return 0
    
    # Bullish crossover: MACD crosses above signal
    if prev_macd <= prev_signal and macd > signal:
        return 1
    
    # Bearish crossover: MACD crosses below signal
    if prev_macd >= prev_signal and macd < signal:
        return -1
    
    # No crossover, check current position
    if macd > signal:
        return 1  # MACD above signal (bullish)
    elif macd < signal:
        return -1  # MACD below signal (bearish)
    
    return 0

