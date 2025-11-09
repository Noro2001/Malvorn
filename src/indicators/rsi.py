"""
Relative Strength Index (RSI) indicator.

Measures momentum and identifies overbought/oversold conditions.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index.
    
    Args:
        data: DataFrame with 'Close' column
        period: RSI period
        
    Returns:
        Series with RSI values (0-100)
    """
    if len(data) < period + 1:
        logger.warning(f"Insufficient data for RSI calculation: {len(data)} < {period + 1}")
        return pd.Series(index=data.index, dtype=float)
    
    # Calculate price changes
    delta = data["Close"].diff()
    
    # Separate gains and losses
    gains = delta.where(delta > 0, 0)
    losses = -delta.where(delta < 0, 0)
    
    # Calculate average gains and losses using Wilder's smoothing
    avg_gain = gains.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    
    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def get_rsi_signal(rsi: float, overbought: float = 70, oversold: float = 30) -> int:
    """
    Get RSI trading signal.
    
    Args:
        rsi: Current RSI value
        overbought: Overbought threshold
        oversold: Oversold threshold
        
    Returns:
        +1 (bullish), -1 (bearish), 0 (neutral)
    """
    if pd.isna(rsi):
        return 0
    
    if rsi < oversold:
        return 1  # Oversold, bullish signal
    elif rsi > overbought:
        return -1  # Overbought, bearish signal
    else:
        return 0  # Neutral

