"""
Stochastic Oscillator indicator.

Momentum indicator comparing closing price to price range over period.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_stochastic(
    data: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """
    Calculate Stochastic Oscillator.
    
    Args:
        data: DataFrame with OHLC columns
        k_period: %K period
        d_period: %D period (SMA of %K)
        
    Returns:
        Tuple of (%K, %D) series
    """
    if len(data) < k_period + d_period:
        logger.warning(f"Insufficient data for Stochastic calculation: {len(data)} < {k_period + d_period}")
        empty = pd.Series(index=data.index, dtype=float)
        return empty, empty
    
    # Lowest low and highest high over period
    low_min = data["Low"].rolling(window=k_period).min()
    high_max = data["High"].rolling(window=k_period).max()
    
    # %K line
    k = 100 * (data["Close"] - low_min) / (high_max - low_min)
    
    # %D line (SMA of %K)
    d = k.rolling(window=d_period).mean()
    
    return k, d


def get_stochastic_signal(
    k: float,
    d: float,
    prev_k: float,
    prev_d: float,
    overbought: float = 80,
    oversold: float = 20,
) -> int:
    """
    Get Stochastic trading signal based on crossover and levels.
    
    Args:
        k: Current %K value
        d: Current %D value
        prev_k: Previous %K value
        prev_d: Previous %D value
        overbought: Overbought threshold
        oversold: Oversold threshold
        
    Returns:
        +1 (bullish), -1 (bearish), 0 (neutral)
    """
    if pd.isna(k) or pd.isna(d) or pd.isna(prev_k) or pd.isna(prev_d):
        return 0
    
    # Bullish crossover in oversold zone
    if prev_k <= prev_d and k > d and k < oversold:
        return 1
    
    # Bearish crossover in overbought zone
    if prev_k >= prev_d and k < d and k > overbought:
        return -1
    
    # Oversold condition
    if k < oversold and d < oversold:
        return 1
    
    # Overbought condition
    if k > overbought and d > overbought:
        return -1
    
    return 0

