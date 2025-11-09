"""
Commodity Channel Index (CCI) indicator.

Measures deviation from average price to identify cyclical trends.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_cci(data: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Commodity Channel Index.
    
    Args:
        data: DataFrame with OHLC columns
        period: CCI period
        
    Returns:
        Series with CCI values
    """
    if len(data) < period:
        logger.warning(f"Insufficient data for CCI calculation: {len(data)} < {period}")
        return pd.Series(index=data.index, dtype=float)
    
    # Typical Price
    tp = (data["High"] + data["Low"] + data["Close"]) / 3
    
    # Simple Moving Average of Typical Price
    sma_tp = tp.rolling(window=period).mean()
    
    # Mean Deviation
    mad = tp.rolling(window=period).apply(lambda x: abs(x - x.mean()).mean(), raw=True)
    
    # CCI
    cci = (tp - sma_tp) / (0.015 * mad)
    
    return cci


def get_cci_signal(cci: float, overbought: float = 100, oversold: float = -100) -> int:
    """
    Get CCI trading signal.
    
    Args:
        cci: Current CCI value
        overbought: Overbought threshold
        oversold: Oversold threshold
        
    Returns:
        +1 (bullish), -1 (bearish), 0 (neutral)
    """
    if pd.isna(cci):
        return 0
    
    if cci < oversold:
        return 1  # Oversold, bullish signal
    elif cci > overbought:
        return -1  # Overbought, bearish signal
    else:
        return 0  # Neutral

