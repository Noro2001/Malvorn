"""
Parabolic SAR (Stop and Reverse) indicator.

Trend-following indicator that provides entry and reversal signals.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_parabolic_sar(
    data: pd.DataFrame,
    acceleration: float = 0.02,
    maximum: float = 0.2,
) -> pd.Series:
    """
    Calculate Parabolic SAR.
    
    Args:
        data: DataFrame with High and Low columns
        acceleration: Acceleration factor
        maximum: Maximum acceleration
        
    Returns:
        Series with SAR values
    """
    if len(data) < 2:
        logger.warning(f"Insufficient data for Parabolic SAR calculation: {len(data)} < 2")
        return pd.Series(index=data.index, dtype=float)
    
    high = data["High"].values
    low = data["Low"].values
    
    sar = [0.0] * len(data)
    trend = [0] * len(data)  # 1 for uptrend, -1 for downtrend
    af = [0.0] * len(data)
    ep = [0.0] * len(data)  # Extreme point
    
    # Initial values
    sar[0] = low[0]
    trend[0] = 1  # Start with uptrend
    af[0] = acceleration
    ep[0] = high[0]
    
    for i in range(1, len(data)):
        # Previous values
        prev_sar = sar[i - 1]
        prev_trend = trend[i - 1]
        prev_af = af[i - 1]
        prev_ep = ep[i - 1]
        
        # Calculate new SAR
        if prev_trend == 1:  # Uptrend
            sar[i] = prev_sar + prev_af * (prev_ep - prev_sar)
            sar[i] = min(sar[i], low[i - 1])
            if i > 1:
                sar[i] = min(sar[i], low[i - 2])
            
            # Check for trend reversal
            if low[i] < sar[i]:
                trend[i] = -1
                sar[i] = prev_ep
                ep[i] = low[i]
                af[i] = acceleration
            else:
                trend[i] = 1
                if high[i] > prev_ep:
                    ep[i] = high[i]
                    af[i] = min(prev_af + acceleration, maximum)
                else:
                    ep[i] = prev_ep
                    af[i] = prev_af
        
        else:  # Downtrend
            sar[i] = prev_sar - prev_af * (prev_sar - prev_ep)
            sar[i] = max(sar[i], high[i - 1])
            if i > 1:
                sar[i] = max(sar[i], high[i - 2])
            
            # Check for trend reversal
            if high[i] > sar[i]:
                trend[i] = 1
                sar[i] = prev_ep
                ep[i] = high[i]
                af[i] = acceleration
            else:
                trend[i] = -1
                if low[i] < prev_ep:
                    ep[i] = low[i]
                    af[i] = min(prev_af + acceleration, maximum)
                else:
                    ep[i] = prev_ep
                    af[i] = prev_af
    
    return pd.Series(sar, index=data.index)


def get_psar_signal(sar: float, price: float) -> int:
    """
    Get Parabolic SAR trading signal.
    
    Args:
        sar: Current SAR value
        price: Current price
        
    Returns:
        +1 (bullish - SAR below price), -1 (bearish - SAR above price), 0 (neutral)
    """
    if pd.isna(sar) or pd.isna(price):
        return 0
    
    if sar < price:
        return 1  # SAR below price, uptrend
    elif sar > price:
        return -1  # SAR above price, downtrend
    else:
        return 0

