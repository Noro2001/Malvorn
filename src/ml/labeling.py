"""
Triple-barrier labeling for ML.

Implements Lopez de Prado's triple-barrier method.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def apply_triple_barrier(
    prices: pd.Series,
    atr: pd.Series,
    horizon_bars: int = 36,
    pt_mult: float = 3.0,
    sl_mult: float = 2.0,
) -> pd.Series:
    """Apply triple-barrier labeling."""
    labels = pd.Series(index=prices.index, dtype=int)
    
    for i in range(len(prices) - horizon_bars):
        entry_price = prices.iloc[i]
        entry_atr = atr.iloc[i]
        
        future_prices = prices.iloc[i+1:i+1+horizon_bars]
        
        pt = entry_price + (entry_atr * pt_mult)
        sl = entry_price - (entry_atr * sl_mult)
        
        # Check which barrier hit first
        pt_hit = (future_prices >= pt).idxmax() if (future_prices >= pt).any() else None
        sl_hit = (future_prices <= sl).idxmax() if (future_prices <= sl).any() else None
        
        if pt_hit and sl_hit:
            labels.iloc[i] = 1 if pt_hit < sl_hit else 0
        elif pt_hit:
            labels.iloc[i] = 1
        elif sl_hit:
            labels.iloc[i] = 0
        else:
            # Neither hit, check final price
            labels.iloc[i] = 1 if future_prices.iloc[-1] > entry_price else 0
    
    return labels
