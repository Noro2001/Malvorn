"""
Tests for technical indicators.
"""

import pandas as pd
import pytest

from src.indicators.rsi import calculate_rsi, get_rsi_signal


def test_rsi_calculation():
    """Test RSI calculation."""
    data = pd.DataFrame({
        'Close': [100 + i for i in range(50)]
    })
    
    rsi = calculate_rsi(data, period=14)
    assert len(rsi) == len(data)
    assert rsi.iloc[-1] > 50  # Uptrend should have RSI > 50


def test_rsi_signal():
    """Test RSI signal generation."""
    assert get_rsi_signal(25) == 1  # Oversold
    assert get_rsi_signal(75) == -1  # Overbought
    assert get_rsi_signal(50) == 0  # Neutral
