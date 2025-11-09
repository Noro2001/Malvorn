"""
Tests for signal generation rules.
"""

import pytest

from src.strategy.signal_rules import SignalGenerator


@pytest.fixture
def signal_config():
    """Create signal configuration."""
    return {
        "weights": {
            "rsi": 0.3,
            "macd": 0.3,
            "cci": 0.2,
            "stoch": 0.2,
        },
        "thresholds": {
            "buy_threshold": 0.6,
            "sell_threshold": -0.6,
        },
    }


@pytest.fixture
def sample_indicators():
    """Create sample indicator values."""
    return {
        "M5": {
            "rsi": 70.0,
            "macd": 0.5,
            "macd_signal": 0.3,
            "macd_histogram": 0.2,
            "cci": 100.0,
            "stoch_k": 80.0,
            "stoch_d": 75.0,
            "sar": 1999.0,
            "atr": 0.5,
        },
        "M15": {
            "rsi": 65.0,
            "macd": 0.4,
            "macd_signal": 0.2,
            "macd_histogram": 0.2,
            "cci": 90.0,
            "stoch_k": 75.0,
            "stoch_d": 70.0,
            "sar": 1999.5,
            "atr": 0.6,
        },
    }


def test_signal_generator_initialization(signal_config):
    """Test signal generator initialization."""
    generator = SignalGenerator(
        weights=signal_config["weights"],
        thresholds=signal_config["thresholds"],
    )
    
    assert generator.buy_threshold == 0.6
    assert generator.sell_threshold == -0.6


def test_signal_generation_buy(signal_config, sample_indicators):
    """Test buy signal generation."""
    generator = SignalGenerator(
        weights=signal_config["weights"],
        thresholds=signal_config["thresholds"],
    )
    
    signal, score, indicator_signals = generator.generate_signal(sample_indicators)
    
    # With bullish indicators, should generate buy signal
    assert signal in [0, 1]  # 0 = no signal, 1 = buy
    assert isinstance(score, (int, float))
    assert isinstance(indicator_signals, dict)


def test_signal_generation_sell(signal_config):
    """Test sell signal generation."""
    # Create bearish indicators
    bearish_indicators = {
        "M5": {
            "rsi": 30.0,  # Oversold
            "macd": -0.5,  # Bearish
            "macd_signal": -0.3,
            "macd_histogram": -0.2,
            "cci": -100.0,  # Oversold
            "stoch_k": 20.0,  # Oversold
            "stoch_d": 25.0,
            "sar": 2001.0,  # Above price (bearish)
            "atr": 0.5,
        },
    }
    
    generator = SignalGenerator(
        weights=signal_config["weights"],
        thresholds=signal_config["thresholds"],
    )
    
    signal, score, indicator_signals = generator.generate_signal(bearish_indicators)
    
    # With bearish indicators, should generate sell signal or no signal
    assert signal in [0, -1]  # 0 = no signal, -1 = sell
    assert isinstance(score, (int, float))


def test_signal_no_signal(signal_config):
    """Test no signal when indicators are neutral."""
    neutral_indicators = {
        "M5": {
            "rsi": 50.0,  # Neutral
            "macd": 0.0,  # Neutral
            "macd_signal": 0.0,
            "macd_histogram": 0.0,
            "cci": 0.0,  # Neutral
            "stoch_k": 50.0,  # Neutral
            "stoch_d": 50.0,
            "sar": 2000.0,
            "atr": 0.5,
        },
    }
    
    generator = SignalGenerator(
        weights=signal_config["weights"],
        thresholds=signal_config["thresholds"],
    )
    
    signal, score, indicator_signals = generator.generate_signal(neutral_indicators)
    
    # Should generate no signal
    assert signal == 0
    assert abs(score) < 0.6  # Below threshold


def test_signal_threshold_update(signal_config):
    """Test threshold update."""
    generator = SignalGenerator(
        weights=signal_config["weights"],
        thresholds=signal_config["thresholds"],
    )
    
    new_thresholds = {"buy_threshold": 0.7, "sell_threshold": -0.7}
    generator.update_thresholds(new_thresholds)
    
    assert generator.buy_threshold == 0.7
    assert generator.sell_threshold == -0.7
