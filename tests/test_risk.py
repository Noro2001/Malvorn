"""
Tests for risk management.
"""

import pytest

from src.strategy.risk import RiskManager


@pytest.fixture
def risk_config():
    """Create risk configuration."""
    return {
        "max_position_size": 0.1,
        "max_daily_loss": 500.0,
        "max_positions": 3,
        "atr_multiplier_sl": 2.0,
        "atr_multiplier_tp": 3.0,
        "risk_per_trade": 0.02,
        "trading_window": {
            "enabled": True,
            "start_hour": 8,
            "end_hour": 20,
        },
    }


def test_risk_manager_initialization(risk_config):
    """Test risk manager initialization."""
    manager = RiskManager(risk_config)
    
    assert manager.max_position_size == 0.1
    assert manager.max_daily_loss == 500.0
    assert manager.max_positions == 3


def test_can_open_trade(risk_config):
    """Test can_open_trade logic."""
    manager = RiskManager(risk_config)
    
    # Should allow trade with sufficient equity and no positions
    can_trade, reason = manager.can_open_trade(equity=10000.0, current_positions=0)
    assert can_trade is True
    
    # Should block if max positions reached
    can_trade, reason = manager.can_open_trade(equity=10000.0, current_positions=3)
    assert can_trade is False
    assert "max positions" in reason.lower()


def test_calculate_position_size(risk_config):
    """Test position size calculation."""
    manager = RiskManager(risk_config)
    
    symbol_info = {
        "point": 0.00001,
        "trade_contract_size": 100000,
        "trade_tick_value": 1.0,
        "volume_min": 0.01,
        "volume_max": 10.0,
        "volume_step": 0.01,
    }
    
    equity = 10000.0
    atr = 0.001
    
    volume = manager.calculate_position_size(
        equity=equity,
        atr=atr,
        symbol_info=symbol_info,
    )
    
    # Volume should be within bounds
    assert symbol_info["volume_min"] <= volume <= symbol_info["volume_max"]
    assert volume > 0


def test_calculate_sl_tp(risk_config):
    """Test SL/TP calculation."""
    manager = RiskManager(risk_config)
    
    entry_price = 2000.0
    direction = 1  # Long
    atr = 0.5
    
    sl, tp = manager.calculate_sl_tp(
        entry_price=entry_price,
        direction=direction,
        atr=atr,
    )
    
    # For long: SL below entry, TP above entry
    assert sl < entry_price
    assert tp > entry_price
    
    # Check distances
    sl_distance = entry_price - sl
    tp_distance = tp - entry_price
    
    # Should be approximately ATR * multipliers
    assert sl_distance == pytest.approx(atr * 2.0, abs=0.1)
    assert tp_distance == pytest.approx(atr * 3.0, abs=0.1)


def test_daily_loss_limit(risk_config):
    """Test daily loss limit."""
    manager = RiskManager(risk_config)
    
    # Set daily loss
    manager.daily_loss = 400.0
    manager.max_daily_loss = 500.0
    
    # Should still allow trading
    can_trade, reason = manager.can_open_trade(equity=10000.0, current_positions=0)
    assert can_trade is True
    
    # Exceed daily loss limit
    manager.daily_loss = 600.0
    
    can_trade, reason = manager.can_open_trade(equity=10000.0, current_positions=0)
    assert can_trade is False
    assert "daily loss" in reason.lower()
