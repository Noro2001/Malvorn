"""
Tests for online learning and weight management.
"""

import pytest
from unittest.mock import Mock, patch

from src.io.storage import StateStorage
from src.strategy.weights import WeightManager
from src.training.online_trainer import OnlineTrainer


@pytest.fixture
def mock_storage():
    """Create mock storage."""
    storage = Mock(spec=StateStorage)
    storage.load_weights.return_value = {"rsi": 0.3, "macd": 0.3, "cci": 0.2, "stoch": 0.2}
    storage.save_weights = Mock()
    return storage


@pytest.fixture
def weight_manager(mock_storage):
    """Create weight manager."""
    initial_weights = {"rsi": 0.3, "macd": 0.3, "cci": 0.2, "stoch": 0.2}
    bounds = {"min": 0.0, "max": 1.0}
    return WeightManager(
        storage=mock_storage,
        initial_weights=initial_weights,
        bounds=bounds,
    )


def test_weight_manager_initialization(weight_manager):
    """Test weight manager initialization."""
    assert weight_manager.get_weights()["rsi"] == 0.3
    assert sum(weight_manager.get_weights().values()) == pytest.approx(1.0, abs=0.01)


def test_weight_manager_update(weight_manager):
    """Test weight update."""
    pnl = 100.0
    indicator_performance = {"rsi": 0.5, "macd": 0.3, "cci": 0.1, "stoch": 0.1}
    
    weight_manager.update_weights(pnl, indicator_performance)
    
    # Weights should be updated (normalized)
    weights = weight_manager.get_weights()
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)


def test_online_trainer_initialization():
    """Test online trainer initialization."""
    config = {
        "enabled": True,
        "learning_rate": 0.01,
        "min_samples": 10,
        "weight_bounds": {"min": 0.0, "max": 1.0},
    }
    
    mock_storage = Mock(spec=StateStorage)
    weight_manager = Mock(spec=WeightManager)
    
    trainer = OnlineTrainer(
        config=config,
        weight_manager=weight_manager,
        storage=mock_storage,
    )
    
    assert trainer.enabled is True
    assert trainer.learning_rate == 0.01


def test_online_trainer_update():
    """Test online trainer update."""
    config = {
        "enabled": True,
        "learning_rate": 0.01,
        "min_samples": 10,
    }
    
    mock_storage = Mock(spec=StateStorage)
    weight_manager = Mock(spec=WeightManager)
    weight_manager.get_weights.return_value = {"rsi": 0.3, "macd": 0.3}
    
    trainer = OnlineTrainer(
        config=config,
        weight_manager=weight_manager,
        storage=mock_storage,
    )
    
    # Simulate trade result
    trade_data = {
        "pnl": 50.0,
        "indicator_signals": {"rsi": 1, "macd": 1},
    }
    
    trainer.update(trade_data)
    
    # Should update weights
    assert weight_manager.update_weights.called or weight_manager.save.called


def test_weight_normalization(weight_manager):
    """Test weight normalization."""
    # Set weights that don't sum to 1
    weight_manager.weights = {"rsi": 0.5, "macd": 0.5, "cci": 0.5}
    
    # Get weights should normalize
    weights = weight_manager.get_weights()
    assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)
