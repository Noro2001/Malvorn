"""
Tests for backtesting engine.
"""

import pytest
from datetime import datetime, timedelta

import pandas as pd

from src.backtest.backtester import Backtester


@pytest.fixture
def sample_data():
    """Create sample OHLC data."""
    dates = pd.date_range(start="2024-01-01", periods=100, freq="5min")
    data = {
        "Open": 2000.0 + pd.Series(range(100)) * 0.1,
        "High": 2000.5 + pd.Series(range(100)) * 0.1,
        "Low": 1999.5 + pd.Series(range(100)) * 0.1,
        "Close": 2000.0 + pd.Series(range(100)) * 0.1 + pd.Series(range(100)).apply(lambda x: (x % 10 - 5) * 0.05),
        "Volume": [1000] * 100,
    }
    df = pd.DataFrame(data, index=dates)
    return {"M5": df}


@pytest.fixture
def backtest_config():
    """Create backtest configuration."""
    return {
        "risk": {
            "max_position_size": 0.1,
            "atr_multiplier_sl": 2.0,
            "atr_multiplier_tp": 3.0,
        },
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
        "indicators": {},
        "execution": {
            "commission_per_lot": 7.0,
        },
    }


def test_backtester_initialization(backtest_config):
    """Test backtester initialization."""
    backtester = Backtester(config=backtest_config, initial_balance=10000.0)
    
    assert backtester.initial_balance == 10000.0
    assert backtester.balance == 10000.0
    assert len(backtester.equity_curve) == 1


def test_backtester_run(sample_data, backtest_config):
    """Test backtest run."""
    backtester = Backtester(config=backtest_config, initial_balance=10000.0)
    
    from_date = sample_data["M5"].index[0]
    to_date = sample_data["M5"].index[-1]
    
    # Run backtest
    results = backtester.run(
        data=sample_data,
        symbol="XAUUSD",
        from_date=from_date,
        to_date=to_date,
    )
    
    # Check results structure
    assert "total_trades" in results
    assert "win_rate" in results
    assert "profit_factor" in results
    assert "final_balance" in results
    assert results["final_balance"] >= 0


def test_backtester_equity_curve(sample_data, backtest_config):
    """Test equity curve tracking."""
    backtester = Backtester(config=backtest_config, initial_balance=10000.0)
    
    from_date = sample_data["M5"].index[0]
    to_date = sample_data["M5"].index[-1]
    
    backtester.run(
        data=sample_data,
        symbol="XAUUSD",
        from_date=from_date,
        to_date=to_date,
    )
    
    # Equity curve should have multiple points
    assert len(backtester.equity_curve) > 1
    assert backtester.equity_curve[0] == 10000.0


def test_backtester_metrics(sample_data, backtest_config):
    """Test backtest metrics calculation."""
    backtester = Backtester(config=backtest_config, initial_balance=10000.0)
    
    from_date = sample_data["M5"].index[0]
    to_date = sample_data["M5"].index[-1]
    
    results = backtester.run(
        data=sample_data,
        symbol="XAUUSD",
        from_date=from_date,
        to_date=to_date,
    )
    
    # Check metrics are valid
    assert 0 <= results["win_rate"] <= 1
    assert results["profit_factor"] >= 0
    assert results["max_drawdown"] >= 0
    assert isinstance(results["sharpe_ratio"], (int, float))
    assert isinstance(results["sortino_ratio"], (int, float))
