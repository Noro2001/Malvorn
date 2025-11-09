"""
Performance metrics calculation.

Computes trading metrics: Sharpe, Sortino, win rate, profit factor, etc.
"""

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate Sharpe ratio from returns."""
    if len(returns) == 0:
        return 0.0
    
    # Remove NaN and infinite values
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    mean_return = excess_returns.mean()
    std_return = excess_returns.std()
    
    if std_return == 0:
        return 0.0
    
    return float(np.sqrt(252) * mean_return / std_return)


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate Sortino ratio (downside deviation)."""
    if len(returns) == 0:
        return 0.0
    
    # Remove NaN and infinite values
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return 0.0
    
    downside_std = downside_returns.std()
    if downside_std == 0:
        return 0.0
    
    return float(np.sqrt(252) * excess_returns.mean() / downside_std)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown."""
    if len(equity_curve) == 0:
        return 0.0
    
    # Remove NaN and infinite values
    equity_curve = equity_curve.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(equity_curve) == 0:
        return 0.0
    
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    drawdown = drawdown.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(drawdown) == 0:
        return 0.0
    
    return float(abs(drawdown.min()))


def calculate_win_rate(pnls: list[float]) -> float:
    """Calculate win rate from P&L list."""
    if not pnls:
        return 0.0
    
    # Filter out NaN and infinite values
    valid_pnls = [pnl for pnl in pnls if np.isfinite(pnl)]
    
    if not valid_pnls:
        return 0.0
    
    wins = sum(1 for pnl in valid_pnls if pnl > 0)
    return float(wins / len(valid_pnls))


def calculate_profit_factor(pnls: list[float]) -> float:
    """Calculate profit factor (gross profit / gross loss)."""
    if not pnls:
        return 0.0
    
    # Filter out NaN and infinite values
    valid_pnls = [pnl for pnl in pnls if np.isfinite(pnl)]
    
    if not valid_pnls:
        return 0.0
    
    gross_profit = sum(pnl for pnl in valid_pnls if pnl > 0)
    gross_loss = abs(sum(pnl for pnl in valid_pnls if pnl < 0))
    
    if gross_loss == 0:
        return float('inf') if gross_profit > 0 else 0.0
    
    return float(gross_profit / gross_loss)


def calculate_expectancy(pnls: list[float]) -> float:
    """Calculate expectancy (average P&L per trade)."""
    if not pnls:
        return 0.0
    
    # Filter out NaN and infinite values
    valid_pnls = [pnl for pnl in pnls if np.isfinite(pnl)]
    
    if not valid_pnls:
        return 0.0
    
    return float(sum(valid_pnls) / len(valid_pnls))
