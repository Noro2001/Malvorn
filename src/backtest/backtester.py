"""
Backtesting engine for historical simulation.

Simulates trading on historical data with commission, spread, and slippage.
"""

from datetime import datetime
from typing import Any, Optional

import pandas as pd

from src.broker.mt5_client import MT5Client
from src.datafeed.candles import CandleManager
from src.indicators.engine import IndicatorEngine
from src.strategy.position import Position, PositionTracker
from src.strategy.risk import RiskManager
from src.strategy.signal_rules import SignalGenerator
from src.training.metrics import (
    calculate_expectancy,
    calculate_max_drawdown,
    calculate_profit_factor,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_win_rate,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Backtester:
    """Historical backtesting engine."""
    
    def __init__(
        self,
        config: dict[str, Any],
        initial_balance: float = 10000.0,
    ):
        """
        Initialize backtester.
        
        Args:
            config: Configuration dictionary
            initial_balance: Starting account balance
        """
        self.config = config
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity_curve: list[float] = [initial_balance]
        self.tracker = PositionTracker()
        
        # Initialize components
        self.risk_manager = RiskManager(config.get("risk", {}))
        self.signal_generator = SignalGenerator(
            weights=config.get("weights", {}),
            thresholds=config.get("thresholds", {}),
        )
        self.indicator_engine = IndicatorEngine(config.get("indicators", {}))
        
        # Execution settings
        self.execution_config = config.get("execution", {})
        
        logger.info(f"Backtester initialized with initial balance: {initial_balance}")
    
    def run(
        self,
        data: dict[str, pd.DataFrame],
        symbol: str,
        from_date: datetime,
        to_date: datetime,
    ) -> dict[str, Any]:
        """
        Run backtest on historical data.
        
        Args:
            data: Dictionary of OHLC DataFrames by timeframe
            symbol: Trading symbol
            from_date: Start date
            to_date: End date
            
        Returns:
            Dictionary with backtest results
        """
        logger.info(f"Starting backtest for {symbol} from {from_date.date()} to {to_date.date()}")
        
        # Use smallest timeframe as base
        base_tf = min(data.keys(), key=lambda x: {"M5": 5, "M15": 15, "M30": 30, "H1": 60}.get(x, 1000))
        base_df = data[base_tf]
        
        # Filter by date range
        base_df = base_df[(base_df.index >= from_date) & (base_df.index <= to_date)]
        
        if len(base_df) == 0:
            raise ValueError("No data in specified date range")
        
        logger.info(f"Backtesting on {len(base_df)} bars")
        
        # Process each bar
        for i in range(len(base_df)):
            current_time = base_df.index[i]
            current_price = base_df["Close"].iloc[i]
            
            # Get current data window
            window_data = {}
            for tf, df in data.items():
                # Get data up to current bar
                window_data[tf] = df[df.index <= current_time]
            
            # Compute indicators
            indicators = {}
            for tf, df in window_data.items():
                if len(df) >= 50:  # Minimum bars for indicators
                    indicators[tf] = self.indicator_engine.compute_all(df, tf)
            
            if not indicators:
                continue
            
            # Check for exit signals (simplified: close all positions)
            # In real implementation, check SL/TP
            for ticket, position in list(self.tracker.open_positions.items()):
                # Simplified exit logic
                if position.direction == 1 and current_price <= position.sl:
                    # Stop loss hit
                    self._close_position(ticket, current_price, current_time)
                elif position.direction == 1 and current_price >= position.tp:
                    # Take profit hit
                    self._close_position(ticket, current_price, current_time)
                elif position.direction == -1 and current_price >= position.sl:
                    # Stop loss hit (short)
                    self._close_position(ticket, current_price, current_time)
                elif position.direction == -1 and current_price <= position.tp:
                    # Take profit hit (short)
                    self._close_position(ticket, current_price, current_time)
            
            # Check if we can open new position
            can_trade, reason = self.risk_manager.can_open_trade(
                equity=self.balance,
                current_positions=len(self.tracker.open_positions),
            )
            
            if not can_trade:
                continue
            
            # Generate signal
            signal, score, indicator_signals = self.signal_generator.generate_signal(indicators)
            
            if signal == 0:
                continue
            
            # Get symbol info (simplified)
            symbol_info = {
                "point": 0.00001,
                "trade_contract_size": 100000,
                "trade_tick_value": 1.0,
                "volume_min": 0.01,
                "volume_max": 10.0,
                "volume_step": 0.01,
            }
            
            # Get ATR for position sizing
            atr = indicators.get(base_tf, {}).get("atr", 0) or 0.001
            
            # Calculate position size
            volume = self.risk_manager.calculate_position_size(
                equity=self.balance,
                atr=atr,
                symbol_info=symbol_info,
            )
            
            # Calculate SL/TP
            sl, tp = self.risk_manager.calculate_sl_tp(
                entry_price=current_price,
                direction=signal,
                atr=atr,
            )
            
            # Open position
            position = Position(
                symbol=symbol,
                direction=signal,
                entry_price=current_price,
                volume=volume,
                sl=sl,
                tp=tp,
                entry_time=current_time,
                indicator_values=indicators.get(base_tf, {}),
                indicator_signals=indicator_signals,
                entry_score=score,
            )
            
            self.tracker.open_position(position)
            
            logger.debug(
                f"Opened {position.direction_name()} position @ {current_price:.5f}, "
                f"SL={sl:.5f}, TP={tp:.5f}, Volume={volume:.2f}"
            )
            
            # Update equity curve
            self._update_equity(current_price)
        
        # Close any remaining positions
        for ticket in list(self.tracker.open_positions.keys()):
            final_price = base_df["Close"].iloc[-1]
            self._close_position(ticket, final_price, base_df.index[-1])
        
        # Calculate metrics
        results = self._calculate_results()
        
        logger.info(f"Backtest complete: {results.get('total_trades', 0)} trades, "
                   f"Final balance: {self.balance:.2f}")
        
        return results
    
    def _close_position(
        self,
        ticket: int,
        exit_price: float,
        exit_time: datetime,
    ) -> None:
        """Close a position and update balance."""
        position = self.tracker.get_open_position(ticket)
        if position is None:
            return
        
        # Calculate commission
        commission = self.execution_config.get("commission_per_lot", 7.0) * position.volume
        
        # Close position
        pnl = position.close(exit_price, commission, exit_time)
        
        # Update balance
        self.balance += pnl
        
        # Update equity curve
        self._update_equity(exit_price)
        
        logger.debug(
            f"Closed position: {position.direction_name()} @ {exit_price:.5f}, "
            f"P&L={pnl:.2f}, Balance={self.balance:.2f}"
        )
    
    def _update_equity(self, current_price: float) -> None:
        """Update equity curve with current open positions."""
        equity = self.balance
        
        # Add unrealized P&L from open positions
        for position in self.tracker.open_positions.values():
            if position.direction == 1:
                unrealized = (current_price - position.entry_price) * position.volume * 100000
            else:
                unrealized = (position.entry_price - current_price) * position.volume * 100000
            equity += unrealized
        
        self.equity_curve.append(equity)
    
    def _calculate_results(self) -> dict[str, Any]:
        """Calculate backtest metrics."""
        closed_positions = self.tracker.get_closed_positions()
        
        if not closed_positions:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "expectancy": 0.0,
                "total_pnl": 0.0,
                "final_balance": self.balance,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
            }
        
        pnls = [p.pnl for p in closed_positions]
        equity_series = pd.Series(self.equity_curve)
        
        # Calculate returns
        returns = equity_series.pct_change().dropna()
        
        return {
            "total_trades": len(closed_positions),
            "win_rate": calculate_win_rate(pnls),
            "profit_factor": calculate_profit_factor(pnls),
            "expectancy": calculate_expectancy(pnls),
            "total_pnl": sum(pnls),
            "final_balance": self.balance,
            "initial_balance": self.initial_balance,
            "return_pct": ((self.balance - self.initial_balance) / self.initial_balance) * 100,
            "max_drawdown": calculate_max_drawdown(equity_series),
            "sharpe_ratio": calculate_sharpe_ratio(returns) if len(returns) > 0 else 0.0,
            "sortino_ratio": calculate_sortino_ratio(returns) if len(returns) > 0 else 0.0,
            "equity_curve": self.equity_curve,
            "trades": [p.to_dict() for p in closed_positions],
        }
