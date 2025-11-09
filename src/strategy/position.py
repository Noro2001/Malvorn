"""
Position tracking and management.

Models open and closed positions with metadata.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Position:
    """Trading position model."""
    
    # Core fields
    ticket: Optional[int] = None
    symbol: str = ""
    direction: int = 0  # 1=long, -1=short
    entry_price: float = 0.0
    volume: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    entry_time: Optional[datetime] = None
    
    # Exit fields
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: float = 0.0
    commission: float = 0.0
    
    # Metadata
    indicator_values: dict[str, Any] = field(default_factory=dict)
    indicator_signals: dict[str, int] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)
    regime: str = ""
    ml_probability: Optional[float] = None
    entry_score: float = 0.0
    
    # State
    is_open: bool = True
    
    def __post_init__(self):
        """Set entry time if not provided."""
        if self.entry_time is None:
            self.entry_time = datetime.now()
    
    def close(
        self,
        exit_price: float,
        commission: float = 0.0,
        exit_time: Optional[datetime] = None,
    ) -> float:
        """
        Close the position.
        
        Args:
            exit_price: Exit price
            commission: Total commission for the trade
            exit_time: Exit timestamp
            
        Returns:
            P&L in account currency
        """
        self.exit_price = exit_price
        self.exit_time = exit_time or datetime.now()
        self.commission = commission
        self.is_open = False
        
        # Calculate P&L
        if self.direction == 1:  # Long
            price_diff = exit_price - self.entry_price
        else:  # Short
            price_diff = self.entry_price - exit_price
        
        # P&L = price_diff * volume * contract_size
        # Simplified: assume pip value
        self.pnl = price_diff * self.volume * 100000 - commission
        
        logger.info(
            f"Position closed: {self.symbol} {self.direction_name()} "
            f"Entry={self.entry_price:.5f}, Exit={exit_price:.5f}, "
            f"P&L={self.pnl:.2f}"
        )
        
        return self.pnl
    
    def direction_name(self) -> str:
        """Get direction as string."""
        return "long" if self.direction == 1 else "short"
    
    def duration_minutes(self) -> float:
        """Calculate position duration in minutes."""
        if not self.exit_time:
            end_time = datetime.now()
        else:
            end_time = self.exit_time
        
        delta = end_time - self.entry_time
        return delta.total_seconds() / 60.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert position to dictionary."""
        return {
            "ticket": self.ticket,
            "symbol": self.symbol,
            "direction": self.direction_name(),
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "volume": self.volume,
            "sl": self.sl,
            "tp": self.tp,
            "pnl": self.pnl,
            "commission": self.commission,
            "entry_time": self.entry_time.isoformat() if self.entry_time else None,
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "duration_minutes": self.duration_minutes(),
            "indicator_values": self.indicator_values,
            "indicator_signals": self.indicator_signals,
            "regime": self.regime,
            "ml_probability": self.ml_probability,
            "entry_score": self.entry_score,
            "is_open": self.is_open,
        }


class PositionTracker:
    """Tracks open and closed positions."""
    
    def __init__(self):
        """Initialize position tracker."""
        self.open_positions: dict[int, Position] = {}
        self.closed_positions: list[Position] = []
        logger.info("Position tracker initialized")
    
    def open_position(self, position: Position) -> None:
        """
        Track a newly opened position.
        
        Args:
            position: Position instance
        """
        if position.ticket is not None:
            self.open_positions[position.ticket] = position
            logger.info(f"Tracking open position: Ticket {position.ticket}")
    
    def close_position(
        self,
        ticket: int,
        exit_price: float,
        commission: float = 0.0,
    ) -> Optional[Position]:
        """
        Close a tracked position.
        
        Args:
            ticket: Position ticket
            exit_price: Exit price
            commission: Total commission
            
        Returns:
            Closed position or None if not found
        """
        position = self.open_positions.pop(ticket, None)
        
        if position is None:
            logger.warning(f"Position {ticket} not found in tracker")
            return None
        
        position.close(exit_price, commission)
        self.closed_positions.append(position)
        
        return position
    
    def get_open_position(self, ticket: int) -> Optional[Position]:
        """Get an open position by ticket."""
        return self.open_positions.get(ticket)
    
    def get_open_count(self) -> int:
        """Get number of open positions."""
        return len(self.open_positions)
    
    def get_closed_positions(self, limit: Optional[int] = None) -> list[Position]:
        """
        Get closed positions.
        
        Args:
            limit: Maximum number to return (most recent)
            
        Returns:
            List of closed positions
        """
        if limit:
            return self.closed_positions[-limit:]
        return self.closed_positions.copy()
    
    def get_total_pnl(self) -> float:
        """Get total P&L from closed positions."""
        return sum(p.pnl for p in self.closed_positions)
    
    def get_win_rate(self) -> float:
        """Calculate win rate from closed positions."""
        if not self.closed_positions:
            return 0.0
        
        wins = sum(1 for p in self.closed_positions if p.pnl > 0)
        return wins / len(self.closed_positions)
    
    def get_stats(self) -> dict[str, Any]:
        """Get position statistics."""
        if not self.closed_positions:
            return {
                "total_trades": 0,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "avg_pnl": 0.0,
                "best_trade": 0.0,
                "worst_trade": 0.0,
            }
        
        pnls = [p.pnl for p in self.closed_positions]
        
        return {
            "total_trades": len(self.closed_positions),
            "total_pnl": sum(pnls),
            "win_rate": self.get_win_rate(),
            "avg_pnl": sum(pnls) / len(pnls),
            "best_trade": max(pnls),
            "worst_trade": min(pnls),
            "open_positions": len(self.open_positions),
        }

