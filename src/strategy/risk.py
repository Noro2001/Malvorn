"""
Risk management for trading strategy.

ATR-based stops, position sizing, daily loss limits, and trading windows.
"""

from datetime import datetime
from typing import Any, Optional

from src.utils.logger import get_logger
from src.utils.timebox import TradingTimeBox

logger = get_logger(__name__)


class RiskManager:
    """Risk management system."""
    
    def __init__(
        self,
        config: dict[str, Any],
        timezone: str = "Asia/Yerevan",
    ):
        """
        Initialize risk manager.
        
        Args:
            config: Risk configuration
            timezone: Timezone for time-based checks
        """
        self.config = config
        self.timezone = timezone
        
        # Daily tracking
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset = datetime.now()
        
        # Trading time box
        trading_hours = config.get("trading_hours", {})
        self.timebox = TradingTimeBox(
            enabled=trading_hours.get("enabled", True),
            start_time=trading_hours.get("start", "09:00"),
            end_time=trading_hours.get("end", "21:00"),
            timezone=trading_hours.get("timezone", timezone),
            exclude_weekends=trading_hours.get("exclude_weekends", True),
            holidays=trading_hours.get("holidays", []),
        )
        
        logger.info(f"Risk manager initialized: {config}")
    
    def calculate_position_size(
        self,
        equity: float,
        atr: float,
        symbol_info: dict[str, Any],
        vol_scale: float = 1.0,
    ) -> float:
        """
        Calculate position size based on risk percentage and ATR.
        
        Args:
            equity: Account equity
            atr: Average True Range
            symbol_info: Symbol information
            vol_scale: Volatility scaling factor (from vol forecast)
            
        Returns:
            Position size in lots
        """
        # Risk amount in account currency
        risk_pct = self.config.get("risk_per_trade_pct", 1.0) * vol_scale
        risk_amount = equity * (risk_pct / 100.0)
        
        # ATR-based stop loss in price units
        atr_mult = self.config.get("atr_multiplier_sl", 2.0)
        sl_distance = atr * atr_mult
        
        # Position size calculation
        # For forex: risk_amount / (sl_distance * pip_value * lot_size)
        point = symbol_info.get("point", 0.00001)
        contract_size = symbol_info.get("trade_contract_size", 100000)
        tick_value = symbol_info.get("trade_tick_value", 1.0)
        
        # Calculate lots
        sl_pips = sl_distance / point
        pip_value = tick_value * (contract_size / 10)  # Approximate
        
        if sl_pips > 0 and pip_value > 0:
            lots = risk_amount / (sl_pips * pip_value)
        else:
            lots = self.config.get("lot_min", 0.01)
        
        # Apply lot constraints
        lot_min = symbol_info.get("volume_min", self.config.get("lot_min", 0.01))
        lot_max = symbol_info.get("volume_max", self.config.get("lot_max", 10.0))
        lot_step = symbol_info.get("volume_step", self.config.get("lot_step", 0.01))
        
        lots = max(lot_min, min(lots, lot_max))
        lots = round(lots / lot_step) * lot_step
        
        logger.debug(
            f"Position size calculated: {lots:.2f} lots "
            f"(risk={risk_pct:.1f}%, ATR={atr:.5f}, SL={sl_distance:.5f})"
        )
        
        return lots
    
    def calculate_sl_tp(
        self,
        entry_price: float,
        direction: int,
        atr: float,
    ) -> tuple[float, float]:
        """
        Calculate stop-loss and take-profit prices.
        
        Args:
            entry_price: Entry price
            direction: Trade direction (1=long, -1=short)
            atr: Average True Range
            
        Returns:
            Tuple of (stop_loss, take_profit)
        """
        atr_mult_sl = self.config.get("atr_multiplier_sl", 2.0)
        atr_mult_tp = self.config.get("atr_multiplier_tp", 3.0)
        
        sl_distance = atr * atr_mult_sl
        tp_distance = atr * atr_mult_tp
        
        if direction == 1:  # Long
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:  # Short
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance
        
        return sl, tp
    
    def check_daily_limits(self) -> tuple[bool, Optional[str]]:
        """
        Check if daily trading limits are exceeded.
        
        Returns:
            Tuple of (can_trade, reason)
        """
        # Reset daily counters if new day
        now = datetime.now()
        if now.date() > self.last_reset.date():
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset = now
            logger.info("Daily counters reset")
        
        # Check daily loss limit
        max_daily_loss_pct = self.config.get("max_daily_loss_pct", 3.0)
        if self.daily_pnl < 0 and abs(self.daily_pnl) > max_daily_loss_pct:
            return False, f"Daily loss limit exceeded: {self.daily_pnl:.2f}%"
        
        # Check daily trade limit
        max_daily_trades = self.config.get("max_daily_trades", 10)
        if self.daily_trades >= max_daily_trades:
            return False, f"Daily trade limit reached: {self.daily_trades}/{max_daily_trades}"
        
        return True, None
    
    def check_position_limits(self, current_positions: int) -> tuple[bool, Optional[str]]:
        """
        Check if position limits allow new trade.
        
        Args:
            current_positions: Number of currently open positions
            
        Returns:
            Tuple of (can_trade, reason)
        """
        max_positions = self.config.get("max_positions", 1)
        
        if current_positions >= max_positions:
            return False, f"Position limit reached: {current_positions}/{max_positions}"
        
        return True, None
    
    def check_trading_hours(self) -> tuple[bool, Optional[str]]:
        """
        Check if trading is allowed based on time.
        
        Returns:
            Tuple of (can_trade, reason)
        """
        if not self.timebox.is_trading_allowed():
            reason = self.timebox.get_reason_blocked()
            return False, reason
        
        return True, None
    
    def can_open_trade(
        self,
        equity: float,
        current_positions: int,
    ) -> tuple[bool, Optional[str]]:
        """
        Comprehensive check if new trade can be opened.
        
        Args:
            equity: Account equity
            current_positions: Number of open positions
            
        Returns:
            Tuple of (can_trade, reason)
        """
        # Check daily limits
        can_trade, reason = self.check_daily_limits()
        if not can_trade:
            return False, reason
        
        # Check position limits
        can_trade, reason = self.check_position_limits(current_positions)
        if not can_trade:
            return False, reason
        
        # Check trading hours
        can_trade, reason = self.check_trading_hours()
        if not can_trade:
            return False, reason
        
        return True, None
    
    def record_trade(self, pnl: float, pnl_pct: float) -> None:
        """
        Record a closed trade for daily tracking.
        
        Args:
            pnl: P&L in account currency
            pnl_pct: P&L as percentage of equity
        """
        self.daily_pnl += pnl_pct
        self.daily_trades += 1
        
        logger.info(
            f"Trade recorded: P&L={pnl:.2f} ({pnl_pct:.2f}%), "
            f"Daily: {self.daily_pnl:.2f}%, Trades={self.daily_trades}"
        )
    
    def get_daily_stats(self) -> dict[str, Any]:
        """Get daily risk statistics."""
        return {
            "daily_pnl_pct": self.daily_pnl,
            "daily_trades": self.daily_trades,
            "max_daily_loss_pct": self.config.get("max_daily_loss_pct", 3.0),
            "max_daily_trades": self.config.get("max_daily_trades", 10),
            "remaining_risk_pct": self.config.get("max_daily_loss_pct", 3.0) + min(0, self.daily_pnl),
            "remaining_trades": self.config.get("max_daily_trades", 10) - self.daily_trades,
        }

