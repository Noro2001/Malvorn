"""
MetaTrader 5 client for connection, data retrieval, and order execution.

Handles initialization, reconnection logic, and all MT5 API interactions.
"""

from datetime import datetime, timedelta
from typing import Any, Optional

import MetaTrader5 as mt5
import pandas as pd
import pytz

from src.utils.logger import get_logger
from src.utils.retry import retry_on_exception

logger = get_logger(__name__)


class MT5Client:
    """MetaTrader 5 client wrapper."""
    
    def __init__(
        self,
        login: str,
        password: str,
        server: str,
        path: str = "",
        timezone: str = "Asia/Yerevan",
    ):
        """
        Initialize MT5 client.
        
        Args:
            login: MT5 account number
            password: MT5 password
            server: MT5 server name
            path: Path to MT5 terminal (optional)
            timezone: Timezone for data
        """
        self.login = int(login)
        self.password = password
        self.server = server
        self.path = path or None
        self.timezone = pytz.timezone(timezone)
        self.connected = False
        
        logger.info(f"MT5 client initialized for account {login} on {server}")
    
    @retry_on_exception(max_attempts=3, exceptions=(Exception,))
    def connect(self) -> bool:
        """
        Connect to MT5 terminal.
        
        Returns:
            True if connected successfully
            
        Raises:
            ConnectionError: If connection fails
        """
        # Initialize MT5
        if self.path:
            initialized = mt5.initialize(path=self.path)
        else:
            initialized = mt5.initialize()
        
        if not initialized:
            error = mt5.last_error()
            raise ConnectionError(f"MT5 initialization failed: {error}")
        
        # Login
        authorized = mt5.login(
            login=self.login,
            password=self.password,
            server=self.server,
        )
        
        if not authorized:
            error = mt5.last_error()
            mt5.shutdown()
            raise ConnectionError(f"MT5 login failed: {error}")
        
        self.connected = True
        account_info = mt5.account_info()
        
        if account_info:
            logger.info(
                f"Connected to MT5: {account_info.name}, "
                f"Balance: {account_info.balance}, "
                f"Leverage: 1:{account_info.leverage}"
            )
        
        return True
    
    def disconnect(self) -> None:
        """Disconnect from MT5 terminal."""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")
    
    def ensure_connected(self) -> None:
        """Ensure connection is active, reconnect if needed."""
        if not self.connected or not mt5.terminal_info():
            logger.warning("MT5 connection lost, reconnecting...")
            self.connect()
    
    def get_account_info(self) -> Optional[dict[str, Any]]:
        """
        Get account information.
        
        Returns:
            Dictionary with account info or None if error
        """
        self.ensure_connected()
        
        account_info = mt5.account_info()
        if account_info is None:
            logger.error(f"Failed to get account info: {mt5.last_error()}")
            return None
        
        return {
            "login": account_info.login,
            "name": account_info.name,
            "server": account_info.server,
            "currency": account_info.currency,
            "balance": account_info.balance,
            "equity": account_info.equity,
            "margin": account_info.margin,
            "margin_free": account_info.margin_free,
            "margin_level": account_info.margin_level,
            "leverage": account_info.leverage,
            "profit": account_info.profit,
        }
    
    def symbol_select(self, symbol: str) -> bool:
        """
        Select symbol for trading (enable in Market Watch).
        
        Args:
            symbol: Symbol name
            
        Returns:
            True if successful
        """
        self.ensure_connected()
        
        selected = mt5.symbol_select(symbol, True)
        if not selected:
            logger.error(f"Failed to select symbol {symbol}: {mt5.last_error()}")
            return False
        
        logger.info(f"Symbol {symbol} selected")
        return True
    
    def get_symbol_info(self, symbol: str) -> Optional[dict[str, Any]]:
        """
        Get symbol information.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Dictionary with symbol info or None if error
        """
        self.ensure_connected()
        self.symbol_select(symbol)
        
        info = mt5.symbol_info(symbol)
        if info is None:
            logger.error(f"Failed to get symbol info for {symbol}: {mt5.last_error()}")
            return None
        
        return {
            "name": info.name,
            "description": info.description,
            "point": info.point,
            "digits": info.digits,
            "spread": info.spread,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "trade_contract_size": info.trade_contract_size,
            "trade_tick_value": info.trade_tick_value,
            "trade_tick_size": info.trade_tick_size,
            "bid": info.bid,
            "ask": info.ask,
        }
    
    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        count: int = 1000,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get historical bars (OHLCV data).
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe (M1, M5, M15, M30, H1, H4, D1, W1, MN1)
            count: Number of bars (if dates not specified)
            from_date: Start date
            to_date: End date
            
        Returns:
            DataFrame with OHLCV data or None if error
        """
        self.ensure_connected()
        self.symbol_select(symbol)
        
        # Map timeframe string to MT5 constant
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
            "W1": mt5.TIMEFRAME_W1,
            "MN1": mt5.TIMEFRAME_MN1,
        }
        
        tf = tf_map.get(timeframe)
        if tf is None:
            logger.error(f"Invalid timeframe: {timeframe}")
            return None
        
        # Get bars
        if from_date and to_date:
            # Date range query
            bars = mt5.copy_rates_range(symbol, tf, from_date, to_date)
        elif from_date:
            # From date to now
            bars = mt5.copy_rates_from(symbol, tf, from_date, count)
        else:
            # Most recent N bars
            bars = mt5.copy_rates_from_pos(symbol, tf, 0, count)
        
        if bars is None or len(bars) == 0:
            logger.error(f"Failed to get bars for {symbol} {timeframe}: {mt5.last_error()}")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(bars)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df["time"] = df["time"].dt.tz_convert(self.timezone)
        df = df.set_index("time")
        
        # Rename columns
        df = df.rename(columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "tick_volume": "Volume",
            "spread": "Spread",
        })
        
        logger.debug(f"Retrieved {len(df)} bars for {symbol} {timeframe}")
        return df
    
    def place_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        price: Optional[float] = None,
        sl: Optional[float] = None,
        tp: Optional[float] = None,
        comment: str = "",
        magic: int = 234000,
    ) -> Optional[dict[str, Any]]:
        """
        Place an order.
        
        Args:
            symbol: Symbol name
            order_type: "buy" or "sell"
            volume: Volume in lots
            price: Entry price (None for market order)
            sl: Stop loss price
            tp: Take profit price
            comment: Order comment
            magic: Magic number
            
        Returns:
            Dictionary with order result or None if failed
        """
        self.ensure_connected()
        self.symbol_select(symbol)
        
        # Get symbol info
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.error(f"Symbol info not found for {symbol}")
            return None
        
        # Determine order type
        if order_type.lower() == "buy":
            trade_type = mt5.ORDER_TYPE_BUY
            price = price or symbol_info.ask
        elif order_type.lower() == "sell":
            trade_type = mt5.ORDER_TYPE_SELL
            price = price or symbol_info.bid
        else:
            logger.error(f"Invalid order type: {order_type}")
            return None
        
        # Round volume to step
        volume = round(volume / symbol_info.volume_step) * symbol_info.volume_step
        volume = max(symbol_info.volume_min, min(volume, symbol_info.volume_max))
        
        # Prepare request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": trade_type,
            "price": price,
            "deviation": 20,
            "magic": magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        if sl:
            request["sl"] = sl
        if tp:
            request["tp"] = tp
        
        # Send order
        result = mt5.order_send(request)
        
        if result is None:
            logger.error(f"Order send failed: {mt5.last_error()}")
            return None
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.retcode} - {result.comment}")
            return None
        
        logger.info(
            f"Order placed: {symbol} {order_type.upper()} {volume} lots "
            f"@ {result.price} (Ticket: {result.order})"
        )
        
        return {
            "ticket": result.order,
            "symbol": symbol,
            "type": order_type,
            "volume": volume,
            "price": result.price,
            "sl": sl,
            "tp": tp,
            "time": datetime.now(self.timezone),
        }
    
    def close_position(self, ticket: int) -> bool:
        """
        Close a position by ticket.
        
        Args:
            ticket: Position ticket number
            
        Returns:
            True if closed successfully
        """
        self.ensure_connected()
        
        # Get position info
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            logger.error(f"Position {ticket} not found")
            return False
        
        position = position[0]
        
        # Prepare close request
        if position.type == mt5.ORDER_TYPE_BUY:
            trade_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(position.symbol).bid
        else:
            trade_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(position.symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": trade_type,
            "position": ticket,
            "price": price,
            "deviation": 20,
            "magic": position.magic,
            "comment": "Close position",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        
        if result is None:
            logger.error(f"Close position failed: {mt5.last_error()}")
            return False
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Close position failed: {result.retcode} - {result.comment}")
            return False
        
        logger.info(f"Position {ticket} closed @ {result.price}")
        return True
    
    def get_open_positions(self, symbol: Optional[str] = None) -> list[dict[str, Any]]:
        """
        Get open positions.
        
        Args:
            symbol: Filter by symbol (optional)
            
        Returns:
            List of position dictionaries
        """
        self.ensure_connected()
        
        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()
        
        if positions is None:
            return []
        
        return [
            {
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "buy" if pos.type == mt5.ORDER_TYPE_BUY else "sell",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "price_current": pos.price_current,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": pos.profit,
                "time": datetime.fromtimestamp(pos.time, tz=self.timezone),
            }
            for pos in positions
        ]
    
    def modify_position(
        self,
        ticket: int,
        sl: Optional[float] = None,
        tp: Optional[float] = None,
    ) -> bool:
        """
        Modify position SL/TP.
        
        Args:
            ticket: Position ticket
            sl: New stop loss (optional)
            tp: New take profit (optional)
            
        Returns:
            True if modified successfully
        """
        self.ensure_connected()
        
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            logger.error(f"Position {ticket} not found")
            return False
        
        position = position[0]
        
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": ticket,
        }
        
        if sl is not None:
            request["sl"] = sl
        if tp is not None:
            request["tp"] = tp
        
        result = mt5.order_send(request)
        
        if result is None:
            logger.error(f"Modify position failed: {mt5.last_error()}")
            return False
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Modify position failed: {result.retcode} - {result.comment}")
            return False
        
        logger.info(f"Position {ticket} modified: SL={sl}, TP={tp}")
        return True

