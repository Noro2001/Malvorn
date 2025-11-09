"""
Mock MT5 client for testing and smoke runs.

Generates synthetic OHLC data when real MT5 is unavailable.
"""

from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytz

from src.utils.logger import get_logger

logger = get_logger(__name__)


class MT5ClientMock:
    """Mock MT5 client that generates synthetic data."""
    
    def __init__(
        self,
        login: str = "mock",
        password: str = "mock",
        server: str = "mock",
        path: str = "",
        timezone: str = "Asia/Yerevan",
    ):
        """
        Initialize mock MT5 client.
        
        Args:
            login: Mock account number
            password: Mock password
            server: Mock server name
            path: Not used in mock
            timezone: Timezone for data
        """
        self.login = login
        self.password = password
        self.server = server
        self.timezone = pytz.timezone(timezone)
        self.connected = False
        self._base_prices: dict[str, float] = {}
        
        logger.info("Mock MT5 client initialized")
    
    def connect(self) -> bool:
        """Simulate connection."""
        self.connected = True
        logger.info("Mock MT5 client connected")
        return True
    
    def disconnect(self) -> None:
        """Simulate disconnection."""
        self.connected = False
        logger.info("Mock MT5 client disconnected")
    
    def ensure_connected(self) -> None:
        """Ensure connection is active."""
        if not self.connected:
            self.connect()
    
    def get_account_info(self) -> Optional[dict[str, Any]]:
        """Get mock account information."""
        self.ensure_connected()
        return {
            "login": self.login,
            "name": "Mock Account",
            "server": self.server,
            "currency": "USD",
            "balance": 10000.0,
            "equity": 10000.0,
            "margin": 0.0,
            "margin_free": 10000.0,
            "margin_level": 0.0,
            "leverage": 500,
            "profit": 0.0,
        }
    
    def symbol_select(self, symbol: str) -> bool:
        """Select symbol (always succeeds in mock)."""
        self.ensure_connected()
        logger.debug(f"Mock: Symbol {symbol} selected")
        return True
    
    def get_symbol_info(self, symbol: str) -> Optional[dict[str, Any]]:
        """Get mock symbol information."""
        self.ensure_connected()
        
        # Initialize base price if not set
        if symbol not in self._base_prices:
            # Default prices for common symbols
            defaults = {
                "XAUUSD": 2000.0,
                "EURUSD": 1.1000,
                "GBPUSD": 1.2500,
                "USDJPY": 150.00,
            }
            self._base_prices[symbol] = defaults.get(symbol, 100.0)
        
        base_price = self._base_prices[symbol]
        spread = 0.0001 if "USD" in symbol else 0.01
        
        return {
            "name": symbol,
            "description": f"Mock {symbol}",
            "point": 0.00001 if "USD" in symbol else 0.01,
            "digits": 5 if "USD" in symbol else 2,
            "spread": spread,
            "volume_min": 0.01,
            "volume_max": 10.0,
            "volume_step": 0.01,
            "trade_contract_size": 100000,
            "trade_tick_value": 1.0,
            "trade_tick_size": 0.00001 if "USD" in symbol else 0.01,
            "bid": base_price - spread / 2,
            "ask": base_price + spread / 2,
        }
    
    def _generate_synthetic_bars(
        self,
        symbol: str,
        timeframe: str,
        from_date: datetime,
        to_date: datetime,
    ) -> pd.DataFrame:
        """
        Generate synthetic OHLC data.
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe string
            from_date: Start date
            to_date: End date
            
        Returns:
            DataFrame with synthetic OHLC data
        """
        # Map timeframe to minutes
        tf_minutes = {
            "M1": 1,
            "M5": 5,
            "M15": 15,
            "M30": 30,
            "H1": 60,
            "H4": 240,
            "D1": 1440,
        }
        
        minutes = tf_minutes.get(timeframe, 5)
        
        # Generate time index
        current = from_date.replace(tzinfo=self.timezone)
        end = to_date.replace(tzinfo=self.timezone)
        timestamps = []
        
        while current <= end:
            timestamps.append(current)
            current += timedelta(minutes=minutes)
        
        n_bars = len(timestamps)
        
        # Initialize base price
        if symbol not in self._base_prices:
            defaults = {
                "XAUUSD": 2000.0,
                "EURUSD": 1.1000,
                "GBPUSD": 1.2500,
                "USDJPY": 150.00,
            }
            self._base_prices[symbol] = defaults.get(symbol, 100.0)
        
        base_price = self._base_prices[symbol]
        
        # Generate random walk with trend
        np.random.seed(42)  # Reproducible
        returns = np.random.normal(0.0001, 0.002, n_bars)  # Small drift, volatility
        prices = base_price * np.exp(np.cumsum(returns))
        
        # Generate OHLC
        data = []
        for i, ts in enumerate(timestamps):
            close = prices[i]
            volatility = abs(np.random.normal(0, close * 0.001))
            
            high = close + volatility * np.random.uniform(0.3, 1.0)
            low = close - volatility * np.random.uniform(0.3, 1.0)
            
            if i == 0:
                open_price = base_price
            else:
                open_price = data[-1]["Close"]
            
            data.append({
                "Open": open_price,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": np.random.randint(100, 10000),
                "Spread": 0.0001,
            })
        
        df = pd.DataFrame(data, index=timestamps)
        
        # Update base price for next call
        self._base_prices[symbol] = df["Close"].iloc[-1]
        
        logger.debug(f"Generated {len(df)} synthetic bars for {symbol} {timeframe}")
        return df
    
    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        count: int = 1000,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get synthetic historical bars.
        
        Args:
            symbol: Symbol name
            timeframe: Timeframe (M1, M5, M15, M30, H1, H4, D1)
            count: Number of bars (if dates not specified)
            from_date: Start date
            to_date: End date
            
        Returns:
            DataFrame with OHLC data
        """
        self.ensure_connected()
        self.symbol_select(symbol)
        
        # Determine date range
        if from_date and to_date:
            # Use provided dates - proceed with date range query
            pass  # Dates already set, no action needed
        elif from_date:
            # From date to now
            to_date = datetime.now(self.timezone)
        else:
            # Most recent N bars
            tf_minutes = {
                "M1": 1,
                "M5": 5,
                "M15": 15,
                "M30": 30,
                "H1": 60,
                "H4": 240,
                "D1": 1440,
            }
            minutes = tf_minutes.get(timeframe, 5)
            to_date = datetime.now(self.timezone)
            from_date = to_date - timedelta(minutes=count * minutes)
        
        # Generate synthetic data
        df = self._generate_synthetic_bars(symbol, timeframe, from_date, to_date)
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
        """Simulate order placement (mock always succeeds)."""
        self.ensure_connected()
        self.symbol_select(symbol)
        
        symbol_info = self.get_symbol_info(symbol)
        if not symbol_info:
            return None
        
        entry_price = price or (symbol_info["ask"] if order_type.lower() == "buy" else symbol_info["bid"])
        
        # Generate mock ticket
        ticket = hash(f"{symbol}{order_type}{volume}{datetime.now()}") % 1000000
        
        logger.info(
            f"Mock order placed: {symbol} {order_type.upper()} {volume} lots "
            f"@ {entry_price:.5f} (Ticket: {ticket})"
        )
        
        return {
            "ticket": ticket,
            "symbol": symbol,
            "type": order_type,
            "volume": volume,
            "price": entry_price,
            "sl": sl,
            "tp": tp,
            "time": datetime.now(self.timezone),
        }
    
    def close_position(self, ticket: int) -> bool:
        """Simulate position closure (mock always succeeds)."""
        self.ensure_connected()
        logger.info(f"Mock: Position {ticket} closed")
        return True
    
    def get_open_positions(self, symbol: Optional[str] = None) -> list[dict[str, Any]]:
        """Get open positions (mock returns empty list)."""
        self.ensure_connected()
        return []
    
    def modify_position(
        self,
        ticket: int,
        sl: Optional[float] = None,
        tp: Optional[float] = None,
    ) -> bool:
        """Simulate position modification (mock always succeeds)."""
        self.ensure_connected()
        logger.info(f"Mock: Position {ticket} modified: SL={sl}, TP={tp}")
        return True

