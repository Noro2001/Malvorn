"""
State persistence and CSV logging for Malvorn.

Handles saving/loading of weights, thresholds, and trade history.
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.utils.logger import get_logger
from src.utils.retry import retry_on_exception

logger = get_logger(__name__)


class StateStorage:
    """Manages persistent state storage."""
    
    def __init__(self, state_dir: str = "data/state"):
        """
        Initialize state storage.
        
        Args:
            state_dir: Directory for state files
        """
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"State storage initialized: {self.state_dir}")
    
    @retry_on_exception(max_attempts=3, exceptions=(IOError, OSError))
    def save_json(self, filename: str, data: dict[str, Any]) -> None:
        """
        Save data to JSON file.
        
        Args:
            filename: Filename (relative to state_dir)
            data: Dictionary to save
        """
        filepath = self.state_dir / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.debug(f"Saved state to {filepath}")
    
    @retry_on_exception(max_attempts=3, exceptions=(IOError, OSError))
    def load_json(self, filename: str, default: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Load data from JSON file.
        
        Args:
            filename: Filename (relative to state_dir)
            default: Default value if file not found
            
        Returns:
            Loaded data or default
        """
        filepath = self.state_dir / filename
        
        if not filepath.exists():
            if default is not None:
                logger.info(f"State file not found: {filepath}, using default")
                return default
            else:
                raise FileNotFoundError(f"State file not found: {filepath}")
        
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        logger.debug(f"Loaded state from {filepath}")
        return data
    
    def save_weights(self, weights: dict[str, float]) -> None:
        """Save indicator weights."""
        self.save_json("weights.json", {
            "weights": weights,
            "updated_at": datetime.now().isoformat(),
        })
    
    def load_weights(self, default: Optional[dict[str, float]] = None) -> dict[str, float]:
        """Load indicator weights."""
        data = self.load_json("weights.json", default={"weights": default} if default else None)
        return data["weights"]
    
    def save_thresholds(self, thresholds: dict[str, float]) -> None:
        """Save entry thresholds."""
        self.save_json("thresholds.json", {
            "thresholds": thresholds,
            "updated_at": datetime.now().isoformat(),
        })
    
    def load_thresholds(self, default: Optional[dict[str, float]] = None) -> dict[str, float]:
        """Load entry thresholds."""
        data = self.load_json("thresholds.json", default={"thresholds": default} if default else None)
        return data["thresholds"]
    
    def file_exists(self, filename: str) -> bool:
        """Check if state file exists."""
        return (self.state_dir / filename).exists()


class TradeLogger:
    """Logs trades to CSV file."""
    
    def __init__(self, csv_path: str = "data/trades.csv"):
        """
        Initialize trade logger.
        
        Args:
            csv_path: Path to CSV file
        """
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create file with headers if it doesn't exist
        if not self.csv_path.exists():
            self._create_file()
        
        logger.info(f"Trade logger initialized: {self.csv_path}")
    
    def _create_file(self) -> None:
        """Create CSV file with headers."""
        headers = [
            "timestamp",
            "symbol",
            "direction",
            "entry_price",
            "exit_price",
            "sl",
            "tp",
            "volume",
            "pnl",
            "commission",
            "indicators",
            "regime",
            "ml_prob",
            "duration_minutes",
        ]
        
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
        
        logger.info(f"Created trade log file: {self.csv_path}")
    
    @retry_on_exception(max_attempts=3, exceptions=(IOError, OSError))
    def log_trade(self, trade_data: dict[str, Any]) -> None:
        """
        Log a trade to CSV.
        
        Args:
            trade_data: Dictionary with trade information
        """
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                trade_data.get("timestamp", datetime.now().isoformat()),
                trade_data.get("symbol", ""),
                trade_data.get("direction", ""),
                trade_data.get("entry_price", 0),
                trade_data.get("exit_price", 0),
                trade_data.get("sl", 0),
                trade_data.get("tp", 0),
                trade_data.get("volume", 0),
                trade_data.get("pnl", 0),
                trade_data.get("commission", 0),
                json.dumps(trade_data.get("indicators", {})),
                trade_data.get("regime", ""),
                trade_data.get("ml_prob", ""),
                trade_data.get("duration_minutes", 0),
            ])
        
        logger.info(
            f"Logged trade: {trade_data.get('symbol')} {trade_data.get('direction')} "
            f"P&L: {trade_data.get('pnl', 0):.2f}"
        )
    
    def load_trades(self) -> pd.DataFrame:
        """
        Load all trades from CSV.
        
        Returns:
            DataFrame with trade history
        """
        if not self.csv_path.exists():
            return pd.DataFrame()
        
        df = pd.read_csv(self.csv_path)
        
        # Parse indicators JSON if present
        if "indicators" in df.columns and len(df) > 0:
            df["indicators"] = df["indicators"].apply(
                lambda x: json.loads(x) if isinstance(x, str) else {}
            )
        
        return df
    
    def get_recent_trades(self, n: int = 20) -> pd.DataFrame:
        """Get N most recent trades."""
        df = self.load_trades()
        if len(df) == 0:
            return df
        return df.tail(n)

