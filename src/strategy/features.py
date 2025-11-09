"""
Feature engineering for trading strategy.

Assembles and normalizes features from indicators with strict anti-look-ahead bias.
"""

from typing import Any

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Feature engineering for trading signals."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.feature_names: list[str] = []
        logger.info("Feature engineer initialized")
    
    def create_features(
        self,
        indicators: dict[str, dict[str, Any]],
        data: dict[str, pd.DataFrame],
    ) -> dict[str, float]:
        """
        Create features from indicators and price data.
        
        Args:
            indicators: Dictionary of indicators by timeframe
            data: Dictionary of OHLC data by timeframe
            
        Returns:
            Dictionary of feature values
        """
        features: dict[str, float] = {}
        
        # Indicator values (current)
        for tf, ind in indicators.items():
            prefix = f"{tf}_"
            
            features[f"{prefix}rsi"] = ind.get("rsi", 0) or 0
            features[f"{prefix}macd"] = ind.get("macd", 0) or 0
            features[f"{prefix}macd_hist"] = ind.get("macd_histogram", 0) or 0
            features[f"{prefix}cci"] = ind.get("cci", 0) or 0
            features[f"{prefix}stoch_k"] = ind.get("stoch_k", 0) or 0
            features[f"{prefix}stoch_d"] = ind.get("stoch_d", 0) or 0
            features[f"{prefix}atr"] = ind.get("atr", 0) or 0
        
        # Price-based features (NO LOOK-AHEAD)
        for tf, df in data.items():
            if len(df) < 20:
                continue
            
            prefix = f"{tf}_"
            
            # Recent returns
            features[f"{prefix}return_1"] = self._safe_return(df, 1)
            features[f"{prefix}return_5"] = self._safe_return(df, 5)
            features[f"{prefix}return_10"] = self._safe_return(df, 10)
            
            # Volatility
            features[f"{prefix}volatility"] = self._safe_volatility(df, 10)
            
            # Range
            features[f"{prefix}range_pct"] = self._safe_range(df)
        
        self.feature_names = list(features.keys())
        return features
    
    def _safe_return(self, df: pd.DataFrame, periods: int) -> float:
        """Calculate return over N periods (no look-ahead)."""
        if len(df) < periods + 1:
            return 0.0
        
        try:
            current = df["Close"].iloc[-1]
            past = df["Close"].iloc[-(periods + 1)]
            return float((current - past) / past)
        except Exception:
            return 0.0
    
    def _safe_volatility(self, df: pd.DataFrame, periods: int) -> float:
        """Calculate volatility over N periods (no look-ahead)."""
        if len(df) < periods + 1:
            return 0.0
        
        try:
            returns = df["Close"].pct_change().iloc[-(periods + 1):-1]
            return float(returns.std())
        except Exception:
            return 0.0
    
    def _safe_range(self, df: pd.DataFrame) -> float:
        """Calculate last candle range as % of close."""
        if len(df) < 1:
            return 0.0
        
        try:
            last = df.iloc[-1]
            range_val = last["High"] - last["Low"]
            return float(range_val / last["Close"])
        except Exception:
            return 0.0
    
    def normalize_features(self, features: dict[str, float]) -> dict[str, float]:
        """
        Normalize features to [-1, 1] range.
        
        Args:
            features: Raw feature dictionary
            
        Returns:
            Normalized features
        """
        normalized = {}
        
        for name, value in features.items():
            if "rsi" in name or "stoch" in name:
                # Already in [0, 100], normalize to [-1, 1]
                normalized[name] = (value / 50.0) - 1.0
            elif "return" in name:
                # Returns typically in [-0.1, 0.1], clip to [-1, 1]
                normalized[name] = max(-1.0, min(1.0, value * 10.0))
            elif "volatility" in name:
                # Volatility typically small, scale up
                normalized[name] = min(1.0, value * 100.0)
            else:
                # Default: no normalization
                normalized[name] = value
        
        return normalized

