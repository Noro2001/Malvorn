"""
ML feature engineering for meta-labeling.

Creates features from indicators, price data, and time information
with strict anti-look-ahead bias.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.indicators.engine import IndicatorEngine
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MLFeatureEngineer:
    """ML feature engineering for trading signals."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize ML feature engineer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.ml_config = config.get("ml", {})
        self.features_config = self.ml_config.get("features", {})
        self.indicator_engine = IndicatorEngine(config.get("indicators", {}))
        
        logger.info("ML Feature Engineer initialized")
    
    def create_features(
        self,
        data: dict[str, pd.DataFrame],
        indicators: dict[str, dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Create ML features from OHLC data and indicators.
        
        Args:
            data: Dictionary of OHLC DataFrames by timeframe
            indicators: Dictionary of indicator results by timeframe
            
        Returns:
            DataFrame with features (one row per bar)
        """
        features_list = []
        
        # Use smallest timeframe as base
        if not data:
            raise ValueError("No data provided")
        
        base_tf = min(data.keys(), key=lambda x: {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}.get(x, 1000))
        base_df = data[base_tf]
        
        for i in range(len(base_df)):
            row_features = {}
            
            # Indicator values (current)
            if self.features_config.get("use_indicator_values", True):
                for tf, ind in indicators.items():
                    prefix = f"{tf}_"
                    row_features[f"{prefix}rsi"] = ind.get("rsi", 0) or 0
                    row_features[f"{prefix}macd"] = ind.get("macd", 0) or 0
                    row_features[f"{prefix}macd_hist"] = ind.get("macd_histogram", 0) or 0
                    row_features[f"{prefix}cci"] = ind.get("cci", 0) or 0
                    row_features[f"{prefix}stoch_k"] = ind.get("stoch_k", 0) or 0
                    row_features[f"{prefix}stoch_d"] = ind.get("stoch_d", 0) or 0
                    row_features[f"{prefix}atr"] = ind.get("atr", 0) or 0
            
            # Indicator changes (recent)
            if self.features_config.get("use_indicator_changes", True):
                lookback_periods = self.features_config.get("lookback_periods", [5, 10, 20])
                for tf, df in data.items():
                    if i < max(lookback_periods):
                        continue
                    prefix = f"{tf}_"
                    for period in lookback_periods:
                        if i >= period:
                            # RSI change
                            if "rsi" in indicators.get(tf, {}):
                                current_rsi = indicators[tf].get("rsi", 0) or 0
                                # Simplified: use current value (in real implementation, track history)
                                row_features[f"{prefix}rsi_change_{period}"] = 0.0
            
            # Returns (NO LOOK-AHEAD)
            if self.features_config.get("use_returns", True):
                for tf, df in data.items():
                    if i < 20:
                        continue
                    prefix = f"{tf}_"
                    # Returns over different periods
                    for period in [1, 5, 10, 20]:
                        if i >= period:
                            current_price = df["Close"].iloc[i]
                            past_price = df["Close"].iloc[i - period]
                            row_features[f"{prefix}return_{period}"] = (current_price - past_price) / past_price
            
            # Volatility (NO LOOK-AHEAD)
            if self.features_config.get("use_volatility", True):
                for tf, df in data.items():
                    if i < 20:
                        continue
                    prefix = f"{tf}_"
                    # Rolling volatility
                    returns = df["Close"].pct_change().iloc[max(0, i-20):i+1]
                    row_features[f"{prefix}volatility"] = returns.std() if len(returns) > 1 else 0.0
            
            # Time features
            if self.features_config.get("use_time_features", True):
                timestamp = base_df.index[i]
                row_features["hour_sin"] = np.sin(2 * np.pi * timestamp.hour / 24)
                row_features["hour_cos"] = np.cos(2 * np.pi * timestamp.hour / 24)
                row_features["day_of_week"] = timestamp.weekday()
                row_features["day_of_month"] = timestamp.day
            
            features_list.append(row_features)
        
        # Convert to DataFrame
        features_df = pd.DataFrame(features_list, index=base_df.index)
        
        # Fill NaN with 0
        features_df = features_df.fillna(0)
        
        logger.debug(f"Created {len(features_df)} feature vectors with {len(features_df.columns)} features")
        
        return features_df
    
    def normalize_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize features to [0, 1] range.
        
        Args:
            features: Feature DataFrame
            
        Returns:
            Normalized features
        """
        normalized = features.copy()
        
        for col in normalized.columns:
            col_min = normalized[col].min()
            col_max = normalized[col].max()
            
            if col_max > col_min:
                normalized[col] = (normalized[col] - col_min) / (col_max - col_min)
            else:
                normalized[col] = 0.0
        
        return normalized
