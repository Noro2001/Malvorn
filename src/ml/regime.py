"""
Market regime detection using clustering or HMM.

Detects market regimes (low_vol, high_vol, trending) and applies
regime-specific parameter overrides.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.utils.logger import get_logger

logger = get_logger(__name__)


class RegimeDetector:
    """Market regime detection system."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize regime detector.
        
        Args:
            config: Regimes configuration
        """
        self.config = config
        self.regimes_config = config.get("regimes", {})
        self.method = self.regimes_config.get("method", "kmeans")
        self.n_regimes = self.regimes_config.get("n_regimes", 3)
        self.names = self.regimes_config.get("names", ["low_vol", "high_vol", "trending"])
        self.smoothing_window = self.regimes_config.get("smoothing", {}).get("window", 5)
        self.smoothing_enabled = self.regimes_config.get("smoothing", {}).get("enabled", True)
        
        # Model
        self.model: Optional[Any] = None
        self.regime_history: list[int] = []
        
        logger.info(f"Regime detector initialized: method={self.method}, n_regimes={self.n_regimes}")
    
    def _compute_regime_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features for regime detection.
        
        Args:
            data: OHLC DataFrame
            
        Returns:
            DataFrame with regime features
        """
        features_config = self.regimes_config.get("features", {})
        atr_period = features_config.get("atr_period", 14)
        vol_window = features_config.get("vol_window", 20)
        autocorr_lags = features_config.get("autocorr_lags", 5)
        trend_period = features_config.get("trend_period", 20)
        
        features = pd.DataFrame(index=data.index)
        
        # ATR (volatility)
        high_low = data["High"] - data["Low"]
        high_close = abs(data["High"] - data["Close"].shift())
        low_close = abs(data["Low"] - data["Close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        features["atr"] = tr.ewm(alpha=1/atr_period, min_periods=atr_period, adjust=False).mean()
        
        # Realized volatility
        returns = data["Close"].pct_change()
        features["realized_vol"] = returns.rolling(window=vol_window).std()
        
        # Return autocorrelation
        features["autocorr"] = returns.rolling(window=autocorr_lags).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 1 else 0.0
        )
        
        # Trend strength (simplified ADX proxy)
        up_move = data["High"] - data["High"].shift()
        down_move = data["Low"].shift() - data["Low"]
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        features["trend_strength"] = pd.Series(plus_dm - minus_dm, index=data.index).rolling(window=trend_period).mean()
        
        # Normalize features
        for col in features.columns:
            col_std = features[col].std()
            if col_std > 0:
                features[col] = (features[col] - features[col].mean()) / col_std
        
        return features.fillna(0)
    
    def fit(self, data: pd.DataFrame) -> None:
        """
        Fit regime detection model on historical data.
        
        Args:
            data: Historical OHLC DataFrame
        """
        features = self._compute_regime_features(data)
        
        if self.method == "kmeans":
            self.model = KMeans(
                n_clusters=self.n_regimes,
                random_state=42,
                n_init=10,
            )
            self.model.fit(features.values)
            logger.info(f"K-means model fitted on {len(features)} samples")
        
        elif self.method == "hmm":
            try:
                from hmmlearn import hmm
                
                hmm_config = self.regimes_config.get("hmm", {})
                self.model = hmm.GaussianHMM(
                    n_components=self.n_regimes,
                    n_iter=hmm_config.get("n_iter", 100),
                    covariance_type=hmm_config.get("covariance_type", "full"),
                    random_state=42,
                )
                self.model.fit(features.values)
                logger.info(f"HMM model fitted on {len(features)} samples")
            except ImportError:
                logger.warning("hmmlearn not available, falling back to k-means")
                self.method = "kmeans"
                self.model = KMeans(n_clusters=self.n_regimes, random_state=42, n_init=10)
                self.model.fit(features.values)
        else:
            raise ValueError(f"Unknown regime detection method: {self.method}")
    
    def detect_regime(self, data: pd.DataFrame) -> str:
        """
        Detect current market regime.
        
        Args:
            data: Recent OHLC DataFrame (last N bars)
            
        Returns:
            Regime name (e.g., "low_vol", "high_vol", "trending")
        """
        if self.model is None:
            # Fit on available data if not already fitted
            self.fit(data)
        
        features = self._compute_regime_features(data)
        
        # Use most recent feature vector
        if len(features) == 0:
            return self.names[0]  # Default to first regime
        
        recent_features = features.iloc[-1:].values
        
        if self.method == "kmeans":
            regime_idx = self.model.predict(recent_features)[0]
        elif self.method == "hmm":
            regime_idx = self.model.predict(recent_features)[0]
        else:
            regime_idx = 0
        
        # Apply smoothing
        self.regime_history.append(regime_idx)
        if len(self.regime_history) > self.smoothing_window:
            self.regime_history.pop(0)
        
        if self.smoothing_enabled and len(self.regime_history) >= self.smoothing_window:
            # Majority vote
            regime_idx = max(set(self.regime_history), key=self.regime_history.count)
        
        # Map to name
        if regime_idx < len(self.names):
            return self.names[regime_idx]
        else:
            return self.names[0]
    
    def apply_overrides(
        self,
        config: dict[str, Any],
        regime: str,
    ) -> dict[str, Any]:
        """
        Apply regime-specific overrides to configuration.
        
        Args:
            config: Base configuration
            regime: Current regime name
            
        Returns:
            Merged configuration with regime overrides
        """
        overrides = self.regimes_config.get("overrides", {}).get(regime, {})
        
        if not overrides:
            return config
        
        # Deep copy config
        merged = config.copy()
        
        # Apply threshold overrides
        if "thresholds" in overrides:
            if "thresholds" not in merged:
                merged["thresholds"] = {}
            merged["thresholds"].update(overrides["thresholds"])
        
        # Apply risk overrides
        if "risk" in overrides:
            if "risk" not in merged:
                merged["risk"] = {}
            merged["risk"].update(overrides["risk"])
        
        # Apply weight overrides
        if "weights" in overrides:
            if "weights" not in merged:
                merged["weights"] = {}
            merged["weights"].update(overrides["weights"])
        
        logger.debug(f"Applied {regime} regime overrides")
        
        return merged
