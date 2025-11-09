"""
Signal generation rules.

Aggregates indicator signals with weighted scoring and adaptive thresholds.
"""

from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SignalGenerator:
    """Generates trading signals from indicators."""
    
    def __init__(
        self,
        weights: dict[str, float],
        thresholds: dict[str, float],
    ):
        """
        Initialize signal generator.
        
        Args:
            weights: Indicator weights
            thresholds: Entry thresholds (buy, sell)
        """
        self.weights = self._normalize_weights(weights)
        self.thresholds = thresholds
        
        logger.info(f"Signal generator initialized: weights={self.weights}, thresholds={self.thresholds}")
    
    def _normalize_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Normalize weights to sum to 1.0."""
        total = sum(weights.values())
        if total == 0:
            logger.warning("Weights sum to zero, using equal weights")
            n = len(weights)
            return {k: 1.0 / n for k in weights.keys()}
        
        return {k: v / total for k, v in weights.items()}
    
    def generate_signal(
        self,
        indicators: dict[str, dict[str, Any]],
    ) -> tuple[int, float, dict[str, int]]:
        """
        Generate trading signal from indicators.
        
        Args:
            indicators: Dictionary of indicators by timeframe
            
        Returns:
            Tuple of (signal, score, indicator_signals)
            - signal: 1 (long), -1 (short), 0 (neutral)
            - score: Aggregated score
            - indicator_signals: Individual signals by indicator
        """
        # Collect signals across timeframes
        all_signals: dict[str, list[int]] = {
            "rsi": [],
            "macd": [],
            "cci": [],
            "stochastic": [],
            "psar": [],
        }
        
        for tf_indicators in indicators.values():
            all_signals["rsi"].append(tf_indicators.get("rsi_signal", 0))
            all_signals["macd"].append(tf_indicators.get("macd_signal", 0))
            all_signals["cci"].append(tf_indicators.get("cci_signal", 0))
            all_signals["stochastic"].append(tf_indicators.get("stoch_signal", 0))
            all_signals["psar"].append(tf_indicators.get("psar_signal", 0))
        
        # Average signals across timeframes
        avg_signals = {}
        for indicator, signals in all_signals.items():
            if signals:
                avg_signals[indicator] = sum(signals) / len(signals)
            else:
                avg_signals[indicator] = 0
        
        # Calculate weighted score
        score = sum(
            self.weights.get(indicator, 0) * signal
            for indicator, signal in avg_signals.items()
        )
        
        # Determine action based on thresholds
        if score >= self.thresholds.get("buy", 0.6):
            signal = 1  # Long
        elif score <= self.thresholds.get("sell", -0.6):
            signal = -1  # Short
        else:
            signal = 0  # Neutral
        
        # Round signals for logging
        indicator_signals = {k: int(v) for k, v in avg_signals.items()}
        
        logger.debug(
            f"Signal: {signal}, Score: {score:.3f}, "
            f"Indicators: {indicator_signals}"
        )
        
        return signal, score, indicator_signals
    
    def update_weights(self, weights: dict[str, float]) -> None:
        """Update indicator weights."""
        self.weights = self._normalize_weights(weights)
        logger.info(f"Weights updated: {self.weights}")
    
    def update_thresholds(self, thresholds: dict[str, float]) -> None:
        """Update entry thresholds."""
        self.thresholds = thresholds
        logger.info(f"Thresholds updated: {self.thresholds}")
    
    def get_supporting_indicators(
        self,
        direction: int,
        indicator_signals: dict[str, int],
    ) -> list[str]:
        """
        Get list of indicators that supported the trade direction.
        
        Args:
            direction: Trade direction (1 or -1)
            indicator_signals: Individual indicator signals
            
        Returns:
            List of indicator names
        """
        supporting = []
        
        for indicator, signal in indicator_signals.items():
            if direction == 1 and signal > 0:
                supporting.append(indicator)
            elif direction == -1 and signal < 0:
                supporting.append(indicator)
        
        return supporting

