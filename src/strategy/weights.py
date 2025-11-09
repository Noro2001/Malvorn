"""
Weight management for indicator-based strategy.

Handles loading, saving, normalization, and safeguards for indicator weights.
"""

from typing import Optional

from src.io.storage import StateStorage
from src.utils.logger import get_logger

logger = get_logger(__name__)


class WeightManager:
    """Manages indicator weights with persistence."""
    
    def __init__(
        self,
        storage: StateStorage,
        initial_weights: dict[str, float],
        bounds: Optional[dict[str, float]] = None,
    ):
        """
        Initialize weight manager.
        
        Args:
            storage: State storage instance
            initial_weights: Initial indicator weights
            bounds: Weight bounds (min, max)
        """
        self.storage = storage
        self.initial_weights = initial_weights.copy()
        self.bounds = bounds or {"min": 0.05, "max": 0.50}
        
        # Try to load existing weights, otherwise use initial
        try:
            self.weights = self.storage.load_weights()
            logger.info(f"Loaded weights from storage: {self.weights}")
        except (FileNotFoundError, KeyError):
            self.weights = initial_weights.copy()
            logger.info(f"Using initial weights: {self.weights}")
    
    def get_weights(self) -> dict[str, float]:
        """Get current weights."""
        return self.weights.copy()
    
    def update_weights(self, adjustments: dict[str, float]) -> dict[str, float]:
        """
        Update weights with adjustments.
        
        Args:
            adjustments: Dictionary of weight adjustments
            
        Returns:
            Updated weights
        """
        # Apply adjustments
        for indicator, adjustment in adjustments.items():
            if indicator in self.weights:
                self.weights[indicator] += adjustment
        
        # Apply bounds and normalize
        self.weights = self._apply_bounds(self.weights)
        self.weights = self._normalize(self.weights)
        
        # Save to storage
        self.storage.save_weights(self.weights)
        
        logger.info(f"Weights updated: {self.weights}")
        return self.weights.copy()
    
    def _apply_bounds(self, weights: dict[str, float]) -> dict[str, float]:
        """Apply min/max bounds to weights."""
        bounded = {}
        
        for indicator, weight in weights.items():
            bounded[indicator] = max(
                self.bounds["min"],
                min(weight, self.bounds["max"])
            )
        
        return bounded
    
    def _normalize(self, weights: dict[str, float]) -> dict[str, float]:
        """Normalize weights to sum to 1.0."""
        total = sum(weights.values())
        
        if total == 0:
            logger.warning("Weights sum to zero, resetting to equal weights")
            n = len(weights)
            return {k: 1.0 / n for k in weights.keys()}
        
        return {k: v / total for k, v in weights.items()}
    
    def reset(self) -> dict[str, float]:
        """Reset weights to initial values."""
        self.weights = self.initial_weights.copy()
        self.storage.save_weights(self.weights)
        logger.info(f"Weights reset to initial: {self.weights}")
        return self.weights.copy()
    
    def get_weight_stats(self) -> dict[str, float]:
        """Get weight statistics."""
        return {
            "min": min(self.weights.values()),
            "max": max(self.weights.values()),
            "mean": sum(self.weights.values()) / len(self.weights),
            "total": sum(self.weights.values()),
        }

