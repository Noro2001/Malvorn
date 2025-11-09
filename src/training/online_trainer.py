"""
Online learning trainer.

Adjusts indicator weights and thresholds based on realized P&L.
"""

from typing import Any, Optional

from src.io.storage import StateStorage
from src.strategy.weights import WeightManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OnlineTrainer:
    """Online learning system for adaptive weight and threshold adjustment."""
    
    def __init__(
        self,
        config: dict[str, Any],
        weight_manager: WeightManager,
        storage: StateStorage,
    ):
        """
        Initialize online trainer.
        
        Args:
            config: Learning configuration
            weight_manager: Weight manager instance
            storage: State storage
        """
        self.config = config
        self.weight_manager = weight_manager
        self.storage = storage
        
        self.enabled = config.get("enabled", True)
        self.learning_rate = config.get("learning_rate", 0.02)
        self.threshold_lr = config.get("threshold_learning_rate", 0.01)
        self.threshold_bounds = config.get("threshold_bounds", {})
        
        # Load or initialize thresholds
        try:
            self.thresholds = storage.load_thresholds()
        except FileNotFoundError:
            # Use initial from config
            self.thresholds = {
                "buy": config.get("initial_buy_threshold", 0.62),
                "sell": config.get("initial_sell_threshold", -0.62),
            }
        
        # Training stats
        self.updates_count = 0
        
        logger.info(f"Online trainer initialized (enabled={self.enabled})")
    
    def update_from_trade(
        self,
        pnl: float,
        direction: int,
        indicator_signals: dict[str, int],
    ) -> dict[str, Any]:
        """
        Update weights and thresholds based on trade outcome.
        
        Args:
            pnl: Trade P&L
            direction: Trade direction (1=long, -1=short)
            indicator_signals: Individual indicator signals at entry
            
        Returns:
            Dictionary with updated weights and thresholds
        """
        if not self.enabled:
            return {
                "weights": self.weight_manager.get_weights(),
                "thresholds": self.thresholds,
            }
        
        # Determine if trade was profitable
        is_profit = pnl > 0
        
        # Identify supporting indicators (those that signaled in trade direction)
        supporting = []
        for indicator, signal in indicator_signals.items():
            if direction == 1 and signal > 0:
                supporting.append(indicator)
            elif direction == -1 and signal < 0:
                supporting.append(indicator)
        
        # Update weights for supporting indicators
        weight_adjustments = {}
        for indicator in indicator_signals.keys():
            if indicator in supporting:
                # Increase weight if profitable, decrease if loss
                adjustment = self.learning_rate if is_profit else -self.learning_rate
                weight_adjustments[indicator] = adjustment
        
        if weight_adjustments:
            new_weights = self.weight_manager.update_weights(weight_adjustments)
        else:
            new_weights = self.weight_manager.get_weights()
        
        # Update thresholds (conservative nudging)
        self._update_thresholds(is_profit, direction)
        
        self.updates_count += 1
        
        logger.info(
            f"Online learning update #{self.updates_count}: "
            f"P&L={'PROFIT' if is_profit else 'LOSS'}, "
            f"Supporting={supporting}"
        )
        
        return {
            "weights": new_weights,
            "thresholds": self.thresholds,
        }
    
    def _update_thresholds(self, is_profit: bool, direction: int) -> None:
        """
        Update entry thresholds based on trade outcome.
        
        Args:
            is_profit: Whether trade was profitable
            direction: Trade direction
        """
        bounds = self.threshold_bounds
        
        if direction == 1:  # Long trade
            if is_profit:
                # Slightly lower buy threshold (allow more entries)
                self.thresholds["buy"] -= self.threshold_lr
            else:
                # Raise buy threshold (be more selective)
                self.thresholds["buy"] += self.threshold_lr
            
            # Apply bounds
            self.thresholds["buy"] = max(
                bounds.get("buy_min", 0.55),
                min(self.thresholds["buy"], bounds.get("buy_max", 0.75))
            )
        
        else:  # Short trade
            if is_profit:
                # Slightly raise sell threshold (more negative, allow more entries)
                self.thresholds["sell"] += self.threshold_lr
            else:
                # Lower sell threshold (more selective)
                self.thresholds["sell"] -= self.threshold_lr
            
            # Apply bounds
            self.thresholds["sell"] = max(
                bounds.get("sell_min", -0.75),
                min(self.thresholds["sell"], bounds.get("sell_max", -0.55))
            )
        
        # Save to storage
        self.storage.save_thresholds(self.thresholds)
    
    def get_thresholds(self) -> dict[str, float]:
        """Get current entry thresholds."""
        return self.thresholds.copy()
    
    def reset(self) -> None:
        """Reset weights and thresholds to initial values."""
        self.weight_manager.reset()
        
        self.thresholds = {
            "buy": self.config.get("initial_buy_threshold", 0.62),
            "sell": self.config.get("initial_sell_threshold", -0.62),
        }
        self.storage.save_thresholds(self.thresholds)
        
        self.updates_count = 0
        logger.info("Online trainer state reset")
    
    def get_stats(self) -> dict[str, Any]:
        """Get training statistics."""
        return {
            "updates_count": self.updates_count,
            "current_weights": self.weight_manager.get_weights(),
            "current_thresholds": self.thresholds,
            "weight_stats": self.weight_manager.get_weight_stats(),
        }

