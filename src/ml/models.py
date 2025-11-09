"""
ML model definitions and utilities.

Provides model factories and helper functions for meta-labeling.
"""

from typing import Any, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_model(
    model_type: str = "logreg",
    config: Optional[dict[str, Any]] = None,
) -> Any:
    """
    Create ML model instance.
    
    Args:
        model_type: Model type ("logreg" or "xgb")
        config: Model-specific configuration
        
    Returns:
        Model instance
    """
    config = config or {}
    
    if model_type == "logreg":
        logreg_config = config.get("logreg", {})
        model = LogisticRegression(
            C=logreg_config.get("C", 1.0),
            penalty=logreg_config.get("penalty", "l2"),
            class_weight=logreg_config.get("class_weight", "balanced"),
            max_iter=logreg_config.get("max_iter", 1000),
            random_state=42,
            solver=logreg_config.get("solver", "lbfgs"),
        )
        logger.info("Created LogisticRegression model")
        return model
    
    elif model_type == "xgb":
        try:
            import xgboost as xgb
            
            xgb_config = config.get("xgb", {})
            model = xgb.XGBClassifier(
                n_estimators=xgb_config.get("n_estimators", 100),
                max_depth=xgb_config.get("max_depth", 5),
                learning_rate=xgb_config.get("learning_rate", 0.1),
                subsample=xgb_config.get("subsample", 0.8),
                colsample_bytree=xgb_config.get("colsample_bytree", 0.8),
                scale_pos_weight=xgb_config.get("scale_pos_weight", 1.0),
                random_state=42,
                eval_metric="logloss",
            )
            logger.info("Created XGBClassifier model")
            return model
        except ImportError:
            logger.warning("XGBoost not available, falling back to LogisticRegression")
            return create_model("logreg", config)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def calibrate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Calibrate model probabilities.
    
    Args:
        model: Trained base model
        X: Training features
        y: Training labels
        method: Calibration method ("isotonic" or "sigmoid")
        
    Returns:
        Calibrated model
    """
    calibrated = CalibratedClassifierCV(
        model,
        method=method,
        cv="prefit",
    )
    calibrated.fit(X, y)
    logger.info(f"Model calibrated with {method} method")
    return calibrated


def get_feature_importance(model: Any, feature_names: Optional[list[str]] = None) -> dict[str, float]:
    """
    Extract feature importance from model.
    
    Args:
        model: Trained model
        feature_names: Optional feature names
        
    Returns:
        Dictionary mapping feature names to importance scores
    """
    if feature_names is None:
        # Try to infer from model
        if hasattr(model, "n_features_in_"):
            feature_names = [f"feature_{i}" for i in range(model.n_features_in_)]
        else:
            return {}
    
    importances = {}
    
    # Try coefficient-based (linear models)
    if hasattr(model, "coef_"):
        if model.coef_.ndim > 1:
            coef = np.abs(model.coef_[0])
        else:
            coef = np.abs(model.coef_)
        
        for i, name in enumerate(feature_names[:len(coef)]):
            importances[name] = float(coef[i])
    
    # Try feature_importances_ (tree models)
    elif hasattr(model, "feature_importances_"):
        for i, name in enumerate(feature_names[:len(model.feature_importances_)]):
            importances[name] = float(model.feature_importances_[i])
    
    # Fallback: uniform importance
    else:
        logger.warning("Model does not support feature importance extraction")
        for name in feature_names:
            importances[name] = 1.0 / len(feature_names)
    
    return importances
