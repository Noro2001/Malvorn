"""
Volatility forecasting for dynamic position sizing.

Implements EWMA and optional GARCH(1,1) for volatility prediction.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class VolatilityForecaster:
    """Volatility forecasting system."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize volatility forecaster.
        
        Args:
            config: Volatility configuration
        """
        self.config = config
        self.vol_config = config.get("vol", {})
        self.method = self.vol_config.get("method", "ewma")
        self.ewma_lambda = self.vol_config.get("ewma_lambda", 0.94)
        self.max_risk_scale = self.vol_config.get("max_risk_scale", 1.0)
        self.min_risk_scale = self.vol_config.get("min_risk_scale", 0.4)
        self.lookback_bars = self.vol_config.get("lookback_bars", 500)
        
        # Model (for GARCH)
        self.garch_model: Optional[Any] = None
        
        logger.info(f"Volatility forecaster initialized: method={self.method}")
    
    def forecast_ewma(self, returns: pd.Series) -> float:
        """
        Forecast volatility using EWMA.
        
        Args:
            returns: Return series
            
        Returns:
            Forecasted volatility (sigma)
        """
        if len(returns) < 2:
            return 0.0
        
        # EWMA variance
        variance = returns.ewm(alpha=1 - self.ewma_lambda, adjust=False).var()
        
        # Forecast is last value
        forecast_var = variance.iloc[-1]
        
        # Convert to volatility (annualized if daily returns)
        forecast_sigma = np.sqrt(forecast_var)
        
        return float(forecast_sigma)
    
    def forecast_garch(self, returns: pd.Series) -> float:
        """
        Forecast volatility using GARCH(1,1).
        
        Args:
            returns: Return series
            
        Returns:
            Forecasted volatility (sigma)
        """
        try:
            from arch import arch_model
            
            garch_config = self.vol_config.get("garch", {})
            p = garch_config.get("p", 1)
            q = garch_config.get("q", 1)
            
            # Fit GARCH model
            model = arch_model(returns * 100, vol="Garch", p=p, q=q, dist="normal")
            fitted = model.fit(disp="off")
            
            # Forecast
            forecast = fitted.forecast(horizon=1)
            forecast_var = forecast.variance.iloc[-1, 0] / 10000  # Convert back from percentage
            
            forecast_sigma = np.sqrt(forecast_var)
            
            return float(forecast_sigma)
            
        except ImportError:
            logger.warning("arch library not available, falling back to EWMA")
            return self.forecast_ewma(returns)
        except Exception as e:
            logger.warning(f"GARCH forecast failed: {e}, falling back to EWMA")
            return self.forecast_ewma(returns)
    
    def forecast(self, data: pd.DataFrame) -> float:
        """
        Forecast volatility from OHLC data.
        
        Args:
            data: OHLC DataFrame
            
        Returns:
            Forecasted volatility (sigma)
        """
        if len(data) < 2:
            return 0.0
        
        # Compute returns
        returns = data["Close"].pct_change().dropna()
        
        if len(returns) < 10:
            return 0.0
        
        # Use recent data
        recent_returns = returns.iloc[-self.lookback_bars:] if len(returns) > self.lookback_bars else returns
        
        if self.method == "ewma":
            return self.forecast_ewma(recent_returns)
        elif self.method == "garch":
            return self.forecast_garch(recent_returns)
        else:
            raise ValueError(f"Unknown volatility method: {self.method}")
    
    def risk_scale(self, sigma: float, historical_sigmas: Optional[pd.Series] = None) -> float:
        """
        Map forecasted volatility to risk scaling factor.
        
        Args:
            sigma: Forecasted volatility
            historical_sigmas: Historical volatility values for normalization
            
        Returns:
            Risk scaling factor in [min_risk_scale, max_risk_scale]
        """
        if sigma <= 0:
            return self.max_risk_scale
        
        if historical_sigmas is None or len(historical_sigmas) == 0:
            # No historical data, use default
            return self.max_risk_scale
        
        # Normalize to percentile
        sigma_percentile = (historical_sigmas < sigma).sum() / len(historical_sigmas)
        
        # Map percentile to risk scale
        # High volatility (high percentile) -> lower risk scale
        # Low volatility (low percentile) -> higher risk scale
        risk_scale = self.max_risk_scale - (
            (self.max_risk_scale - self.min_risk_scale) * sigma_percentile
        )
        
        # Clamp
        risk_scale = max(self.min_risk_scale, min(self.max_risk_scale, risk_scale))
        
        return float(risk_scale)
