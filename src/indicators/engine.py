"""
Unified indicator engine.

Computes all technical indicators and provides caching and validation.
"""

from typing import Any, Optional

import pandas as pd

from src.indicators.cci import calculate_cci, get_cci_signal
from src.indicators.macd import calculate_macd, get_macd_signal
from src.indicators.parabolic_sar import calculate_parabolic_sar, get_psar_signal
from src.indicators.rsi import calculate_rsi, get_rsi_signal
from src.indicators.stochastic import calculate_stochastic, get_stochastic_signal
from src.utils.logger import get_logger

logger = get_logger(__name__)


class IndicatorEngine:
    """Unified engine for computing technical indicators."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize indicator engine.
        
        Args:
            config: Indicator configuration dictionary
        """
        self.config = config
        
        # Cache for computed indicators
        self.cache: dict[str, dict[str, pd.Series]] = {}
        
        logger.info("Indicator engine initialized")
    
    def compute_all(self, data: pd.DataFrame, timeframe: str) -> dict[str, Any]:
        """
        Compute all indicators for given data.
        
        Args:
            data: OHLC DataFrame
            timeframe: Timeframe identifier (for caching)
            
        Returns:
            Dictionary with all indicator values and signals
        """
        if len(data) < 2:
            logger.warning(f"Insufficient data for indicator computation: {len(data)}")
            return {}
        
        results: dict[str, Any] = {}
        
        # RSI
        rsi_config = self.config.get("rsi", {})
        rsi = calculate_rsi(data, period=rsi_config.get("period", 14))
        results["rsi"] = rsi.iloc[-1] if len(rsi) > 0 else None
        results["rsi_signal"] = get_rsi_signal(
            rsi.iloc[-1] if len(rsi) > 0 else None,
            overbought=rsi_config.get("overbought", 70),
            oversold=rsi_config.get("oversold", 30),
        )
        
        # MACD
        macd_config = self.config.get("macd", {})
        macd_line, signal_line, histogram = calculate_macd(
            data,
            fast=macd_config.get("fast", 12),
            slow=macd_config.get("slow", 26),
            signal=macd_config.get("signal", 9),
        )
        
        results["macd"] = macd_line.iloc[-1] if len(macd_line) > 0 else None
        results["macd_signal_line"] = signal_line.iloc[-1] if len(signal_line) > 0 else None
        results["macd_histogram"] = histogram.iloc[-1] if len(histogram) > 0 else None
        
        if len(macd_line) >= 2 and len(signal_line) >= 2:
            results["macd_signal"] = get_macd_signal(
                macd_line.iloc[-1],
                signal_line.iloc[-1],
                macd_line.iloc[-2],
                signal_line.iloc[-2],
            )
        else:
            results["macd_signal"] = 0
        
        # CCI
        cci_config = self.config.get("cci", {})
        cci = calculate_cci(data, period=cci_config.get("period", 20))
        results["cci"] = cci.iloc[-1] if len(cci) > 0 else None
        results["cci_signal"] = get_cci_signal(
            cci.iloc[-1] if len(cci) > 0 else None,
            overbought=cci_config.get("overbought", 100),
            oversold=cci_config.get("oversold", -100),
        )
        
        # Stochastic
        stoch_config = self.config.get("stochastic", {})
        k, d = calculate_stochastic(
            data,
            k_period=stoch_config.get("k_period", 14),
            d_period=stoch_config.get("d_period", 3),
        )
        
        results["stoch_k"] = k.iloc[-1] if len(k) > 0 else None
        results["stoch_d"] = d.iloc[-1] if len(d) > 0 else None
        
        if len(k) >= 2 and len(d) >= 2:
            results["stoch_signal"] = get_stochastic_signal(
                k.iloc[-1],
                d.iloc[-1],
                k.iloc[-2],
                d.iloc[-2],
                overbought=stoch_config.get("overbought", 80),
                oversold=stoch_config.get("oversold", 20),
            )
        else:
            results["stoch_signal"] = 0
        
        # Parabolic SAR
        psar_config = self.config.get("parabolic_sar", {})
        psar = calculate_parabolic_sar(
            data,
            acceleration=psar_config.get("acceleration", 0.02),
            maximum=psar_config.get("maximum", 0.2),
        )
        
        results["psar"] = psar.iloc[-1] if len(psar) > 0 else None
        results["psar_signal"] = get_psar_signal(
            psar.iloc[-1] if len(psar) > 0 else None,
            data["Close"].iloc[-1] if len(data) > 0 else None,
        )
        
        # ATR (for risk management)
        atr = self._calculate_atr(data, period=14)
        results["atr"] = atr.iloc[-1] if len(atr) > 0 else None
        
        return results
    
    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Calculate Average True Range.
        
        Args:
            data: OHLC DataFrame
            period: ATR period
            
        Returns:
            Series with ATR values
        """
        if len(data) < period + 1:
            return pd.Series(index=data.index, dtype=float)
        
        # True Range
        high_low = data["High"] - data["Low"]
        high_close = abs(data["High"] - data["Close"].shift())
        low_close = abs(data["Low"] - data["Close"].shift())
        
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        # ATR (Wilder's smoothing)
        atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        
        return atr
    
    def compute_for_timeframes(
        self,
        data_dict: dict[str, pd.DataFrame],
    ) -> dict[str, dict[str, Any]]:
        """
        Compute indicators for multiple timeframes.
        
        Args:
            data_dict: Dictionary mapping timeframe to OHLC DataFrame
            
        Returns:
            Dictionary mapping timeframe to indicator results
        """
        results = {}
        
        for timeframe, data in data_dict.items():
            results[timeframe] = self.compute_all(data, timeframe)
        
        return results
    
    def get_aggregated_signals(
        self,
        indicators: dict[str, dict[str, Any]],
    ) -> dict[str, int]:
        """
        Aggregate signals across timeframes.
        
        Args:
            indicators: Dictionary of indicator results by timeframe
            
        Returns:
            Dictionary of aggregated signals by indicator
        """
        # Collect all signals
        rsi_signals = []
        macd_signals = []
        cci_signals = []
        stoch_signals = []
        psar_signals = []
        
        for tf_indicators in indicators.values():
            rsi_signals.append(tf_indicators.get("rsi_signal", 0))
            macd_signals.append(tf_indicators.get("macd_signal", 0))
            cci_signals.append(tf_indicators.get("cci_signal", 0))
            stoch_signals.append(tf_indicators.get("stoch_signal", 0))
            psar_signals.append(tf_indicators.get("psar_signal", 0))
        
        # Average signals (could also use majority voting)
        return {
            "rsi": int(sum(rsi_signals) / len(rsi_signals)) if rsi_signals else 0,
            "macd": int(sum(macd_signals) / len(macd_signals)) if macd_signals else 0,
            "cci": int(sum(cci_signals) / len(cci_signals)) if cci_signals else 0,
            "stochastic": int(sum(stoch_signals) / len(stoch_signals)) if stoch_signals else 0,
            "psar": int(sum(psar_signals) / len(psar_signals)) if psar_signals else 0,
        }
    
    def validate_indicators(self, indicators: dict[str, Any]) -> bool:
        """
        Validate that indicator values are reasonable.
        
        Args:
            indicators: Dictionary of indicator values
            
        Returns:
            True if valid
        """
        # Check for None values in critical indicators
        if indicators.get("atr") is None or indicators.get("atr", 0) <= 0:
            logger.warning("Invalid ATR value")
            return False
        
        # RSI should be between 0 and 100
        rsi = indicators.get("rsi")
        if rsi is not None and (rsi < 0 or rsi > 100):
            logger.warning(f"RSI out of range: {rsi}")
            return False
        
        # Stochastic should be between 0 and 100
        stoch_k = indicators.get("stoch_k")
        if stoch_k is not None and (stoch_k < 0 or stoch_k > 100):
            logger.warning(f"Stochastic %K out of range: {stoch_k}")
            return False
        
        return True

