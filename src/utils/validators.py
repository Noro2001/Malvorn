"""
Configuration validation using Pydantic models.

Ensures config.yaml contains valid values and required fields.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class LiveConfig(BaseModel):
    """Live trading safety configuration."""
    
    enable_dangerous_mode: bool = False
    min_equity_usd: float = 1000.0
    min_lot: float = 0.01
    confirm_env: str = "PROD"


class AppConfig(BaseModel):
    """Application-level configuration."""
    
    timezone: str = "Asia/Yerevan"
    mode: str = Field(..., pattern="^(paper|live|backtest)$")
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    data_dir: str = "data"
    log_dir: str = "logs"
    model_dir: str = "models"
    use_mock_broker: bool = Field(default=False, description="Use mock MT5 client for testing")
    live: LiveConfig = LiveConfig()


class TradingHoursConfig(BaseModel):
    """Trading hours configuration."""
    
    enabled: bool = True
    start: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    timezone: str = "Asia/Yerevan"
    exclude_weekends: bool = True
    holidays: list[str] = Field(default_factory=list)


class RiskConfig(BaseModel):
    """Risk management configuration."""
    
    risk_per_trade_pct: float = Field(gt=0, le=10)
    max_positions: int = Field(ge=1, le=100)
    max_daily_loss_pct: float = Field(gt=0, le=100)
    max_daily_trades: int = Field(ge=1, le=1000)
    atr_period: int = Field(ge=5, le=100)
    atr_multiplier_sl: float = Field(gt=0, le=10)
    atr_multiplier_tp: float = Field(gt=0, le=20)
    trading_hours: TradingHoursConfig


class NewsClassifierConfig(BaseModel):
    """News classifier configuration."""
    
    enabled: bool = False
    model_path: str = "models/news_classifier.pkl"
    min_confidence: float = Field(ge=0, le=1)


class NewsConfig(BaseModel):
    """News risk filter configuration."""
    
    enabled: bool = True
    pause_minutes_before: int = Field(ge=0, le=120)
    pause_minutes_after: int = Field(ge=0, le=120)
    rss_urls: list[str] = Field(min_length=1)
    high_impact_keywords: list[str] = Field(min_length=1)
    currency_map: dict[str, list[str]]
    classifier: NewsClassifierConfig
    cache_hours: int = Field(default=24, ge=1, le=168)
    deduplicate: bool = True


class IndicatorConfig(BaseModel):
    """Technical indicator configuration."""
    
    rsi: dict[str, Any]
    macd: dict[str, Any]
    cci: dict[str, Any]
    stochastic: dict[str, Any]
    parabolic_sar: dict[str, Any]


class ThresholdsConfig(BaseModel):
    """Entry threshold configuration."""
    
    buy: float = Field(ge=-1, le=1)
    sell: float = Field(ge=-1, le=1)
    
    @model_validator(mode='after')
    def validate_thresholds(self) -> 'ThresholdsConfig':
        """Ensure sell threshold is negative and less than buy threshold."""
        if self.sell >= self.buy:
            raise ValueError("Sell threshold must be less than buy threshold")
        return self


class ThresholdBoundsConfig(BaseModel):
    """Threshold bounds for online learning."""
    
    buy_min: float = Field(ge=0, le=1)
    buy_max: float = Field(ge=0, le=1)
    sell_min: float = Field(ge=-1, le=0)
    sell_max: float = Field(ge=-1, le=0)
    
    @model_validator(mode='after')
    def validate_bounds(self) -> 'ThresholdBoundsConfig':
        """Ensure bounds are logical."""
        if self.buy_min >= self.buy_max:
            raise ValueError("buy_min must be less than buy_max")
        if self.sell_min >= self.sell_max:
            raise ValueError("sell_min must be less than sell_max")
        return self


class WeightBoundsConfig(BaseModel):
    """Weight bounds for online learning."""
    
    min: float = Field(ge=0, le=1)
    max: float = Field(ge=0, le=1)
    
    @model_validator(mode='after')
    def validate_bounds(self) -> 'WeightBoundsConfig':
        """Ensure min < max."""
        if self.min >= self.max:
            raise ValueError("min must be less than max")
        return self


class LearningConfig(BaseModel):
    """Online learning configuration."""
    
    enabled: bool = True
    learning_rate: float = Field(gt=0, le=1)
    threshold_learning_rate: float = Field(gt=0, le=1)
    threshold_bounds: ThresholdBoundsConfig
    weight_bounds: WeightBoundsConfig


class ExecutionConfig(BaseModel):
    """Execution and transaction cost configuration."""
    
    commission_per_lot: float = Field(ge=0)
    spread_pips: float = Field(ge=0)
    slippage_pips: float = Field(ge=0)
    lot_min: float = Field(gt=0)
    lot_max: float = Field(gt=0)
    lot_step: float = Field(gt=0)
    order_timeout_seconds: int = Field(ge=1)
    max_retries: int = Field(ge=1)
    retry_delay_seconds: int = Field(ge=1)


class MLRetrainConfig(BaseModel):
    """ML retraining configuration."""
    
    enabled: bool = True
    window_bars: int = Field(ge=100)
    frequency_trades: int = Field(ge=1)
    min_samples: int = Field(ge=50)


class MLLabelingConfig(BaseModel):
    """Triple-barrier labeling configuration."""
    
    horizon_bars: int = Field(ge=1)
    pt_atr_mult: float = Field(gt=0)
    sl_atr_mult: float = Field(gt=0)


class MLConfig(BaseModel):
    """Machine learning configuration."""
    
    enabled: bool = True
    model: str = Field(pattern="^(logreg|xgb)$")
    model_path: str
    threshold: float = Field(ge=0, le=1)
    retrain: MLRetrainConfig
    labeling: MLLabelingConfig
    logreg: dict[str, Any]
    xgb: dict[str, Any]
    calibration: dict[str, Any]
    features: dict[str, Any]


class RegimeOverrideConfig(BaseModel):
    """Per-regime override configuration."""
    
    thresholds: Optional[ThresholdsConfig] = None
    risk: Optional[dict[str, Any]] = None
    weights: Optional[dict[str, float]] = None


class RegimesConfig(BaseModel):
    """Market regime detection configuration."""
    
    enabled: bool = True
    method: str = Field(pattern="^(kmeans|hmm)$")
    n_regimes: int = Field(ge=2, le=10)
    names: list[str]
    features: dict[str, Any]
    smoothing: dict[str, Any]
    overrides: dict[str, RegimeOverrideConfig]
    hmm: Optional[dict[str, Any]] = None
    
    @model_validator(mode='after')
    def validate_regime_names(self) -> 'RegimesConfig':
        """Ensure number of names matches n_regimes."""
        if len(self.names) != self.n_regimes:
            raise ValueError(f"Expected {self.n_regimes} regime names, got {len(self.names)}")
        return self


class VolConfig(BaseModel):
    """Volatility forecasting configuration."""
    
    enabled: bool = True
    method: str = Field(pattern="^(ewma|garch)$")
    ewma_lambda: float = Field(ge=0, le=1)
    garch: Optional[dict[str, int]] = None
    max_risk_scale: float = Field(gt=0, le=2)
    min_risk_scale: float = Field(gt=0, le=2)
    adjust_thresholds: dict[str, Any]
    lookback_bars: int = Field(ge=50)
    
    @model_validator(mode='after')
    def validate_risk_scales(self) -> 'VolConfig':
        """Ensure min_risk_scale <= max_risk_scale."""
        if self.min_risk_scale > self.max_risk_scale:
            raise ValueError("min_risk_scale must be <= max_risk_scale")
        return self


class TelegramAlertsConfig(BaseModel):
    """Telegram alert configuration."""
    
    enabled: bool = False
    on_trade_open: bool = True
    on_trade_close: bool = True
    on_daily_loss_limit: bool = True
    on_news_block: bool = False
    on_ml_retrain: bool = False
    on_error: bool = True


class EmailAlertsConfig(BaseModel):
    """Email alert configuration."""
    
    enabled: bool = False
    on_trade_open: bool = True
    on_trade_close: bool = True
    on_daily_loss_limit: bool = True
    on_news_block: bool = False
    on_ml_retrain: bool = False
    on_error: bool = True


class AlertsConfig(BaseModel):
    """Alerts configuration."""
    
    enabled: bool = False
    telegram: TelegramAlertsConfig
    email: EmailAlertsConfig


class BacktestConfig(BaseModel):
    """Backtesting configuration."""
    
    use_mt5_history: bool = True
    csv_path: str = "data/historical/{symbol}_{timeframe}.csv"
    initial_balance: float = Field(gt=0)
    report_dir: str = "backtest_reports"
    generate_html: bool = True
    generate_plots: bool = True
    metrics: list[str]
    regime_breakdown: bool = True
    indicator_attribution: bool = True


class WalkForwardConfig(BaseModel):
    """Walk-forward analysis configuration."""
    
    train_months: int = Field(ge=1, le=60)
    test_months: int = Field(ge=1, le=24)
    anchored: bool = False


class TuningConfig(BaseModel):
    """Hyperparameter tuning configuration."""
    
    n_trials: int = Field(ge=1)
    optimization_metric: str = Field(pattern="^(sharpe|profit_factor|win_rate|expectancy)$")
    search_spaces: dict[str, list[float]]
    cv_method: str = Field(pattern="^(walk_forward|purged_kfold)$")
    cv_splits: int = Field(ge=2, le=20)


class DataConfig(BaseModel):
    """Data management configuration."""
    
    save_state_frequency: int = Field(ge=1)
    state_files: dict[str, str]
    trade_log_csv: str
    cache_dir: str
    cache_expiry_hours: int = Field(ge=1)
    model_checkpoint_frequency: int = Field(ge=1)


class AdvancedConfig(BaseModel):
    """Advanced settings."""
    
    parallel_indicator_computation: bool = False
    num_workers: int = Field(ge=1, le=32)
    save_debug_features: bool = False
    debug_output_dir: str = "data/debug"
    use_numba: bool = False
    memory_limit_mb: int = Field(ge=512)
    partial_close_enabled: bool = False
    trailing_stop_enabled: bool = False


class Config(BaseModel):
    """Main configuration model."""
    
    app: AppConfig
    symbols: list[str] = Field(min_length=1)
    timeframes: list[str] = Field(min_length=1)
    risk: RiskConfig
    news: NewsConfig
    indicators: IndicatorConfig
    weights: dict[str, float]
    thresholds: ThresholdsConfig
    learning: LearningConfig
    execution: ExecutionConfig
    ml: MLConfig
    regimes: RegimesConfig
    vol: VolConfig
    alerts: AlertsConfig
    backtest: BacktestConfig
    walk_forward: WalkForwardConfig
    tuning: TuningConfig
    data: DataConfig
    advanced: AdvancedConfig
    
    @field_validator("timeframes")
    @classmethod
    def validate_timeframes(cls, v: list[str]) -> list[str]:
        """Validate timeframe format."""
        valid_timeframes = {"M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"}
        for tf in v:
            if tf not in valid_timeframes:
                raise ValueError(f"Invalid timeframe: {tf}")
        return v
    
    @field_validator("weights")
    @classmethod
    def validate_weights(cls, v: dict[str, float]) -> dict[str, float]:
        """Ensure all weights are non-negative."""
        for indicator, weight in v.items():
            if weight < 0:
                raise ValueError(f"Weight for {indicator} must be non-negative")
        return v


class ConfigValidator:
    """Configuration validator."""
    
    def __init__(self, config_dict: dict[str, Any]):
        """
        Initialize validator with configuration dictionary.
        
        Args:
            config_dict: Raw configuration from YAML
            
        Raises:
            ValidationError: If configuration is invalid
        """
        self.config = Config(**config_dict)
    
    def get_config(self) -> Config:
        """Get validated configuration."""
        return self.config
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return self.config.model_dump()

