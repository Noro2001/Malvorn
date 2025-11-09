"""
Main application logic for Malvorn.

Implements paper, live, and backtest trading modes.
"""

import os
import time
from datetime import datetime
from typing import Any

from src.backtest.backtester import Backtester
from src.backtest.reports import BacktestReporter
from src.broker.mt5_client import MT5Client
from src.datafeed.candles import CandleManager
from src.datafeed.news_rss import NewsRSSFeed
from src.io.notifier import Notifier
from src.io.storage import StateStorage, TradeLogger
from src.ml.pipeline import MLPipeline
from src.ml.regime import RegimeDetector
from src.ml.vol_forecast import VolatilityForecaster
from src.strategy.position import Position, PositionTracker
from src.strategy.risk import RiskManager
from src.strategy.signal_rules import SignalGenerator
from src.strategy.weights import WeightManager
from src.training.online_trainer import OnlineTrainer
from src.utils.env import get_mt5_credentials, load_env
from src.utils.logger import setup_logger

logger = setup_logger()


def assert_live_safety(cfg: dict[str, Any], mt5_client: Any, symbol: str) -> None:
    """
    Enforce explicit safety conditions before starting LIVE mode.
    Fails fast with clear messages if something is not confirmed.
    
    Args:
        cfg: Configuration dictionary
        mt5_client: MT5 client instance (real or mock)
        symbol: Trading symbol
        
    Raises:
        ValueError: If any safety check fails
    """
    app_cfg = cfg.get("app", {})
    live_cfg = cfg.get("live", {})
    
    # Check mode is live
    if app_cfg.get("mode") != "live":
        raise ValueError(
            f"assert_live_safety called but app.mode is '{app_cfg.get('mode')}', not 'live'"
        )
    
    # Check dangerous mode is enabled
    if not live_cfg.get("enable_dangerous_mode", False):
        raise ValueError(
            "LIVE mode requires live.enable_dangerous_mode: true. "
            "This is a safety gate - only enable if you understand the risks."
        )
    
    # Check mock broker is disabled (optional but recommended)
    if app_cfg.get("use_mock_broker", False):
        raise ValueError(
            "LIVE mode cannot use mock broker. Set app.use_mock_broker: false"
        )
    
    # Check environment variable
    confirm_env = live_cfg.get("confirm_env", "PROD")
    actual_env = os.getenv("CONFIRM_ENV", "")
    if actual_env != confirm_env:
        raise ValueError(
            f"LIVE mode requires CONFIRM_ENV environment variable to be '{confirm_env}'. "
            f"Current value: '{actual_env}'. Set it explicitly before running live mode."
        )
    
    # Check equity
    account_info = mt5_client.get_account_info()
    if not account_info:
        raise ValueError("Failed to get account info from broker")
    
    equity = account_info.get("equity", 0.0)
    min_equity = live_cfg.get("min_equity_usd", 1000.0)
    
    if equity < min_equity:
        raise ValueError(
            f"Account equity ({equity:.2f} USD) is below minimum required "
            f"({min_equity:.2f} USD) for LIVE mode"
        )
    
    # Check minimum lot size
    symbol_info = mt5_client.get_symbol_info(symbol)
    if not symbol_info:
        raise ValueError(f"Failed to get symbol info for {symbol}")
    
    broker_min_lot = symbol_info.get("volume_min", 0.01)
    config_min_lot = live_cfg.get("min_lot", 0.01)
    
    if broker_min_lot > config_min_lot:
        raise ValueError(
            f"Broker minimum lot ({broker_min_lot}) is greater than configured "
            f"minimum ({config_min_lot}) for symbol {symbol}"
        )
    
    logger.info(
        f"LIVE safety checks passed: equity={equity:.2f} USD, "
        f"min_lot={broker_min_lot}, env={actual_env}"
    )


def run_paper_mode(
    config: dict[str, Any],
    symbol: str,
    timeframes: list[str],
) -> None:
    """
    Run paper trading mode (simulated).
    
    Args:
        config: Configuration dictionary
        symbol: Trading symbol
        timeframes: List of timeframes
    """
    logger.info("Starting paper trading mode")
    
    # Load environment
    load_env()
    
    # Initialize broker (real or mock based on config)
    use_mock = config.get("app", {}).get("use_mock_broker", False)
    if use_mock:
        from src.broker.mt5_client_mock import MT5ClientMock
        mt5_client = MT5ClientMock(
            login="mock",
            password="mock",
            server="mock",
            timezone=config.get("app", {}).get("timezone", "Asia/Yerevan"),
        )
    else:
        mt5_creds = get_mt5_credentials()
        mt5_client = MT5Client(**mt5_creds)
    mt5_client.connect()
    
    # Initialize managers
    candle_manager = CandleManager(mt5_client, symbol, timeframes)
    risk_manager = RiskManager(config.get("risk", {}))
    signal_generator = SignalGenerator(
        weights=config.get("weights", {}),
        thresholds=config.get("thresholds", {}),
    )
    
    # Storage and logging
    storage = StateStorage(config.get("data", {}).get("state_files", {}).get("weights", "data/state/weights.json").rsplit("/", 1)[0] or "data/state")
    trade_logger = TradeLogger(config.get("data", {}).get("trade_log_csv", "data/trades.csv"))
    notifier = Notifier(config.get("alerts", {}))
    
    # Weight management and learning
    weight_manager = WeightManager(
        storage=storage,
        initial_weights=config.get("weights", {}),
        bounds=config.get("learning", {}).get("weight_bounds", {}),
    )
    online_trainer = OnlineTrainer(
        config=config.get("learning", {}),
        weight_manager=weight_manager,
        storage=storage,
    )
    
    # ML components (if enabled)
    ml_pipeline: MLPipeline | None = None
    if config.get("ml", {}).get("enabled", False):
        ml_pipeline = MLPipeline(config)
        # Try to load existing model
        model_path = config.get("ml", {}).get("model_path", "").format(symbol=symbol)
        try:
            ml_pipeline.load_model(model_path)
        except Exception:
            logger.warning(f"Could not load ML model from {model_path}, trading without ML gate")
    
    # Regime detection (if enabled)
    regime_detector: RegimeDetector | None = None
    if config.get("regimes", {}).get("enabled", False):
        regime_detector = RegimeDetector(config)
    
    # Volatility forecasting (if enabled)
    vol_forecaster: VolatilityForecaster | None = None
    if config.get("vol", {}).get("enabled", False):
        vol_forecaster = VolatilityForecaster(config)
    
    # News filter
    news_filter: NewsRSSFeed | None = None
    if config.get("news", {}).get("enabled", False):
        news_filter = NewsRSSFeed(
            rss_urls=config.get("news", {}).get("rss_urls", []),
            high_impact_keywords=config.get("news", {}).get("high_impact_keywords", []),
            currency_map=config.get("news", {}).get("currency_map", {}),
            pause_minutes_before=config.get("news", {}).get("pause_minutes_before", 10),
            pause_minutes_after=config.get("news", {}).get("pause_minutes_after", 10),
        )
        news_filter.update()
    
    # Position tracker
    tracker = PositionTracker()
    
    # Main loop
    logger.info("Paper trading loop started - Press Ctrl+C to stop")
    
    try:
        while True:
            # Update candles
            candle_manager.update()
            
            # Update news
            if news_filter:
                news_filter.update()
            
            # Check if trading is blocked
            if news_filter:
                is_blocked, reason = news_filter.is_trading_blocked(symbol)
                if is_blocked:
                    logger.debug(f"Trading blocked: {reason}")
                    time.sleep(60)  # Wait 1 minute
                    continue
            
            # Get account info
            account_info = mt5_client.get_account_info()
            if not account_info:
                logger.error("Failed to get account info")
                time.sleep(60)
                continue
            
            equity = account_info["equity"]
            
            # Check if we can open new position
            can_trade, reason = risk_manager.can_open_trade(
                equity=equity,
                current_positions=tracker.get_open_count(),
            )
            
            if not can_trade:
                logger.debug(f"Cannot trade: {reason}")
                time.sleep(60)
                continue
            
            # Compute indicators
            from src.indicators.engine import IndicatorEngine
            
            indicator_engine = IndicatorEngine(config.get("indicators", {}))
            indicators = {}
            for tf in timeframes:
                df = candle_manager.get_data(tf)
                if df is not None and len(df) >= 50:
                    indicators[tf] = indicator_engine.compute_all(df, tf)
            
            if not indicators:
                time.sleep(60)
                continue
            
            # Detect regime (if enabled)
            current_regime = None
            if regime_detector:
                base_df = candle_manager.get_data(timeframes[0])
                if base_df is not None and len(base_df) >= 100:
                    current_regime = regime_detector.detect_regime(base_df)
                    # Apply regime overrides
                    config = regime_detector.apply_overrides(config, current_regime)
                    signal_generator.update_thresholds(config.get("thresholds", {}))
            
            # Generate signal
            signal, score, indicator_signals = signal_generator.generate_signal(indicators)
            
            # ML gate (if enabled)
            if ml_pipeline and signal != 0:
                from src.ml.features import MLFeatureEngineer
                
                feature_engineer = MLFeatureEngineer(config)
                features = feature_engineer.create_features(
                    {tf: candle_manager.get_data(tf) for tf in timeframes},
                    indicators,
                )
                
                if len(features) > 0:
                    try:
                        recent_features = features.iloc[-1:].values
                        ml_prob = ml_pipeline.predict_proba(recent_features)
                        if ml_prob.ndim > 1:
                            ml_prob = ml_prob[0, 1]
                        else:
                            ml_prob = ml_prob[0]
                        
                        ml_threshold = config.get("ml", {}).get("threshold", 0.55)
                        if ml_prob < ml_threshold:
                            logger.debug(f"ML gate rejected: prob={ml_prob:.3f} < {ml_threshold}")
                            signal = 0
                    except Exception as e:
                        logger.warning(f"ML prediction failed: {e}")
            
            if signal == 0:
                time.sleep(60)
                continue
            
            # Get symbol info
            symbol_info = mt5_client.get_symbol_info(symbol)
            if not symbol_info:
                logger.error(f"Failed to get symbol info for {symbol}")
                time.sleep(60)
                continue
            
            # Get ATR for position sizing
            atr = indicators.get(timeframes[0], {}).get("atr", 0) or 0.001
            
            # Volatility scaling
            vol_scale = 1.0
            if vol_forecaster:
                base_df = candle_manager.get_data(timeframes[0])
                if base_df is not None:
                    forecast_sigma = vol_forecaster.forecast(base_df)
                    vol_scale = vol_forecaster.risk_scale(forecast_sigma)
            
            # Calculate position size
            volume = risk_manager.calculate_position_size(
                equity=equity,
                atr=atr,
                symbol_info=symbol_info,
                vol_scale=vol_scale,
            )
            
            # Calculate SL/TP
            sl, tp = risk_manager.calculate_sl_tp(
                entry_price=symbol_info["bid"] if signal == 1 else symbol_info["ask"],
                direction=signal,
                atr=atr,
            )
            
            # Simulate order (paper mode)
            entry_price = symbol_info["bid"] if signal == 1 else symbol_info["ask"]
            
            position = Position(
                symbol=symbol,
                direction=signal,
                entry_price=entry_price,
                volume=volume,
                sl=sl,
                tp=tp,
                indicator_values=indicators.get(timeframes[0], {}),
                indicator_signals=indicator_signals,
                entry_score=score,
                regime=current_regime or "",
            )
            
            # In paper mode, we simulate the position
            # In real implementation, you'd place actual order via mt5_client
            logger.info(
                f"[PAPER] Would open {position.direction_name()} @ {entry_price:.5f}, "
                f"Volume={volume:.2f}, SL={sl:.5f}, TP={tp:.5f}"
            )
            
            tracker.open_position(position)
            
            # Send alert
            notifier.send_trade_opened(position.to_dict())
            
            # Wait before next iteration
            time.sleep(300)  # 5 minutes
            
    except KeyboardInterrupt:
        logger.info("Paper trading stopped by user")
    except Exception as e:
        logger.error(f"Paper trading error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mt5_client.disconnect()


def run_live_mode(
    config: dict[str, Any],
    symbol: str,
    timeframes: list[str],
) -> None:
    """
    Run live trading mode (real money).
    
    ⚠️ WARNING: This places real orders!
    
    Args:
        config: Configuration dictionary
        symbol: Trading symbol
        timeframes: List of timeframes
    """
    logger.warning("=" * 60)
    logger.warning("LIVE TRADING MODE - REAL MONEY AT RISK")
    logger.warning("=" * 60)
    
    # Load environment
    load_env()
    
    # Initialize broker (must be real, not mock)
    use_mock = config.get("app", {}).get("use_mock_broker", False)
    if use_mock:
        from src.broker.mt5_client_mock import MT5ClientMock
        mt5_client = MT5ClientMock(
            login="mock",
            password="mock",
            server="mock",
            timezone=config.get("app", {}).get("timezone", "Asia/Yerevan"),
        )
    else:
        mt5_creds = get_mt5_credentials()
        mt5_client = MT5Client(**mt5_creds)
    
    mt5_client.connect()
    
    # Enforce safety checks before starting live loop
    assert_live_safety(cfg=config, mt5_client=mt5_client, symbol=symbol)
    
    # Same as paper mode but with real orders
    # Implementation continues similar to paper mode...
    logger.info("Live trading loop would start here (implementation similar to paper mode)")
    logger.error("Live trading mode implementation is incomplete - use paper mode for now")
    raise NotImplementedError("Live trading implementation incomplete - use paper mode")


def run_backtest_mode(
    config: dict[str, Any],
    symbol: str,
    timeframes: list[str],
    from_date: datetime,
    to_date: datetime,
) -> None:
    """
    Run backtest mode.
    
    Args:
        config: Configuration dictionary
        symbol: Trading symbol
        timeframes: List of timeframes
        from_date: Start date
        to_date: End date
    """
    logger.info(f"Starting backtest mode for {symbol}")
    logger.info(f"Period: {from_date.date()} to {to_date.date()}")
    
    # Load environment
    load_env()
    
    # Initialize broker (real or mock based on config)
    use_mock = config.get("app", {}).get("use_mock_broker", False)
    if use_mock:
        from src.broker.mt5_client_mock import MT5ClientMock
        mt5_client = MT5ClientMock(
            login="mock",
            password="mock",
            server="mock",
            timezone=config.get("app", {}).get("timezone", "Asia/Yerevan"),
        )
    else:
        mt5_creds = get_mt5_credentials()
        mt5_client = MT5Client(**mt5_creds)
    mt5_client.connect()
    
    # Load historical data
    data_dict = {}
    for tf in timeframes:
        df = mt5_client.get_bars(
            symbol=symbol,
            timeframe=tf,
            from_date=from_date,
            to_date=to_date,
        )
        if df is not None and len(df) > 0:
            data_dict[tf] = df
            logger.info(f"Loaded {len(df)} bars for {symbol} {tf}")
    
    if not data_dict:
        logger.error("No data loaded")
        mt5_client.disconnect()
        return
    
    # Run backtest
    backtester = Backtester(
        config=config,
        initial_balance=config.get("backtest", {}).get("initial_balance", 10000.0),
    )
    
    results = backtester.run(
        data=data_dict,
        symbol=symbol,
        from_date=from_date,
        to_date=to_date,
    )
    
    # Generate report
    reporter = BacktestReporter(config)
    report_file = reporter.generate_html_report(
        results=results,
        symbol=symbol,
        from_date=from_date,
        to_date=to_date,
    )
    
    logger.info(f"Backtest complete - Report: {report_file}")
    logger.info(f"  Trades: {results.get('total_trades', 0)}")
    logger.info(f"  Win Rate: {results.get('win_rate', 0)*100:.1f}%")
    logger.info(f"  Sharpe: {results.get('sharpe_ratio', 0):.2f}")
    logger.info(f"  Return: {results.get('return_pct', 0):.2f}%")
    
    mt5_client.disconnect()


def main():
    """Main entry point."""
    logger.info("Malvorn starting...")
    # Implementation in runner.py
