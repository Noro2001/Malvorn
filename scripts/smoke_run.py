#!/usr/bin/env python3
"""
Smoke test script for end-to-end validation.

Runs a short paper trading session and verifies all components work.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.broker.mt5_client import MT5Client
from src.broker.mt5_client_mock import MT5ClientMock
from src.datafeed.candles import CandleManager
from src.datafeed.news_rss import NewsRSSFeed
from src.io.notifier import Notifier
from src.io.storage import StateStorage, TradeLogger
from src.strategy.position import Position, PositionTracker
from src.strategy.risk import RiskManager
from src.strategy.signal_rules import SignalGenerator
from src.utils.env import get_mt5_credentials, load_env
from src.utils.logger import setup_logger

logger = setup_logger(name="smoke_test")


def run_smoke_test(
    config_path: str,
    symbol: str,
    from_date: datetime,
    to_date: datetime,
) -> dict:
    """
    Run smoke test.
    
    Args:
        config_path: Path to config YAML
        symbol: Trading symbol
        from_date: Start date
        to_date: End date
        
    Returns:
        Dictionary with test results
    """
    logger.info("=" * 60)
    logger.info("SMOKE TEST STARTED")
    logger.info("=" * 60)
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Check if mock broker should be used
    use_mock = config.get("app", {}).get("use_mock_broker", False)
    
    # Initialize broker
    if use_mock:
        logger.info("Using MOCK MT5 client")
        mt5_client = MT5ClientMock(
            login="mock",
            password="mock",
            server="mock",
            timezone=config.get("app", {}).get("timezone", "Asia/Yerevan"),
        )
    else:
        logger.info("Using REAL MT5 client")
        load_env()
        mt5_creds = get_mt5_credentials()
        mt5_client = MT5Client(**mt5_creds)
    
    mt5_client.connect()
    
    # Initialize components
    timeframes = config.get("timeframes", ["M5", "M15"])
    candle_manager = CandleManager(mt5_client, symbol, timeframes)
    risk_manager = RiskManager(config.get("risk", {}))
    signal_generator = SignalGenerator(
        weights=config.get("weights", {}),
        thresholds=config.get("thresholds", {}),
    )
    
    # Storage
    storage = StateStorage(config.get("data", {}).get("state_files", {}).get("weights", "data/state/weights.json").rsplit("/", 1)[0] or "data/state")
    trade_logger = TradeLogger(config.get("data", {}).get("trade_log_csv", "data/trades.csv"))
    notifier = Notifier(config.get("alerts", {}))
    
    # Position tracker
    tracker = PositionTracker()
    
    # News filter (mock if offline)
    news_filter = None
    if config.get("news", {}).get("enabled", False):
        try:
            news_filter = NewsRSSFeed(
                rss_urls=config.get("news", {}).get("rss_urls", []),
                high_impact_keywords=config.get("news", {}).get("high_impact_keywords", []),
                currency_map=config.get("news", {}).get("currency_map", {}),
                pause_minutes_before=config.get("news", {}).get("pause_minutes_before", 10),
                pause_minutes_after=config.get("news", {}).get("pause_minutes_after", 10),
            )
            news_filter.update()
        except Exception as e:
            logger.warning(f"News filter initialization failed: {e}, continuing without news filter")
    
    # Load historical data for the period
    logger.info(f"Loading data from {from_date.date()} to {to_date.date()}")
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
        raise ValueError("No data loaded")
    
    # Initialize indicators
    from src.indicators.engine import IndicatorEngine
    
    indicator_engine = IndicatorEngine(config.get("indicators", {}))
    
    # Simulate trading on historical data
    base_tf = min(data_dict.keys(), key=lambda x: {"M5": 5, "M15": 15, "M30": 30, "H1": 60}.get(x, 1000))
    base_df = data_dict[base_tf]
    
    # Process a subset of bars (every 10th bar to speed up)
    trades_opened = 0
    trades_closed = 0
    
    for i in range(0, len(base_df), 10):
        current_time = base_df.index[i]
        current_price = base_df["Close"].iloc[i]
        
        # Get data window
        window_data = {}
        for tf, df in data_dict.items():
            window_data[tf] = df[df.index <= current_time]
        
        # Compute indicators
        indicators = {}
        for tf, df in window_data.items():
            if len(df) >= 50:
                indicators[tf] = indicator_engine.compute_all(df, tf)
        
        if not indicators:
            continue
        
        # Check if we can open new position
        account_info = mt5_client.get_account_info()
        if not account_info:
            continue
        
        equity = account_info["equity"]
        
        can_trade, reason = risk_manager.can_open_trade(
            equity=equity,
            current_positions=tracker.get_open_count(),
        )
        
        if not can_trade:
            continue
        
        # Generate signal
        signal, score, indicator_signals = signal_generator.generate_signal(indicators)
        
        if signal == 0:
            continue
        
        # Get symbol info
        symbol_info = mt5_client.get_symbol_info(symbol)
        if not symbol_info:
            continue
        
        # Get ATR
        atr = indicators.get(base_tf, {}).get("atr", 0) or 0.001
        
        # Calculate position size
        volume = risk_manager.calculate_position_size(
            equity=equity,
            atr=atr,
            symbol_info=symbol_info,
        )
        
        # Calculate SL/TP
        sl, tp = risk_manager.calculate_sl_tp(
            entry_price=current_price,
            direction=signal,
            atr=atr,
        )
        
        # Open position (simulated)
        entry_price = symbol_info["bid"] if signal == 1 else symbol_info["ask"]
        
        position = Position(
            symbol=symbol,
            direction=signal,
            entry_price=entry_price,
            volume=volume,
            sl=sl,
            tp=tp,
            entry_time=current_time,
            indicator_values=indicators.get(base_tf, {}),
            indicator_signals=indicator_signals,
            entry_score=score,
        )
        
        tracker.open_position(position)
        trades_opened += 1
        
        logger.info(
            f"[SMOKE] Opened {position.direction_name()} @ {entry_price:.5f}, "
            f"Volume={volume:.2f}, SL={sl:.5f}, TP={tp:.5f}"
        )
        
        # Log trade
        trade_logger.log_trade({
            "timestamp": current_time.isoformat(),
            "symbol": symbol,
            "direction": position.direction_name(),
            "entry_price": entry_price,
            "exit_price": None,
            "sl": sl,
            "tp": tp,
            "volume": volume,
            "pnl": 0.0,
            "commission": 0.0,
            "indicators": indicator_signals,
            "regime": "",
            "ml_prob": None,
            "duration_minutes": 0,
        })
        
        # Close position after a few bars (simulate)
        if i + 5 < len(base_df):
            exit_time = base_df.index[i + 5]
            exit_price = base_df["Close"].iloc[i + 5]
            
            # Check if SL/TP hit
            if signal == 1:  # Long
                if exit_price <= sl:
                    exit_price = sl
                elif exit_price >= tp:
                    exit_price = tp
            else:  # Short
                if exit_price >= sl:
                    exit_price = sl
                elif exit_price <= tp:
                    exit_price = tp
            
            # Close position
            pnl = position.close(exit_price, 7.0, exit_time)  # 7.0 commission
            
            # Update account (mock)
            if use_mock:
                account_info["equity"] += pnl
                account_info["balance"] += pnl
            
            trades_closed += 1
            
            logger.info(
                f"[SMOKE] Closed {position.direction_name()} @ {exit_price:.5f}, "
                f"P&L={pnl:.2f}"
            )
            
            # Update trade log
            trade_logger.log_trade({
                "timestamp": exit_time.isoformat(),
                "symbol": symbol,
                "direction": position.direction_name(),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "sl": sl,
                "tp": tp,
                "volume": volume,
                "pnl": pnl,
                "commission": 7.0,
                "indicators": indicator_signals,
                "regime": "",
                "ml_prob": None,
                "duration_minutes": (exit_time - current_time).total_seconds() / 60,
            })
        
        # Limit number of trades for smoke test
        if trades_opened >= 3:
            break
    
    # Save state
    weights = signal_generator.weights
    thresholds = {
        "buy": signal_generator.buy_threshold,
        "sell": signal_generator.sell_threshold,
    }
    
    storage.save_weights(weights)
    storage.save_thresholds(thresholds)
    
    # Verify artifacts
    results = {
        "status": "PASSED",
        "timestamp": datetime.now().isoformat(),
        "config": config_path,
        "symbol": symbol,
        "period": {
            "from": from_date.isoformat(),
            "to": to_date.isoformat(),
        },
        "artifacts": {},
        "metrics": {
            "trades_opened": trades_opened,
            "trades_closed": trades_closed,
        },
    }
    
    # Check artifacts
    trades_csv = Path(config.get("data", {}).get("trade_log_csv", "data/trades.csv"))
    if trades_csv.exists():
        df = trade_logger.load_trades()
        results["artifacts"]["trades_csv"] = {
            "path": str(trades_csv),
            "rows": len(df),
            "exists": True,
        }
    else:
        results["artifacts"]["trades_csv"] = {"exists": False}
        results["status"] = "FAILED"
    
    weights_json = storage.state_dir / "weights.json"
    if weights_json.exists():
        results["artifacts"]["weights_json"] = {
            "path": str(weights_json),
            "exists": True,
        }
    else:
        results["artifacts"]["weights_json"] = {"exists": False}
        results["status"] = "FAILED"
    
    thresholds_json = storage.state_dir / "thresholds.json"
    if thresholds_json.exists():
        results["artifacts"]["thresholds_json"] = {
            "path": str(thresholds_json),
            "exists": True,
        }
    else:
        results["artifacts"]["thresholds_json"] = {"exists": False}
        results["status"] = "FAILED"
    
    log_file = Path("logs/app.log")
    if log_file.exists():
        log_size = log_file.stat().st_size
        results["artifacts"]["app_log"] = {
            "path": str(log_file),
            "size_bytes": log_size,
            "exists": True,
        }
    else:
        results["artifacts"]["app_log"] = {"exists": False}
        results["status"] = "FAILED"
    
    mt5_client.disconnect()
    
    logger.info("=" * 60)
    logger.info(f"SMOKE TEST {results['status']}")
    logger.info("=" * 60)
    
    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Smoke test for Malvorn")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--symbol", required=True, help="Trading symbol")
    parser.add_argument("--from", dest="from_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--to", dest="to_date", required=True, help="End date (YYYY-MM-DD)")
    
    args = parser.parse_args()
    
    from_date = datetime.strptime(args.from_date, "%Y-%m-%d")
    to_date = datetime.strptime(args.to_date, "%Y-%m-%d")
    
    try:
        results = run_smoke_test(
            config_path=args.config,
            symbol=args.symbol,
            from_date=from_date,
            to_date=to_date,
        )
        
        # Save report
        report_file = Path("smoke_report.json")
        with open(report_file, "w") as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "=" * 60)
        print("SMOKE TEST RESULTS")
        print("=" * 60)
        print(f"Status: {results['status']}")
        print(f"Trades Opened: {results['metrics']['trades_opened']}")
        print(f"Trades Closed: {results['metrics']['trades_closed']}")
        print("\nArtifacts:")
        for name, info in results["artifacts"].items():
            status = "✓" if info.get("exists") else "✗"
            print(f"  {status} {name}: {info.get('path', 'N/A')}")
        print(f"\nReport saved to: {report_file}")
        print("=" * 60)
        
        return 0 if results["status"] == "PASSED" else 1
        
    except Exception as e:
        logger.error(f"Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

