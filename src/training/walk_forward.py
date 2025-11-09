"""
Walk-forward analysis utilities.

Implements rolling window train/test splits for time series.
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.logger import get_logger, setup_logger

logger = get_logger(__name__)


class WalkForwardAnalyzer:
    """Walk-forward analysis implementation."""
    
    def __init__(
        self,
        train_months: int = 6,
        test_months: int = 2,
        anchored: bool = False,
    ):
        """Initialize walk-forward analyzer."""
        self.train_months = train_months
        self.test_months = test_months
        self.anchored = anchored
        logger.info(f"Walk-forward analyzer initialized: train={train_months}m, test={test_months}m")
    
    def generate_windows(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> list[tuple[datetime, datetime, datetime, datetime]]:
        """Generate train/test windows."""
        windows = []
        current_date = start_date
        
        while current_date < end_date:
            train_start = start_date if self.anchored else current_date
            train_end = current_date + timedelta(days=30 * self.train_months)
            test_start = train_end
            test_end = test_start + timedelta(days=30 * self.test_months)
            
            if test_end > end_date:
                break
            
            windows.append((train_start, train_end, test_start, test_end))
            current_date = test_start
        
        return windows


def main():
    """CLI entry point for walk-forward analysis."""
    parser = argparse.ArgumentParser(description="Walk-Forward Analysis for Malvorn")
    parser.add_argument("--config", required=True, help="Path to config YAML file")
    parser.add_argument("--symbol", required=True, help="Trading symbol (e.g., XAUUSD)")
    parser.add_argument("--from", dest="from_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--to", dest="to_date", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--train-months", type=int, default=6, help="Training window in months")
    parser.add_argument("--test-months", type=int, default=2, help="Test window in months")
    parser.add_argument("--anchored", action="store_true", help="Use anchored walk-forward")
    
    args = parser.parse_args()
    
    # Setup logger
    setup_logger(name="walk_forward")
    
    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Parse dates
    try:
        start_date = datetime.strptime(args.from_date, "%Y-%m-%d")
        end_date = datetime.strptime(args.to_date, "%Y-%m-%d")
    except ValueError as e:
        logger.error(f"Invalid date format: {e}")
        sys.exit(1)
    
    # Initialize analyzer
    analyzer = WalkForwardAnalyzer(
        train_months=args.train_months,
        test_months=args.test_months,
        anchored=args.anchored,
    )
    
    # Generate windows
    windows = analyzer.generate_windows(start_date, end_date)
    
    logger.info(f"Walk-Forward Analysis for {args.symbol}")
    logger.info(f"Period: {args.from_date} to {args.to_date}")
    logger.info(f"Train/Test: {args.train_months}/{args.test_months} months")
    logger.info(f"Generated {len(windows)} windows")
    
    # Run walk-forward backtesting
    from src.broker.mt5_client import MT5Client
    from src.backtest.backtester import Backtester
    from src.backtest.reports import BacktestReporter
    from src.utils.env import get_mt5_credentials
    
    # Connect to MT5
    mt5_creds = get_mt5_credentials()
    mt5_client = MT5Client(**mt5_creds)
    mt5_client.connect()
    
    # Get timeframes
    timeframes = config.get("timeframes", ["M5", "M15"])
    
    # Load full data range
    logger.info(f"Loading data from {start_date.date()} to {end_date.date()}")
    data_dict = {}
    for tf in timeframes:
        df = mt5_client.get_bars(
            symbol=args.symbol,
            timeframe=tf,
            from_date=start_date,
            to_date=end_date,
        )
        if df is not None and len(df) > 0:
            data_dict[tf] = df
            logger.info(f"Loaded {len(df)} bars for {args.symbol} {tf}")
    
    if not data_dict:
        logger.error("No data loaded from MT5")
        return 1
    
    # Run backtest on each window
    window_results = []
    
    for i, (train_start, train_end, test_start, test_end) in enumerate(windows, 1):
        logger.info(
            f"\nWindow {i}/{len(windows)}: "
            f"Train [{train_start.date()} to {train_end.date()}] "
            f"→ Test [{test_start.date()} to {test_end.date()}]"
        )
        
        # Filter data for test window
        test_data = {}
        for tf, df in data_dict.items():
            test_df = df[(df.index >= test_start) & (df.index <= test_end)]
            if len(test_df) > 0:
                test_data[tf] = test_df
        
        if not test_data:
            logger.warning(f"Window {i}: No test data, skipping")
            continue
        
        # Run backtest on test window
        backtest_config = config.copy()
        backtest_config["app"]["mode"] = "backtest"  # Ensure backtest mode
        
        backtester = Backtester(
            config=backtest_config,
            initial_balance=config.get("backtest", {}).get("initial_balance", 10000.0),
        )
        
        try:
            results = backtester.run(
                data=test_data,
                symbol=args.symbol,
                from_date=test_start,
                to_date=test_end,
            )
            
            window_results.append({
                "window": i,
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "results": results,
            })
            
            logger.info(
                f"Window {i} Results: "
                f"Trades={results.get('total_trades', 0)}, "
                f"WinRate={results.get('win_rate', 0)*100:.1f}%, "
                f"Sharpe={results.get('sharpe_ratio', 0):.2f}, "
                f"Return={results.get('return_pct', 0):.2f}%"
            )
            
        except Exception as e:
            logger.error(f"Window {i} backtest failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Aggregate results
    if not window_results:
        logger.error("No windows completed successfully")
        return 1
    
    # Calculate aggregate metrics
    all_sharpes = [w["results"].get("sharpe_ratio", 0) for w in window_results]
    all_returns = [w["results"].get("return_pct", 0) for w in window_results]
    all_winrates = [w["results"].get("win_rate", 0) for w in window_results]
    all_maxdd = [w["results"].get("max_drawdown", 0) for w in window_results]
    
    aggregate = {
        "n_windows": len(window_results),
        "avg_sharpe": float(np.mean(all_sharpes)) if all_sharpes else 0.0,
        "std_sharpe": float(np.std(all_sharpes)) if all_sharpes else 0.0,
        "avg_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "avg_winrate": float(np.mean(all_winrates)) if all_winrates else 0.0,
        "avg_maxdd": float(np.mean(all_maxdd)) if all_maxdd else 0.0,
    }
    
    # Save report
    report_dir = Path("backtest_reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    
    report_file = report_dir / f"wf_{args.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    report = {
        "symbol": args.symbol,
        "period": {"from": args.from_date, "to": args.to_date},
        "train_months": args.train_months,
        "test_months": args.test_months,
        "anchored": args.anchored,
        "aggregate": aggregate,
        "windows": window_results,
        "timestamp": datetime.now().isoformat(),
    }
    
    import json
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"\nWalk-Forward Analysis Complete")
    logger.info(f"  Windows: {len(window_results)}")
    logger.info(f"  Avg Sharpe: {aggregate['avg_sharpe']:.2f} ± {aggregate['std_sharpe']:.2f}")
    logger.info(f"  Avg Return: {aggregate['avg_return']:.2f}%")
    logger.info(f"  Avg Win Rate: {aggregate['avg_winrate']*100:.1f}%")
    logger.info(f"  Avg Max DD: {aggregate['avg_maxdd']*100:.2f}%")
    logger.info(f"\nReport saved to: {report_file}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
