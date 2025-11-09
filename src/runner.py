"""
CLI runner for Malvorn.

Handles command-line arguments and mode routing.
"""

import argparse
import sys
from pathlib import Path

import yaml

from src.utils.env import load_env
from src.utils.logger import setup_logger
from src.utils.validators import ConfigValidator

logger = setup_logger()


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Malvorn")
    parser.add_argument("--mode", required=True, choices=["paper", "live", "backtest"])
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", default=["M5", "M15"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--from", dest="from_date")
    parser.add_argument("--to", dest="to_date")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Load environment
    load_env()
    
    # Load and validate config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    validator = ConfigValidator(config)
    validated_config = validator.get_config()
    logger.info(f"Configuration validated for mode: {args.mode}")
    
    logger.info(f"Malvorn - Mode: {args.mode}, Symbol: {args.symbol}")
    
    # Route to appropriate mode
    if args.mode == "paper":
        from src.main import run_paper_mode
        run_paper_mode(
            config=validated_config.model_dump(),
            symbol=args.symbol,
            timeframes=args.timeframes or validated_config.timeframes,
        )
    elif args.mode == "live":
        from src.main import run_live_mode
        run_live_mode(
            config=validated_config.model_dump(),
            symbol=args.symbol,
            timeframes=args.timeframes or validated_config.timeframes,
        )
    elif args.mode == "backtest":
        if not args.from_date or not args.to_date:
            logger.error("Backtest mode requires --from and --to dates")
            sys.exit(1)
        
        from datetime import datetime
        from src.main import run_backtest_mode
        
        from_date = datetime.strptime(args.from_date, "%Y-%m-%d")
        to_date = datetime.strptime(args.to_date, "%Y-%m-%d")
        
        run_backtest_mode(
            config=validated_config.model_dump(),
            symbol=args.symbol,
            timeframes=args.timeframes or validated_config.timeframes,
            from_date=from_date,
            to_date=to_date,
        )


if __name__ == "__main__":
    main()
