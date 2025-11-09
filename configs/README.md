# Config Presets

Two production-oriented presets optimized for different risk profiles.

## Presets

- **`config.conservative.yaml`** - Stricter filters, smaller position sizes, safer drawdown limits
- **`config.balanced.yaml`** - Moderate filters, balanced risk/reward

## Usage

### Paper Trading
```bash
make preset-conservative
make preset-balanced
```

### Backtesting
```bash
make backtest-conservative
make backtest-balanced
```

### ML Training
```bash
make train-ml-balanced
```

### Walk-Forward Validation
```bash
make walk-forward-balanced
```

## Key Differences

| Parameter | Conservative | Balanced |
|-----------|-------------|----------|
| Risk per trade | 0.25% | 0.35% |
| Max daily loss | 1.5% | 2.0% |
| Buy threshold | 0.68 | 0.62 |
| ML threshold | 0.65 | 0.62 |
| ATR SL | 2.6× | 2.4× |
| ATR TP | 3.4× | 3.3× |

**Conservative** = Fewer trades, stricter filters, lower risk  
**Balanced** = More trades, moderate filters, balanced risk/reward

## Recommendations

1. Start with conservative preset in paper mode (2-4 weeks)
2. Validate with walk-forward analysis
3. Backtest both on historical data
4. Compare metrics (Sharpe, max drawdown, win rate)
5. Choose based on risk tolerance
6. Only go live after thorough testing

⚠️ Past performance does not guarantee future results.
