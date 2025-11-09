# Malvorn

Production-grade algorithmic trading system for MetaTrader 5 with adaptive learning and ML add-ons.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## ⚠️ DISCLAIMER

**Educational and research purposes only. NOT financial advice. Trading involves substantial risk. USE AT YOUR OWN RISK.**

---

## Quick Verify
```bash
make dev-check
make smoke symbol=XAUUSD from=2024-06-01 to=2024-06-07
make backtest-balanced
```

Artifacts should appear under:

`data/trades.csv`, `data/state/*.json`, `logs/app.log`, `smoke_report.json`

`backtest_reports/*.html|*.json`

For LIVE mode: edit `config.yaml` → `app.mode: "live"`, set `use_mock_broker: false`, and flip `live.enable_dangerous_mode: true` only if you understand the risks.

---

## Quick Start

### Install
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your MT5 credentials
```

### Configure
Edit `config.yaml` or use presets:
- `configs/config.conservative.yaml` - Lower risk, fewer trades
- `configs/config.balanced.yaml` - Moderate risk, more trades

### Run
```bash
# Paper trading (simulated)
python -m src.runner --mode paper --symbol XAUUSD --timeframes M5 M15

# Backtest
python -m src.runner --mode backtest --symbol XAUUSD --from 2024-01-01 --to 2024-12-31

# Smoke test (uses mock broker, no MT5 needed)
make smoke symbol=XAUUSD from=2024-06-01 to=2024-06-07
```

---

## Features

**Core**: Multi-timeframe indicators (RSI, MACD, CCI, Stochastic, Parabolic SAR), weighted signal aggregation, ATR-based stops, position sizing, daily loss limits.

**Learning**: Adaptive weight/threshold adjustment based on P&L, state persistence.

**ML Add-ons** (optional):
- **Meta-labeling**: Triple-barrier labels, LogisticRegression/XGBoost, probability calibration, entry gating
- **Regime Detection**: K-means/HMM, per-regime parameter overrides
- **Volatility Forecasting**: EWMA/GARCH, dynamic position sizing
- **News NLP**: TF-IDF classification with keyword fallback

**Modes**: Paper (simulated), Live (real money ⚠️), Backtest (historical)

---

## Configuration

### Main Config (`config.yaml`)
- `app.mode`: `paper` | `live` | `backtest`
- `app.use_mock_broker`: `true` for offline testing (no MT5 needed)
- `risk.*`: Risk management parameters
- `ml.enabled`: Enable/disable ML add-ons
- `news.enabled`: Enable/disable news filter

### Presets
See `configs/README.md` for preset details and usage.

### Environment (`.env`)
```env
MT5_LOGIN=your_account
MT5_PASSWORD=your_password
MT5_SERVER=your_server
TELEGRAM_BOT_TOKEN=optional
TELEGRAM_CHAT_ID=optional
```

---

## Commands

### Using Makefile
```bash
make dev-check          # Quality gates (ruff + mypy + pytest)
make smoke              # End-to-end smoke test
make backtest-balanced  # Backtest with balanced preset
make ml-eval            # ML evaluation
make wf                 # Walk-forward analysis
```

### Direct Python
```bash
# Paper trading
python -m src.runner --mode paper --symbol XAUUSD --timeframes M5 M15

# Backtest
python -m src.runner --mode backtest --symbol XAUUSD --from 2024-01-01 --to 2024-12-31

# ML pipeline
python -m src.ml.pipeline --config config.yaml --symbol XAUUSD --from 2024-01-01 --to 2024-12-31

# ML evaluation
python -m src.ml.evaluate --config config.yaml --symbol XAUUSD --from 2024-01-01 --to 2024-12-31 --method purged

# Walk-forward
python -m src.training.walk_forward --config config.yaml --symbol XAUUSD --from 2023-01-01 --to 2025-01-01
```

---

## ML Add-ons

### Enable ML
Set `ml.enabled: true` in config. ML gates entries by probability threshold.

### Train Model
```bash
python -m src.ml.pipeline --config config.yaml --symbol XAUUSD --from 2023-01-01 --to 2024-12-31
```
Model saved to `models/ml_model_*.pkl`. Update `ml.model_path` in config.

### Evaluate
```bash
python -m src.ml.evaluate --config config.yaml --symbol XAUUSD --from 2024-01-01 --to 2024-12-31 --method purged
```
Report saved to `backtest_reports/ml_eval_*.json`.

### Regime Detection
Set `regimes.enabled: true`. Detects market regimes (low_vol, high_vol, trending) and applies per-regime overrides.

### Volatility Forecasting
Set `vol.enabled: true`. Forecasts volatility and scales position size dynamically.

---

## Backtesting

### Run Backtest
```bash
python -m src.runner --mode backtest --symbol XAUUSD --from 2024-01-01 --to 2024-12-31
```

### HTML Report
Generated in `backtest_reports/backtest_*.html`:
- Equity curve and drawdown charts
- Metrics: Sharpe, Sortino, Max DD, Win Rate, Profit Factor
- Trade distributions (time of day, day of week)
- Per-regime performance (if enabled)

### Walk-Forward
```bash
python -m src.training.walk_forward --config config.yaml --symbol XAUUSD --from 2023-01-01 --to 2025-01-01
```
Report saved to `backtest_reports/wf_*.json`.

---

## Artifacts

- **Trade logs**: `data/trades.csv`
- **State files**: `data/state/weights.json`, `data/state/thresholds.json`
- **Logs**: `logs/app.log`
- **Backtest reports**: `backtest_reports/*.html`, `backtest_reports/*.json`
- **ML models**: `models/*.pkl`
- **Smoke test**: `smoke_report.json`

---

## Troubleshooting

**MT5 connection fails**: Check credentials in `.env`, ensure MT5 terminal is running.

**No trades generated**: Check thresholds in config, verify indicators compute correctly, check trading hours.

**ML model not loading**: Verify `ml.model_path` points to existing `.pkl` file, check model was trained successfully.

**Import errors**: Run `pip install -r requirements.txt`, verify Python 3.11+.

**Mock broker**: Set `app.use_mock_broker: true` in config for offline testing (no MT5 needed).

---

## Quality Gates

```bash
make dev-check  # Runs: ruff check . && mypy src && pytest -q
```

All must pass before deployment.

---

## Docker

```bash
docker-compose build
docker-compose up
```

---

## Project Structure

```
src/
├── broker/      # MT5 client (real + mock)
├── datafeed/    # OHLC + news RSS
├── indicators/  # RSI, MACD, CCI, Stochastic, SAR
├── strategy/    # Signals, risk, positions, weights
├── training/    # Online learning, metrics, walk-forward
├── ml/          # Meta-labeling, regimes, vol forecast, news NLP
├── backtest/    # Backtester + HTML reports
├── io/          # Storage + notifications
└── utils/       # Logger, validators, cache, retry, timebox
```

---

## License

See LICENSE file.

---

**⚠️ WARNING**: This software is for educational purposes. Trading involves risk. Test thoroughly in paper mode before live use.
