# marketplace_wonder

An automated trading system for MetaTrader 5 that combines an ensemble of machine-learning models with rule-based algorithms. It scans 30 instruments (crypto, forex, commodities and indices) on several timeframes, merges every algorithm's output into a weighted "Master Score", and opens a trade only when confidence passes a per-instrument threshold and a set of safety filters. A small built-in web dashboard shows signals and rankings and lets you start and stop the bot and the trainer.

## Features

- **Persistent trading watchdog** (`ralph_wiggum.py`): scans all enabled instruments every 60 seconds, opens the highest-confidence signal, keeps scanning while positions are open, never opens two positions on the same instrument, and applies a correlation filter. It closes everything once the daily target (+1% of balance) is reached.
- **Scoring engine** (`master_trader_v5.py`): downloads fresh M1 to W1 history, computes 50+ features, trains six ML models (XGBoost, LightGBM, Random Forest, Extra Trees, AdaBoost, a second XGBoost) and runs rule-based algorithms (mean reversion, momentum, volume, trend, support/resistance, Ichimoku, divergence, session, VWAP, Hurst, order-flow imbalance, entropy, volatility regime).
- **Deep learning**: a self-learning Transformer (`neural_brain.py`) that fine-tunes on new data, and a Temporal Convolutional Network (`tcn_model.py`) built with PyTorch.
- **Extra signal sources**: Monte Carlo price simulation (`monte_carlo.py`), Smart Money Concepts with fair value gaps and order blocks (`smc_algo.py`), RSS news sentiment (`news_sentiment.py`), OpenCV chart-pattern detection (`visual_analyzer.py`) and Bitcoin-specific heuristics (`btc_algos.py`).
- **Strategy selection**: a gradient-boosting model that predicts which strategy is likely to work under current conditions (`strategy_selector.py`).
- **Risk controls**: a hard stop loss on every trade, per-instrument trailing stops, a spread-to-take-profit check, a multi-timeframe flow check and regime gating based on the Hurst exponent.
- **Backtesting and optimisation**: a pre-live backtest that blocks losing strategies (`backtester.py`), plus per-instrument TP/SL/confidence tuning (`instrument_optimizer.py`) and a full retraining script (`trainer.py`).
- **Knowledge base**: a SQLite database (`knowledge_db.py`, `scan_recorder.py`) that records every scan, trade and outcome and adjusts confidence based on past results.
- **Web dashboard** (`dashboard.py`): a standard-library HTTP server on port 8050 with Home, Signals, Rankings, Live Logs, Settings and Training pages, start/stop controls, autopilot and daily-target toggles, and manual trade approval.

## Tech stack

- Python 3.12
- MetaTrader 5 Python API (`MetaTrader5`, Windows only)
- pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, PyTorch
- OpenCV and Matplotlib for chart analysis
- SQLite for storage
- Docker for running the dashboard

## Getting started

### Live trading (Windows)

1. Install MetaTrader 5, log in to your broker account and enable AutoTrading.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   pip install MetaTrader5
   ```
3. Set your MT5 terminal path, login, password and server through the dashboard Settings page (stored by `mt5_config.py`).
4. Run the watchdog:
   ```bash
   python ralph_wiggum.py                    # scan all enabled instruments
   python ralph_wiggum.py BTCUSD,ETHUSD      # scan specific instruments
   python ralph_wiggum.py BTCUSD no_logging  # silent mode
   ```
5. Retrain the models from time to time (the project notes suggest every 15 days):
   ```bash
   python trainer.py                 # all instruments
   python trainer.py BTCUSD,EURUSD   # specific instruments
   ```

### Dashboard only (Docker)

```bash
docker compose up --build
```

Then open http://localhost:8050/. The container mounts `knowledge.db`, `models/`, `list.txt` and `ralph_log.txt` from the host.

Without Docker: `python entrypoint.py` (the `PORT` env var defaults to 8050).

## Project structure

```
ralph_wiggum.py        main trading loop
master_trader_v5.py    feature engineering, ML ensemble, Master Score
trainer.py             heavy retraining + per-instrument optimisation
dashboard.py           web UI (port 8050)
process_manager.py     starts/stops the bot and trainer from the UI
knowledge_db.py        SQLite knowledge base
*_algo.py, *_model.py  individual signal sources
context.md             full architecture reference (instruments, weights, filters)
history/  models/  model_cache/  charts/  logs/
```

## Disclaimer

This is experimental software. Automated trading carries real financial risk. Use a demo account first.

## License

PolyForm Noncommercial 1.0.0. See [LICENSE](LICENSE).
