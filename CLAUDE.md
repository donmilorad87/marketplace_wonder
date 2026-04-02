# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Automated trading system for MetaTrader 5 using ML ensemble + rule-based algorithms. Scans 30 instruments (crypto, forex, commodities, indices) across 3 timeframes (M1, M5, M15), combines 17 algorithms into a Master Score, and only executes trades at 60%+ confidence with 7 safety filters.

## How to Run

```bash
# Start the persistent trading watchdog (the only command you need):
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\ralph_wiggum.py"
```

Ralph Wiggum v5 — 1% daily target system. Scans 30 instruments every 60s, opens the highest-confidence signal. While positions are open, keeps scanning and opens additional instruments if confidence is high enough. Never opens 2 positions on the same instrument. Volume calculated from predicted move. Daily target: +1% of balance → close all, sleep until midnight. Ctrl+C to stop.

## Architecture

- **`ralph_wiggum.py`** — Main entry point. Persistent loop: scans 30 instruments, opens best signal, monitors positions (non-blocking), keeps scanning for more. Never 2 positions on same instrument. Correlation filter blocks similar pairs. Daily 1% target with recovery on loss.
- **`master_trader_v5.py`** — Engine called by Ralph. Downloads fresh M1/M5/M15/M30/H1/H4/D1/W1 history (deletes old), computes 50+ features, trains 6 ML models (XGBoost, LightGBM, RF, ET, AdaBoost, XGB2), runs 11 rule-based algorithms (Mean Reversion, Momentum, Volume, Trend, S/R, Ichimoku, Divergence, Session, VWAP, Hurst, OFI, Entropy, VolRegime), combines into weighted Master Score, checks 7 safety filters.
- **`knowledge_db.py`** — SQLite knowledge database. Records every scan, trade, and outcome. Provides confidence boost/penalty based on historical performance. Vector similarity search for pattern matching.
- **`knowledge.db`** — SQLite database file (auto-created). Stores scans, trades, model performance, instrument stats.
- **`neural_brain.py`** — Self-learning Transformer neural network. Predicts price direction. Saves weights daily, loads and fine-tunes incrementally. Tracks own accuracy. Gets smarter over time.
- **`strategy_selector.py`** — ML predicts WHICH strategy works NOW. 6 strategies backtested independently, GradientBoosting learns when each wins.
- **`tcn_model.py`** — Temporal Convolutional Network (deep learning). 64-bar window, 12 features, causal convolutions. Runs on GPU.
- **`monte_carlo.py`** — Monte Carlo price simulation. 3000+ paths via Geometric Brownian Motion. Calculates TP/SL hit probability.
- **`smc_algo.py`** — Smart Money Concepts (AMD cycle). Detects Accumulation, Manipulation (liquidity sweeps), Distribution. Fair Value Gaps, Order Blocks.
- **`news_sentiment.py`** — Financial news NLP. RSS feeds, 130+ keywords, macro indicators (rates, inflation, VIX). Cross-instrument impact.
- **`visual_analyzer.py`** — Chart pattern detection via OpenCV. Flags, three soldiers/crows, triangles, channels, squeezes, swing breakouts.
- **`btc_algos.py`** — 8 Bitcoin-specific algorithms. Round numbers, weekend drift, large move reversion, liquidation cascade, volatility cluster, NY session, funding proxy, whale accumulation.
- **`backtester.py`** — Simulates 50 trades on history before going live. Blocks strategies that lose historically (WR < 35%).
- **`trainer.py`** — Heavy training script. Run every 15 days. Downloads 1 year of data, trains ALL ML models, then optimizes per-instrument parameters.
- **`instrument_optimizer.py`** — Per-instrument parameter optimizer. Analyzes spread, volatility, regime, simulates trades, sets optimal TP/SL/confidence per instrument.
- **`scan_recorder.py`** — Records every scan cycle to DB. Two tables: scan_rounds and scan_signals.
- **`dashboard.py`** — Web dashboard on port 8050. Pages: Home, Signals, Rankings, Live Logs, Settings, Training.
- **`process_manager.py`** — Manages Ralph and Trainer as subprocesses from the web dashboard.
- **`decision_table.py`** — Bridge between Python algos and Claude Code. Writes JSON decision table.
- **`session.md`** — Trade log with results, balance updates, lessons. Updated automatically on every trade open/close.
- **`context.md`** — Full system architecture reference: all 30 instruments, 17 algorithms with weights, features list, safety filters, risk rules. Read this first for complete understanding.
- **`history/`** — CSV files for each instrument/timeframe. Deleted and recreated on every scan cycle.
- **`ralph_log.txt`** — Runtime log of every scan, trade, and close.

## Key Rules

- **Per-instrument parameters** — each instrument gets its own confidence threshold, TP/SL, trailing stop, algo selection from optimizer
- **Fallback 20% confidence** if instrument not optimized
- **7 safety filters** logged as warnings when confidence meets threshold
- **Hard SL** on every trade (per-instrument multiplier), NEVER removed on retry
- **Trailing stop**: per-instrument activation + buffer (volatile = wider trail)
- **Direction lock**: when Trend + Ichimoku both strong (>=0.6) and agree, direction follows them
- **ML inversion**: models with <48% accuracy get inverted (43% wrong = 57% right inverted)
- **Spread check**: must be < 10% of TP (from book: transaction costs are real enemy)
- **Flow check**: >60% of TFs opposing direction blocks trade
- **No single-algo overrides** — ensemble decides
- **Regime-aware**: Hurst exponent gates which algos are active (mean-reversion OR trend, not both)
- Ralph imports v5 as a module via `import master_trader_v5 as v5`

## MT5 Connection

- MCP server config: `~/.claude.json` (for `/trading` skill in Claude Code)
- Python direct: `mt5.initialize()` with path `C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe`
- Account: IC Markets contest #7945118, EUR currency, 1:500 leverage
- MT5 must be running with AutoTrading enabled (green button)

## Dependencies

```
MetaTrader5 xgboost lightgbm scikit-learn pandas numpy scipy statsmodels hmmlearn
```

Python 3.12 at `C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe`
