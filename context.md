# Trading System Context — v5 Final

## Architecture

```
User -> Dashboard (localhost:8050) -> Start Training / Start Ralph

TRAINER (every 15 days):
  Phase 1: Download 1yr data -> Train XGB/LGB/RF/Brain/TCN/Strategy -> Save .pkl
  Phase 2: Optimize per-instrument params -> Save to DB

RALPH (runs continuously, ~5s per scan):
  Startup: Load ALL .pkl models into RAM
  Loop every 60s:
    1. Download 500 latest M5 candles
    2. ML predictions from RAM (instant)
    3. Neural Brain prediction (instant)
    4. TCN prediction (instant)
    5. Multi-TF alignment (H1, H4, D1)
    6. 17 rule-based algos (regime-gated)
    7. Monte Carlo (1000 paths)
    8. Smart Money Concepts
    9. BTC-specific algos (if BTC)
    10. News sentiment
    11. Strategy Selector
    -> Per-instrument confidence check
    -> If passed: OPEN TRADE -> trailing stop monitor
```

## Files (20 Python modules, 8,400 lines)

| File | Lines | Role |
|------|-------|------|
| master_trader_v5.py | 1,534 | Engine: features, algos, ML, safety filters |
| dashboard.py | 904 | Web UI: 6 pages |
| ralph_wiggum.py | 727 | Fast watchdog: scan + trade + monitor |
| knowledge_db.py | 672 | SQLite DB: scans, trades, models |
| trainer.py | 467 | Heavy training (Phase 1 + Phase 2) |
| neural_brain.py | 461 | Self-learning Transformer |
| scan_recorder.py | 411 | DB recording: rounds, signals, params |
| instrument_optimizer.py | 403 | Per-instrument parameter optimization |
| visual_analyzer.py | 352 | Chart patterns (OpenCV) |
| news_sentiment.py | 339 | News NLP (130+ keywords) |
| tcn_model.py | 335 | Temporal Conv Network (GPU) |
| strategy_selector.py | 327 | ML picks best strategy |
| btc_algos.py | 311 | 8 Bitcoin-specific algorithms |
| smc_algo.py | 306 | Smart Money (AMD cycle, FVG) |
| decision_table.py | 271 | JSON bridge to Claude Code |
| monte_carlo.py | 184 | GBM price simulation |
| process_manager.py | 143 | Subprocess management for web |
| backtester.py | 141 | Historical trade simulation |
| entrypoint.py | 26 | Dashboard entry point |

## Per-Instrument Parameters

Every instrument gets its own optimized config (from trainer Phase 2):

| Parameter | What optimizer sets | Based on |
|-----------|-------------------|----------|
| min_confidence | 15-25% | Hurst regime + historical win rate |
| min_ml_agree | 2-3 | Regime (trending = fewer needed) |
| min_tf_agree | 2-3 | Regime (reversals need more confirm) |
| min_ml_accuracy | 35-40% | Regime type |
| optimal_tp | ATR * 1.5 - spread | Actual volatility minus spread cost |
| optimal_sl | TP * multiplier | Win rate determines tightness |
| sl_multiplier | 1.5-2.0 | Good WR = tighter, poor = wider |
| target_eur | 0.30-1.00 | Volatility level |
| trail_buf | 0.15-0.50 | Volatility level |
| max_loss_eur | 2.00-5.00 | Volatility level |
| best_algo | Per regime | Trend algos OR mean-reversion algos |
| worst_algo | Opposite | Suppressed in current regime |
| best_hour | Highest vol hour | When to trade this instrument |
| worst_hour | Lowest vol hour | When to avoid |

## Key Logic Fixes Applied

1. **Direction lock** — Trend + Ichimoku both strong = lock direction to them (prevents selling in uptrend)
2. **ML inversion** — models below 48% accuracy get inverted (43% wrong = 57% right)
3. **Spread cost in simulation** — optimizer deducts spread from TP (book: transaction costs matter)
4. **ATR smoothing** — uses 20-bar average, not single last bar
5. **Flow check** — blocks trades where >60% of TFs oppose direction
6. **Monitor param cache** — avoids 18K DB queries/hour
7. **Trainer data reuse** — Phase 2 reuses Phase 1 M5 data (no re-download)

## Dashboard Pages

| Page | URL | Content |
|------|-----|---------|
| Home | / | Overview |
| Signals | /signals | All 11 layers per instrument per scan |
| Rankings | /rankings | All instruments per round |
| Live Logs | /logs | CI/CD streaming + Start/Stop Ralph |
| Settings | /settings | Volumes / Global Params / Instrument Params (3 tabs) |
| Training | /training | Train/Optimize per instrument + CI/CD logs |

## From Book: "Liquidity, Markets and Trading in Action"

Key principles embedded in code:
- **Spread = real cost**: TP reduced by spread, spread must be < 10% of TP
- **Trade with flow**: direction lock when trend algos agree
- **Friction causes deviation**: don't expect perfect predictions
- **Market impact**: volume sized relative to liquidity
- **Price discovery quality varies**: per-instrument confidence thresholds
