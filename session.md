# Trading Session Log

> **Session ID:** `77e6a457-e5b0-4c7e-8b71-f83dec907c13`
> **Full system context:** See [context.md](context.md) for architecture, algorithms, instruments, risk rules, and lessons learned.
> **Run command:** `"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\ralph_wiggum.py"`

## Account
- **Broker:** IC Markets (contest account)
- **Account #:** 7945118
- **Server:** ICMarketsSC-MT5-2
- **Currency:** EUR
- **Leverage:** 1:500
- **Starting Balance:** ~EUR 35.90
- **Current Balance:** EUR 22.41 (as of 2026-03-28 14:30 UTC)
- **Total Lost:** EUR 13.49 from starting balance
- **Trade History:** 7+ trades, 0 wins — all from early system before fixes
- **Status:** System completely rebuilt with 11 analysis layers, all critical bugs fixed

## System Setup

### MCP Connection
- MetaTrader MCP server in `~/.claude.json` (added via `claude mcp add`)
- MT5 terminal must be running with AutoTrading enabled (green button)
- MT5 path: `C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe`

### Primary Script
```
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\master_trader_v5.py"
```

### Installed Packages
- MetaTrader5, XGBoost, LightGBM, scikit-learn, pandas, numpy

## Trading Rules
- **75% minimum confidence** to open any trade
- **7 safety filters** must ALL pass before executing
- **Trailing stop:** activates at +EUR 1.00, trails EUR 0.50 behind peak (unlimited upside)
- **Hard SL** on every trade (2x TP distance)
- **Max loss:** EUR 5 per trade
- **Equity floor:** EUR 15 (stop trading if below)
- **1 position max** at a time

## Algorithms (12 total)
**6 ML Models:** XGBoost (deep), LightGBM, Random Forest, Extra Trees, AdaBoost, XGBoost (wide)
**6 Rule-Based:** Mean Reversion, Momentum, Volume-Price, Trend Alignment, Support/Resistance, Ichimoku Cloud, Divergence Detector, Session Filter

## Markets Scanned (17 instruments)
- **Crypto (6):** BTCUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LTCUSD
- **Forex (7):** EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, NZDUSD, USDCAD
- **Commodities (4):** XAUUSD, XAGUSD, XTIUSD, XBRUSD

## History Storage
All data saved to `C:\claude\history\{SYMBOL}\{SYMBOL}-{TF}.csv`

## Trade History

### Trade #1 — BUY BTCUSD (lost)
- **Date:** 2026-03-28 ~01:20 UTC
- **Entry:** $65,958.28 @ 0.1 lot
- **Exit:** manual close
- **Result:** ~-EUR 1.90
- **Lesson:** No hard SL was set. Trade went to +EUR 3.56 but trailing stop via MCP modify_position failed (minimum stop distance too wide on BTC). Should have closed at target.

### Trade #2 — SELL BTCUSD (lost)
- **Date:** 2026-03-28 ~01:45 UTC
- **Entry:** $65,947.04 @ 0.1 lot
- **Exit:** manual close at $66,060.58
- **Result:** -EUR 9.87
- **Lesson:** ML model had only 58% confidence and 52.7% accuracy. BTC bounced $113 against us. No hard SL was set on the position. Monitor script was trailing but never reached profit.

### Trade #3 — (none)
- **Date:** 2026-03-28 ~03:00 UTC
- **Scanner result:** BTCUSD BUY 29-31% confidence
- **Action:** NO TRADE (below 75% threshold)
- **Lesson:** 75% rule working correctly. Saved us from another potential loss.

## Scan Results Log

### Scan 2026-03-28 03:15 UTC
- Only BTCUSD active (weekend — forex/gold/oil closed)
- BTCUSD: BUY 31.6% confidence — BLOCKED
- ML models split: 4 BUY / 2 SELL, no strong consensus
- Average accuracy: 54.5%

## Key Lessons
1. Always set hard SL immediately via order request, not via modify_position after
2. BTC minimum stop distance is ~$50, making tight trailing via SL modification impossible — use script-based 1-sec polling instead
3. 50-58% ML accuracy is NOT enough to trade — lost EUR 9.87 on a "confident" signal
4. IC Markets closes ALL markets (including crypto CFDs) on weekends ~Friday 23:55 UTC
5. Weekend/low-liquidity = choppy, unpredictable moves — avoid
6. The 75% rule exists because of real losses. Never override it.
7. MCP config goes in `~/.claude.json`, NOT `~/.claude/settings.json`
8. AutoTrading must be enabled in MT5 before starting Claude Code
9. Single-algo EXTREME override caused losses — removed, ensemble decides now
10. Confidence formula was broken (max ~0.35) — fixed with proper normalization
11. Mean reversion + trend algos cancel each other — fixed with Hurst regime gating

## Complete System (as of 2026-03-28 14:30 UTC)

**13 Python modules | 5,500+ lines | 11 analysis layers | 237KB knowledge DB**

```
C:\claude\
  ralph_wiggum.py        409 lines  MAIN watchdog
  master_trader_v5.py  1,442 lines  Engine (17 algos + regime + ML)
  knowledge_db.py        672 lines  SQLite DB + model cache + regime learning
  neural_brain.py        456 lines  Self-learning Transformer (trains daily)
  strategy_selector.py   327 lines  ML picks which strategy works NOW
  tcn_model.py           335 lines  Temporal Conv Network (GPU)
  news_sentiment.py      339 lines  NLP on financial news + macro
  visual_analyzer.py     352 lines  Chart patterns (OpenCV)
  btc_algos.py           311 lines  8 Bitcoin-specific algorithms
  smc_algo.py            270 lines  Smart Money Concepts (AMD cycle)
  monte_carlo.py         184 lines  3000-path price simulation
  backtester.py          141 lines  Historical trade testing
  decision_table.py      ~200 lines Bridge: Python → JSON → Claude Code
```

### Decision Flow:
1. Ralph runs v5 scan
2. v5 writes `decision_table.json` with ALL 11 layers of analysis
3. Claude Code reads the table via `/trading` command
4. Claude makes final GO/NO-GO decision based on the numbers
5. If GO: Ralph executes trade with hard SL + trailing stop

## Scripts (only 2 files, old ones deleted)

| Script | Role |
|--------|------|
| `C:\claude\ralph_wiggum.py` | **MAIN** — Run this. Continuous loop calling v5. |
| `C:\claude\master_trader_v5.py` | **ENGINE** — Called by Ralph. ML scan logic. |

### Run command:
```
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\ralph_wiggum.py"
```

See [context.md](context.md) for full architecture details.

### Run with specific pairs:
```
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\ralph_wiggum.py" XAUUSD,BTCUSD,EURUSD
```

### Distributed (split across PCs):
- PC1 crypto: `/ralph_trading BTCUSD,ETHUSD,SOLUSD,XRPUSD,ADAUSD,LTCUSD,DOGUSD,BNBUSD,DOTUSD,LNKUSD,AVXUSD,UNIUSD`
- PC2 forex: `/ralph_trading EURUSD,GBPUSD,USDJPY,USDCHF,AUDUSD,NZDUSD,USDCAD,EURGBP,EURJPY,GBPJPY`
- PC3 commodities+indices: `/ralph_trading XAUUSD,XAGUSD,XTIUSD,XBRUSD,US500,US30,USTEC,DE40`

## Scan Results Log

### Scan 2026-03-28 03:21 UTC — BTCUSD (v5 with all algos listed + caching)
- BTCUSD: SELL signal, 23-32% confidence — **BLOCKED**
- ML models: XGB:SELL, LGB:SELL, RF:SELL (all 3 agree SELL)
- Timeframes: M1:DN, M5:DN, M15:DN (all 3 DOWN)
- Individual algo breakdown:
  - Trend: -0.80 (strong SELL), Ichimoku: -0.70 (SELL)
  - VWAP: +0.70 (BUY — oversold vs VWAP), MeanRev: +0.40 (BUY — RSI oversold)
  - OFI: +0.30 (slight BUY), Momentum: -0.25 (SELL)
  - S/R, Hurst, Divergence, VolRegime: 0.00 (neutral)
- Conflict: trend says SELL but mean reversion says BUY = no clear edge
- Model cache working: Cycle 1 trained fresh (90s), Cycles 2-3 used cache (20s each)
- Knowledge DB: 9 total scans recorded

### Scan 2026-03-28 03:09 UTC — USDCHF (market closed detection)
- Market correctly detected as CLOSED: `Active: 0`
- No download, no training, instant skip
- is_market_open() now checks tick age > 5 minutes

### Scan 2026-03-28 02:35 UTC — XAUUSD only
- XAUUSD: SELL signal, 38.7% confidence — **BLOCKED**
- ML models: XGB:BUY, LGB:BUY, RF:BUY (all 3 say BUY)
- Timeframes: M1:DN, M5:DN, M15:DN (all 3 say DOWN)
- ML says BUY but rule algos say SELL = mixed signal = low confidence
- Blocked: conf 38.7% < 60% + doji candle
- Average ML accuracy: 57.0%
- Scan time: ~87 seconds for 1 instrument

### Scan 2026-03-28 01:53 UTC — All 30 instruments
- Only BTCUSD produced a signal: BUY 31.6% — **BLOCKED**
- All other instruments: too low confidence
- Best: BTCUSD at 31.6%

### Scan 2026-03-28 01:45 UTC — All 30 instruments (v5 first run)
- All 30 downloaded successfully (M1+M5+M15)
- BTCUSD: BUY 29.1% — BLOCKED
- No instruments above 60%

## System Updates (2026-03-28)

### v5 Engine Updates
- Added 5 new algorithms: VWAP Reversion, Hurst Regime, Order Flow Imbalance, Entropy Filter, Vol Regime (now 17 total)
- GPU acceleration: PyTorch neural net on Radeon RX 590 via DirectML
- Reduced CPU tree models (XGB:50t, LGB:50t, RF:30t) for faster scans
- Added retry logic for downloads (5 retries per timeframe)
- Added try/except around each instrument (crash doesn't kill scan)
- Market open/close protection (blocks trading during London/NY/Asian open+close)

### Ralph Wiggum v3
- Accepts command-line pairs: `ralph_wiggum.py BTCUSD,EURUSD`
- `/ralph_trading` skill created for easy invocation
- Clean logging to `ralph_log.txt` (append only)
- BLOCKED reasons on same line as ALGO output
- Removed animation (too fragile with file-based logs)

### Packages Installed
- XGBoost, LightGBM, torch-directml (AMD GPU), hmmlearn, statsmodels

## YouTube Research Applied (2026-03-28)

Strategies learned from YouTube videos and implemented into the system:

| Video | Concept | Implementation |
|-------|---------|---------------|
| Monte Carlo simulation | Geometric Brownian Motion, 3000+ price paths | `monte_carlo.py` — probability of hitting TP vs SL |
| Temporal Convolutional Network | 64-bar window, causal convolutions, deadband, vol-scaling | `tcn_model.py` — GPU neural net on RX 590 |
| Smart Money Concepts (AMD) | Accumulation/Manipulation/Distribution cycle | `smc_algo.py` — liquidity sweeps, FVG, order blocks |
| AI news sentiment | NLP on headlines predicts market direction | `news_sentiment.py` — RSS feeds, 130+ keywords, macro indicators |
| Chart pattern trading | Bullish flags, three white soldiers, swing breakouts | `visual_analyzer.py` — candlestick + chart patterns |
| Backtesting before trading | Test strategy on history before going live | `backtester.py` — 50 simulated trades, blocks losing strategies |
| Macro indicators for ML | Interest rates, inflation, VIX, unemployment | `news_sentiment.py` — macro keywords at 1.5x weight |
| "None work all the time" | Track WHEN each algo works using statistics | `knowledge_db.py` — algo regime performance tracking |
| HFT awareness | Avoid thin liquidity, wide stops vs spoofing | Market open/close protection, spread checks |

## Critical Fixes (post-mortem 2026-03-28)

| Fix | Problem | Solution |
|-----|---------|----------|
| Confidence formula | Max possible was ~0.35, threshold 0.60 unreachable | Normalize by actual max possible score |
| ML labels | Fixed TP made most labels "WAIT" | ATR-relative binary labels |
| Algo conflict | Mean reversion fought trend = always 0 | Regime-based: Hurst gates which algos are active |
| EXTREME override | Single algo bypassed safety, caused losses | Removed — ensemble decides, no overrides |
| Risk:reward | Risking EUR 1.39 to make EUR 0.50 | Trail 0.25 (was 0.50), SL 1.5x (was 2x) |
| SL removed on retry | Trades went through with NO stop loss | Never remove SL, widen to broker minimum |
| Loss cooldown | Same instrument losing repeatedly | 0% win rate requires 75% confidence |

## Next Steps
- Run Ralph during **London/NY overlap (13:00-16:00 UTC weekdays)** for best signals
- More instruments = more chances to find 60%+ signal
- Split across PCs with `/ralph_trading` for faster scanning
- Monitor algo regime performance learning in knowledge DB
- Consider lowering to 55% if no trades found after a full week of scanning

### OPEN: SELL BTCUSD 0.01lot @ 0.00000 #4392786666 | 2026-03-28 03:31

### OPEN: SELL BTCUSD 0.01lot @ 0.00000 #4392788813 | 2026-03-28 04:49

### OPEN: BUY BTCUSD 0.01lot @ 0.00000 #4392791815 | 2026-03-28 06:25

### TRAIL CLOSE #4392791815 BTCUSD P&L:0.66 Peak:1.17 | Bal: EUR 23.03

### OPEN: BUY BTCUSD 0.01lot @ 0.00000 #4392793275 | 2026-03-28 07:23

### TRAIL CLOSE #4392793275 BTCUSD P&L:0.54 Peak:1.07 | Bal: EUR 23.69

### OPEN: BUY BTCUSD 0.01lot @ 0.00000 #4392795896 | 2026-03-28 09:01

### OPEN: SELL BTCUSD 0.01lot @ 0.00000 #4392799500 | 2026-03-28 10:33

### TRAIL CLOSE #4392799500 BTCUSD P&L:0.68 Peak:1.19 | Bal: EUR 22.82

### OPEN: SELL BTCUSD 0.01lot @ 0.00000 #4392802974 | 2026-03-28 11:33
