---
name: ralph_trading
description: Start Ralph Wiggum trading watchdog. First trains models if needed, then runs fast scanner. Pass comma-separated pairs as argument (e.g. /ralph_trading BTCUSD,ETHUSD) or no args for all. Add 'train' to force retraining. Add 'no_logging' for silent.
user-invocable: true
---

# Ralph Trading — Two-Step System

## Step 1: Check if models exist, train if needed

Before running Ralph, check if trained models exist:
```bash
ls C:\claude\models\*_trained.pkl 2>/dev/null | head -5
```

If no models found, or user says "train", run the trainer first:
```bash
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\trainer.py" $ARGUMENTS
```

Trainer downloads 1 year of data, trains ALL ML models (XGBoost, LightGBM, RF, Neural Brain, TCN, Strategy Selector), saves to `C:\claude\models\`. Takes 10-30 minutes. Run every 15 days.

## Step 2: Start Ralph (fast scanner)

```bash
"C:\Users\donmi\AppData\Local\Programs\Python\Python312\python.exe" "C:\claude\ralph_wiggum.py" $ARGUMENTS
```

Ralph loads pre-trained models into RAM (~5 seconds), then scans every 60 seconds (~10 seconds per scan). No training during scanning.

## Arguments

- **No args**: scan all enabled instruments from `list.txt`
- **Pairs**: `/ralph_trading BTCUSD,ETHUSD` — scan only these
- **Train**: `/ralph_trading BTCUSD train` — force retrain then scan
- **Silent**: `/ralph_trading BTCUSD no_logging` — no log output
- **Combined**: `/ralph_trading BTCUSD,ETHUSD train` — train then scan

## When invoking

Parse the arguments:
- If "train" is in args: run trainer.py first, wait for it to finish, then run ralph
- Otherwise: just run ralph directly
- Always run ralph in background

## Distributed Scanning

**PC 1** (crypto):
```
/ralph_trading BTCUSD,ETHUSD,SOLUSD,XRPUSD,ADAUSD,LTCUSD
```

**PC 2** (forex):
```
/ralph_trading EURUSD,GBPUSD,USDJPY,USDCHF,AUDUSD,NZDUSD
```

**PC 3** (commodities):
```
/ralph_trading XAUUSD,XAGUSD,US500,USTEC
```

## Watch logs
```
powershell Get-Content C:\claude\ralph_log.txt -Wait
```

## Stop
```bash
taskkill //F //IM python.exe
```

## What Ralph does per scan (11 layers, ~10 seconds)

1. Download 500 latest M5 candles (instant)
2. ML predictions from RAM (XGB, LGB, RF — instant)
3. Neural Brain prediction from RAM (Transformer — instant)
4. TCN prediction from RAM (Conv Net — instant)
5. Multi-TF alignment (download H1, H4, D1 — fast)
6. 17 rule-based algorithms (compute from features — instant)
7. Monte Carlo simulation (1000 paths — fast)
8. Smart Money Concepts (AMD cycle — instant)
9. BTC-specific algos (if BTCUSD — instant)
10. News sentiment (from DB — instant)
11. Strategy Selector from RAM (instant)

If confidence >= 60% and all safety filters pass → OPEN TRADE automatically.
