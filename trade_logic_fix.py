"""
Trade Logic Documentation — Complete System v5
================================================

## SYSTEM OVERVIEW
Ralph Wiggum v5 — 1% Daily Target System
- Scans 30 instruments every 60 seconds
- Opens the HIGHEST confidence signal
- While positions are open, keeps scanning for more opportunities
- Opens additional instruments if confidence is high enough
- NEVER opens 2 positions on the same instrument
- Correlation filter: no BTC+ETH simultaneously, no EUR+GBP pairs, etc.
- Volume dynamically calculated from predicted price move
- 1:1 risk/reward (SL same distance as TP)
- Daily target: 1% of account balance
- When target balance reached → close all positions, sleep until midnight
- If a trade loses → keep scanning to recover and hit the daily target

## DAILY CYCLE
00:00 UTC → Reset: read balance, calculate 1% target, set target_balance
Every 60s → Scan all trained instruments (11 analysis layers)
  → Monitor existing positions (non-blocking check)
  → If target_balance reached → close all, record WIN, sleep
  → If total P&L <= -target → close all losing, keep scanning to recover
  → Rank all passing signals by confidence (highest first)
  → Open BEST signal (skip instruments already open)
Midnight → Reset and repeat

## MULTI-INSTRUMENT RULES
1. Each scan picks the highest-confidence signal that passes safety
2. Never open same instrument twice (checked in fast_scan + execute_signal)
3. Correlation groups block duplicates: {BTC,ETH,SOL,LTC,XRP,ADA,DOG,BNB}, {EUR pairs}, {GBP pairs}, {XAU,XAG}
4. Volume sized for remaining daily target (not full target)
5. Individual position SL = predicted move distance (1:1 risk/reward)
6. Daily SL = -1% of starting balance across ALL positions combined

## VOLUME CALCULATION (volume_calculator.py)
volume = target_eur / (predicted_move_in_ticks * tick_value_eur)
- Uses MT5 trade_tick_value for exact EUR per tick (no manual conversion)
- Predicted move from H1/H4 ATR: min(ATR*sqrt(4)*0.7, momentum*3, H4_ATR*0.6)
- Clamped to broker min/max, margin-checked
- Volume sized for REMAINING target (after losses, need more to recover)

## FIXES APPLIED
1. Direction lock — Trend + Ichimoku both strong = follow them
2. ML inversion — models below 48% accuracy get inverted
3. Spread check — must be < 10% of TP (book: transaction costs matter)
4. Flow check — blocks trades where >60% of TFs oppose direction
5. Regime gating — Hurst selects mean-reversion OR trend algos, never both
6. Regime uncertainty — vol spike > 1.8 reduces all algo weights 30%
7. Consecutive loss breaker — 3+ losses = double confidence requirement
8. Kelly criterion — volume scaled by win_rate and profit_factor
9. Correlation filter — no BTC+ETH simultaneously (correlated)
10. Book: bid-ask bounce filter — 3 tiny alternating candles = noise
11. Book: liquidity shock → mean reversion expected
12. Book: price resiliency — fast reversion = strong equilibrium
13. Duplicate instrument protection — never 2 positions on same symbol

## PER-INSTRUMENT ALGOS (from web research)
- BTCUSD: Trend following + EMA(20/50), RSI, MACD, Volume — hold 4-24h
- ETHUSD: Swing with Fibonacci + StochRSI, Golden Pocket — hold 4-12h
- EURUSD: Timeframe-stacked D1+H4, ADX, BB, ATR sizing — hold 6-24h
- XAUUSD: Macro-driven + EMA/SMA crossover H4, DXY correlation — hold 4-24h
- US500: Stochastic + Williams%R + Volume, overnight vs daytime — hold 1-24h

## EXTERNAL API INTEGRATION (planned)
- Whale Alert: large crypto transactions before price moves
- Alpha Vantage: institutional volume data for forex/stocks
- Finnhub: market sentiment + insider trades

## FROM BOOK "Liquidity, Markets and Trading in Action"
- Spread = real cost → TP reduced by spread in simulation
- Trade with flow → direction lock when trend algos agree
- Friction causes deviation → don't expect perfection
- Liquidity shock → price reverts to equilibrium → fade it
- Bid-ask bounce → filter tiny alternating candles as noise
- Price resiliency → fast reversion = safe mean reversion trades
"""
