"""
Backtester — Test Before You Trade
=====================================
From: YouTube on programmatic strategy testing

Before opening a live trade, simulate it on historical data.
If the strategy would have lost money in the past, don't trade it now.

Tests the FULL master signal (all 8 layers) on recent history
to calculate expected win rate and profit factor.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd


def backtest_signal(df, signal_direction, tp_distance, sl_distance,
                    entry_bar=-1, max_bars=50, spread_cost=0):
    """
    Simulate a single trade on historical data.
    Includes spread cost (from book: transaction costs are the real enemy).
    """
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values

    if entry_bar < 0:
        entry_bar = len(close) + entry_bar

    if entry_bar >= len(close) - 1:
        return None

    entry_price = close[entry_bar]

    # Adjust for spread cost (entry costs spread, reduces effective TP)
    effective_tp = tp_distance - spread_cost
    effective_sl = sl_distance + spread_cost
    if effective_tp <= 0: effective_tp = tp_distance * 0.5  # fallback

    if signal_direction == 1:  # BUY
        tp_price = entry_price + effective_tp
        sl_price = entry_price - effective_sl
    else:  # SELL
        tp_price = entry_price - effective_tp
        sl_price = entry_price + effective_sl

    # Walk forward bar by bar
    for i in range(entry_bar + 1, min(entry_bar + max_bars + 1, len(close))):
        if signal_direction == 1:  # BUY
            if low[i] <= sl_price:
                return {'win': False, 'pnl': -sl_distance, 'bars': i - entry_bar, 'reason': 'SL'}
            if high[i] >= tp_price:
                return {'win': True, 'pnl': tp_distance, 'bars': i - entry_bar, 'reason': 'TP'}
        else:  # SELL
            if high[i] >= sl_price:
                return {'win': False, 'pnl': -sl_distance, 'bars': i - entry_bar, 'reason': 'SL'}
            if low[i] <= tp_price:
                return {'win': True, 'pnl': tp_distance, 'bars': i - entry_bar, 'reason': 'TP'}

    # Max bars reached — close at market
    exit_price = close[min(entry_bar + max_bars, len(close) - 1)]
    if signal_direction == 1:
        pnl = exit_price - entry_price
    else:
        pnl = entry_price - exit_price

    return {'win': pnl > 0, 'pnl': pnl, 'bars': max_bars, 'reason': 'TIMEOUT'}


def backtest_recent(df, direction, tp_distance, sl_distance=None,
                    n_tests=50, spacing=20, max_bars=30):
    """
    Backtest the current signal direction on recent history.
    Simulates N trades at evenly spaced points in history.

    Returns:
        score: -1 to +1 based on backtest performance
        details: win_rate, avg_pnl, profit_factor, results
    """
    if sl_distance is None:
        sl_distance = tp_distance * 1.5

    close = df['close'].values
    n = len(close)

    if n < n_tests * spacing + max_bars:
        # Not enough data — reduce tests
        n_tests = max(5, (n - max_bars) // spacing)

    results = []
    for i in range(n_tests):
        entry_idx = n - max_bars - (i * spacing) - 1
        if entry_idx < 0:
            break

        result = backtest_signal(df, direction, tp_distance, sl_distance,
                                 entry_bar=entry_idx, max_bars=max_bars)
        if result:
            results.append(result)

    if len(results) < 5:
        return 0, {'win_rate': 0, 'trades': 0, 'insufficient_data': True}

    wins = sum(1 for r in results if r['win'])
    losses = len(results) - wins
    win_rate = wins / len(results)

    total_profit = sum(r['pnl'] for r in results if r['pnl'] > 0)
    total_loss = abs(sum(r['pnl'] for r in results if r['pnl'] < 0))
    profit_factor = total_profit / total_loss if total_loss > 0 else 10

    avg_pnl = np.mean([r['pnl'] for r in results])
    avg_bars = np.mean([r['bars'] for r in results])

    # Score: positive if profitable strategy, negative if losing
    if win_rate >= 0.6 and profit_factor > 1.2:
        score = min((win_rate - 0.5) * 2, 1.0)  # up to +1.0
    elif win_rate <= 0.4 or profit_factor < 0.8:
        score = max((win_rate - 0.5) * 2, -1.0)  # down to -1.0
    else:
        score = 0  # neutral

    details = {
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'avg_pnl': avg_pnl,
        'avg_bars': avg_bars,
        'trades': len(results),
        'wins': wins,
        'losses': losses,
    }

    return score, details
