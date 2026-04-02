"""
Smart Money Concepts (SMC) Algorithm
======================================
From: YouTube short on AMD cycle

The market follows a repeating cycle:
1. ACCUMULATION — price moves sideways (consolidation)
2. MANIPULATION — fake breakout, takes liquidity, traps traders
3. DISTRIBUTION — real move in opposite direction of the fake breakout

Also detects:
- Fair Value Gaps (FVG) — imbalance zones where price will return
- Liquidity Sweeps — price hunts stop losses then reverses
- Order Blocks — institutional entry zones

This is how smart money (banks, hedge funds) actually moves markets.
"""

import numpy as np
import pandas as pd


def detect_consolidation(df, lookback=50, threshold_pct=0.3):
    """
    Detect if price is in ACCUMULATION (consolidation).
    Sideways range = high and low stay within threshold% of each other.
    """
    if len(df) < lookback:
        return False, 0, 0

    recent = df.tail(lookback)
    high = recent['high'].max()
    low = recent['low'].min()
    mid = (high + low) / 2
    range_pct = (high - low) / mid * 100

    # Consolidation: range < threshold%
    is_consolidating = range_pct < threshold_pct

    return is_consolidating, high, low


def detect_liquidity_sweep(df, consolidation_high, consolidation_low, lookback=10):
    """
    Detect MANIPULATION — price breaks above/below consolidation then reverses.
    This is the liquidity grab / fake breakout.
    """
    if len(df) < lookback or consolidation_high == 0:
        return None, 0

    recent = df.tail(lookback)
    close = recent['close'].values
    high = recent['high'].values
    low = recent['low'].values

    # Check for sweep above consolidation (bearish manipulation)
    swept_high = high.max() > consolidation_high
    closed_below = close[-1] < consolidation_high

    # Check for sweep below consolidation (bullish manipulation)
    swept_low = low.min() < consolidation_low
    closed_above = close[-1] > consolidation_low

    if swept_high and closed_below:
        # Price went above range then came back = bearish manipulation
        sweep_size = (high.max() - consolidation_high) / consolidation_high * 100
        return 'bearish_sweep', sweep_size

    if swept_low and closed_above:
        # Price went below range then came back = bullish manipulation
        sweep_size = (consolidation_low - low.min()) / consolidation_low * 100
        return 'bullish_sweep', sweep_size

    return None, 0


def detect_fair_value_gap(df, lookback=20):
    """
    Detect Fair Value Gaps (FVG) — imbalance in price where orders weren't filled.
    FVG occurs when candle N-1's low > candle N+1's high (bullish FVG)
    or candle N-1's high < candle N+1's low (bearish FVG).
    Price tends to return to fill these gaps.
    """
    if len(df) < lookback + 3:
        return []

    gaps = []
    recent = df.tail(lookback)
    highs = recent['high'].values
    lows = recent['low'].values
    closes = recent['close'].values

    for i in range(1, len(recent) - 1):
        # Bullish FVG: gap between candle before and after (price skipped up)
        if lows[i+1] > highs[i-1]:
            gap_size = (lows[i+1] - highs[i-1]) / closes[i] * 100
            gaps.append({
                'type': 'bullish_fvg',
                'top': lows[i+1],
                'bottom': highs[i-1],
                'midpoint': (lows[i+1] + highs[i-1]) / 2,
                'size_pct': gap_size,
                'filled': closes[-1] < lows[i+1],  # is price already in the gap?
            })

        # Bearish FVG: gap between candle before and after (price skipped down)
        if highs[i+1] < lows[i-1]:
            gap_size = (lows[i-1] - highs[i+1]) / closes[i] * 100
            gaps.append({
                'type': 'bearish_fvg',
                'top': lows[i-1],
                'bottom': highs[i+1],
                'midpoint': (lows[i-1] + highs[i+1]) / 2,
                'size_pct': gap_size,
                'filled': closes[-1] > highs[i+1],  # is price already in the gap?
            })

    return gaps


def detect_order_block(df, lookback=30):
    """
    Detect Order Blocks — the last opposing candle before a strong move.
    This is where institutions placed their orders.
    """
    if len(df) < lookback:
        return []

    blocks = []
    recent = df.tail(lookback)
    opens = recent['open'].values
    closes = recent['close'].values
    highs = recent['high'].values
    lows = recent['low'].values

    for i in range(2, len(recent) - 2):
        # Bullish order block: bearish candle followed by strong bullish move
        if closes[i] < opens[i]:  # bearish candle
            # Next 2 candles are strongly bullish
            future_move = (closes[i+2] - closes[i]) / closes[i] * 100
            if future_move > 0.3:  # strong bullish move
                blocks.append({
                    'type': 'bullish_ob',
                    'high': highs[i],
                    'low': lows[i],
                    'midpoint': (highs[i] + lows[i]) / 2,
                    'strength': future_move,
                })

        # Bearish order block: bullish candle followed by strong bearish move
        if closes[i] > opens[i]:  # bullish candle
            future_move = (closes[i] - closes[i+2]) / closes[i] * 100
            if future_move > 0.3:  # strong bearish move
                blocks.append({
                    'type': 'bearish_ob',
                    'high': highs[i],
                    'low': lows[i],
                    'midpoint': (highs[i] + lows[i]) / 2,
                    'strength': future_move,
                })

    return blocks


def compute_smc_score(df):
    """
    Full SMC (Smart Money Concepts) analysis.

    The AMD cycle:
    1. Detect if we're in accumulation (consolidation)
    2. Detect if manipulation happened (liquidity sweep)
    3. If manipulation happened, expect DISTRIBUTION in opposite direction
    4. Look for FVG and Order Block as entry confirmation

    Returns:
        score: -1 to +1
        details: dict with all SMC findings
    """
    if len(df) < 100:
        return 0, {}

    close = df['close'].values
    current_price = close[-1]

    details = {
        'phase': 'unknown',
        'consolidation': False,
        'sweep': None,
        'fvg_count': 0,
        'ob_count': 0,
    }

    # Step 1: Check for recent consolidation
    is_cons, cons_high, cons_low = detect_consolidation(df, lookback=50, threshold_pct=1.5)
    details['consolidation'] = is_cons
    details['cons_range'] = (cons_high, cons_low)

    # Step 2: Check for liquidity sweep (manipulation)
    sweep_type, sweep_size = detect_liquidity_sweep(df, cons_high, cons_low, lookback=15)
    details['sweep'] = sweep_type
    details['sweep_size'] = sweep_size

    # Step 3: Detect FVGs
    fvgs = detect_fair_value_gap(df, lookback=30)
    unfilled_fvgs = [g for g in fvgs if not g['filled']]
    details['fvg_count'] = len(unfilled_fvgs)
    details['fvgs'] = unfilled_fvgs[-3:] if unfilled_fvgs else []  # last 3

    # Step 4: Detect Order Blocks
    obs = detect_order_block(df, lookback=30)
    details['ob_count'] = len(obs)
    details['obs'] = obs[-3:] if obs else []

    # Step 5: Score based on AMD cycle
    score = 0

    if sweep_type == 'bullish_sweep':
        # Manipulation below = expect DISTRIBUTION UP
        details['phase'] = 'manipulation_bearish_done'
        # Volume-weighted sweep (from YouTube: bigger volume = more significant)
        vol_weight = min(sweep_size * 2, 1.0)  # larger sweep = stronger signal
        score += 0.5 * (0.5 + vol_weight * 0.5)

        # Confirm with bullish FVG nearby (wider zone 0.8% from video)
        for fvg in unfilled_fvgs:
            if fvg['type'] == 'bullish_fvg' and abs(current_price - fvg['midpoint']) / current_price < 0.008:
                score += 0.3
                details['phase'] = 'distribution_up'
                details['entry_zone'] = 'FVG'
                break

        # Confirm with bullish order block nearby
        for ob in obs:
            if ob['type'] == 'bullish_ob' and abs(current_price - ob['midpoint']) / current_price < 0.008:
                score += 0.2
                details['target'] = 'order_block'
                break

    elif sweep_type == 'bearish_sweep':
        details['phase'] = 'manipulation_bullish_done'
        vol_weight = min(sweep_size * 2, 1.0)
        score -= 0.5 * (0.5 + vol_weight * 0.5)

        for fvg in unfilled_fvgs:
            if fvg['type'] == 'bearish_fvg' and abs(current_price - fvg['midpoint']) / current_price < 0.008:
                score -= 0.3
                details['phase'] = 'distribution_down'
                details['entry_zone'] = 'FVG'
                break

        for ob in obs:
            if ob['type'] == 'bearish_ob' and abs(current_price - ob['midpoint']) / current_price < 0.008:
                score -= 0.2
                details['target'] = 'order_block'
                break

    elif is_cons:
        # Still in accumulation — no trade, wait for manipulation
        details['phase'] = 'accumulation'
        score = 0

    else:
        # Check for FVG fill opportunities without clear AMD cycle
        for fvg in unfilled_fvgs:
            if fvg['type'] == 'bullish_fvg' and current_price < fvg['top'] and current_price > fvg['bottom']:
                score += 0.3  # price filling bullish FVG from below
                details['phase'] = 'fvg_fill_bullish'
                break
            if fvg['type'] == 'bearish_fvg' and current_price > fvg['bottom'] and current_price < fvg['top']:
                score -= 0.3  # price filling bearish FVG from above
                details['phase'] = 'fvg_fill_bearish'
                break

    return np.clip(score, -1, 1), details


def compute_smc_multi_tf(df_m5, df_h1=None, df_h4=None):
    """
    Multi-timeframe SMC analysis (from YouTube: ICT multi-TF).
    Higher TF FVGs and order blocks are stronger signals.
    """
    # Primary analysis on M5
    score_m5, details_m5 = compute_smc_score(df_m5)

    # Check H1 for higher-TF confirmation
    score_h1 = 0
    if df_h1 is not None and len(df_h1) > 50:
        score_h1, details_h1 = compute_smc_score(df_h1)
        details_m5['h1_phase'] = details_h1.get('phase', 'unknown')
        details_m5['h1_fvg'] = details_h1.get('fvg_count', 0)

    # Check H4 for even higher-TF
    score_h4 = 0
    if df_h4 is not None and len(df_h4) > 30:
        score_h4, details_h4 = compute_smc_score(df_h4)
        details_m5['h4_phase'] = details_h4.get('phase', 'unknown')

    # Combine: M5 = 50%, H1 = 30%, H4 = 20%
    combined = score_m5 * 0.5 + score_h1 * 0.3 + score_h4 * 0.2

    # If all timeframes agree, boost
    if score_m5 != 0 and score_h1 != 0:
        if (score_m5 > 0) == (score_h1 > 0):
            combined *= 1.3  # multi-TF confirmation

    return np.clip(combined, -1, 1), details_m5
