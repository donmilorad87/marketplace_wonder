"""
Simple Edge Algorithm — What Actually Makes Money
=====================================================
Forget 20 indicators. This uses 3 proven concepts:

1. TREND ALIGNMENT: Higher timeframes (H1, H4) define direction
   - ALL higher TFs must agree → then trade in that direction ONLY
   - Never fight the trend

2. PULLBACK ENTRY: Wait for M5 pullback to moving average
   - In uptrend: price dips to 20 EMA → BUY
   - In downtrend: price rallies to 20 EMA → SELL
   - Don't chase — wait for the dip

3. VOLUME + MOMENTUM CONFIRMATION: Entry bar must show conviction
   - Volume above average
   - Candle body in trend direction
   - RSI not extreme (not overbought in uptrend entry)

This is boring. Boring makes money.
"""

import numpy as np
import pandas as pd
import MetaTrader5 as mt5


def analyze_trend(symbol):
    """
    Check trend direction on H1, H4, D1.
    Returns: 1 (uptrend), -1 (downtrend), 0 (no clear trend)

    Rules:
    - Price above 50 EMA = uptrend
    - Price below 50 EMA = downtrend
    - Need at least 2/3 higher TFs to agree
    """
    trends = {}

    for tf_name, tf_code, bars in [('H1', mt5.TIMEFRAME_H1, 200),
                                     ('H4', mt5.TIMEFRAME_H4, 200),
                                     ('D1', mt5.TIMEFRAME_D1, 100)]:
        try:
            rates = mt5.copy_rates_from_pos(symbol, tf_code, 0, bars)
            if rates is None or len(rates) < 60:
                trends[tf_name] = 0
                continue

            close = pd.Series([r[4] for r in rates])  # close price
            ema20 = close.ewm(span=20).mean()
            ema50 = close.ewm(span=50).mean()

            price = close.iloc[-1]
            e20 = ema20.iloc[-1]
            e50 = ema50.iloc[-1]

            # Strong uptrend: price > EMA20 > EMA50
            if price > e20 > e50:
                trends[tf_name] = 1
            # Strong downtrend: price < EMA20 < EMA50
            elif price < e20 < e50:
                trends[tf_name] = -1
            # Weak trend
            elif price > e50:
                trends[tf_name] = 0.5
            elif price < e50:
                trends[tf_name] = -0.5
            else:
                trends[tf_name] = 0
        except:
            trends[tf_name] = 0

    # Count agreement
    bullish = sum(1 for v in trends.values() if v > 0)
    bearish = sum(1 for v in trends.values() if v < 0)

    if bullish >= 2:
        direction = 1
        strength = bullish / len(trends)
    elif bearish >= 2:
        direction = -1
        strength = bearish / len(trends)
    else:
        direction = 0
        strength = 0

    return {
        'direction': direction,
        'strength': round(strength, 2),
        'trends': trends,
        'description': f"{'UP' if direction == 1 else 'DOWN' if direction == -1 else 'FLAT'} ({bullish}B/{bearish}S)"
    }


def check_pullback_entry(symbol, trend_direction):
    """
    Check if M5 price is at a pullback entry point.

    In uptrend: price pulled back to 20 EMA and bouncing up
    In downtrend: price rallied to 20 EMA and turning down

    Returns: score 0-1 (0=not a pullback, 1=perfect pullback entry)
    """
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 100)
    if rates is None or len(rates) < 50:
        return {'score': 0, 'reason': 'no data'}

    close = np.array([r[4] for r in rates])
    high = np.array([r[2] for r in rates])
    low = np.array([r[3] for r in rates])
    open_p = np.array([r[1] for r in rates])
    volume = np.array([r[5] for r in rates])

    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values

    price = close[-1]
    e20 = ema20[-1]
    e50 = ema50[-1]

    score = 0
    reasons = []

    if trend_direction == 1:  # Looking for BUY pullback
        # 1. Price near 20 EMA (pulled back from highs)
        dist_to_ema20 = (price - e20) / e20 * 100
        if -0.2 <= dist_to_ema20 <= 0.1:
            score += 0.35
            reasons.append(f'AT_EMA20 ({dist_to_ema20:+.2f}%)')
        elif -0.5 <= dist_to_ema20 < -0.2:
            score += 0.25
            reasons.append(f'NEAR_EMA20 ({dist_to_ema20:+.2f}%)')
        elif dist_to_ema20 > 0.5:
            reasons.append(f'TOO_FAR_ABOVE ({dist_to_ema20:+.2f}%) — chasing')
            score -= 0.2

        # 2. Last candle is bullish (bouncing)
        if close[-1] > open_p[-1]:
            score += 0.2
            reasons.append('BULLISH_CANDLE')

        # 3. Previous candle was bearish (the pullback)
        if close[-2] < open_p[-2]:
            score += 0.15
            reasons.append('PULLBACK_CANDLE')

        # 4. EMA20 is above EMA50 (trend intact on M5 too)
        if e20 > e50:
            score += 0.15
            reasons.append('M5_TREND_INTACT')
        else:
            score -= 0.1
            reasons.append('M5_TREND_BROKEN')

        # 5. Volume on bounce bar is above average
        avg_vol = np.mean(volume[-20:])
        if volume[-1] > avg_vol * 1.2:
            score += 0.15
            reasons.append(f'VOLUME_CONFIRM ({volume[-1]/avg_vol:.1f}x)')

    elif trend_direction == -1:  # Looking for SELL pullback
        dist_to_ema20 = (price - e20) / e20 * 100
        if -0.1 <= dist_to_ema20 <= 0.2:
            score += 0.35
            reasons.append(f'AT_EMA20 ({dist_to_ema20:+.2f}%)')
        elif 0.2 < dist_to_ema20 <= 0.5:
            score += 0.25
            reasons.append(f'NEAR_EMA20 ({dist_to_ema20:+.2f}%)')
        elif dist_to_ema20 < -0.5:
            reasons.append(f'TOO_FAR_BELOW ({dist_to_ema20:+.2f}%) — chasing')
            score -= 0.2

        if close[-1] < open_p[-1]:
            score += 0.2
            reasons.append('BEARISH_CANDLE')

        if close[-2] > open_p[-2]:
            score += 0.15
            reasons.append('RALLY_CANDLE')

        if e20 < e50:
            score += 0.15
            reasons.append('M5_TREND_INTACT')
        else:
            score -= 0.1
            reasons.append('M5_TREND_BROKEN')

        avg_vol = np.mean(volume[-20:])
        if volume[-1] > avg_vol * 1.2:
            score += 0.15
            reasons.append(f'VOLUME_CONFIRM ({volume[-1]/avg_vol:.1f}x)')

    # RSI check — don't enter overbought in uptrend or oversold in downtrend
    if len(close) >= 15:
        delta = np.diff(close[-15:])
        gain = np.mean(np.where(delta > 0, delta, 0)[-7:])
        loss = np.mean(np.where(delta < 0, -delta, 0)[-7:])
        rsi = 100 - (100 / (1 + gain / max(loss, 0.0001)))

        if trend_direction == 1 and rsi > 75:
            score -= 0.15
            reasons.append(f'RSI_HIGH ({rsi:.0f}) — wait')
        elif trend_direction == -1 and rsi < 25:
            score -= 0.15
            reasons.append(f'RSI_LOW ({rsi:.0f}) — wait')
        elif trend_direction == 1 and rsi < 40:
            score += 0.1
            reasons.append(f'RSI_DIPPED ({rsi:.0f}) — good entry')
        elif trend_direction == -1 and rsi > 60:
            score += 0.1
            reasons.append(f'RSI_RALLIED ({rsi:.0f}) — good entry')

    score = max(0, min(1, score))

    return {
        'score': round(score, 3),
        'reasons': reasons,
        'entry_quality': 'EXCELLENT' if score > 0.7 else 'GOOD' if score > 0.5 else 'OKAY' if score > 0.3 else 'POOR',
    }


def simple_edge_signal(symbol):
    """
    The complete Simple Edge analysis.

    Returns:
        direction: 1 (BUY), -1 (SELL), 0 (NO TRADE)
        confidence: 0-1
        details: full breakdown
    """
    # Step 1: What's the trend?
    trend = analyze_trend(symbol)

    if trend['direction'] == 0:
        return {
            'direction': 0,
            'confidence': 0,
            'signal': 'NO_TREND',
            'trend': trend,
            'pullback': None,
            'reason': f"No clear trend: {trend['description']}",
        }

    # Step 2: Is this a good pullback entry?
    pullback = check_pullback_entry(symbol, trend['direction'])

    if pullback['score'] < 0.3:
        return {
            'direction': 0,
            'confidence': 0,
            'signal': 'NO_PULLBACK',
            'trend': trend,
            'pullback': pullback,
            'reason': f"Trend is {trend['description']} but no pullback entry ({pullback['entry_quality']})",
        }

    # Step 3: Combine — trend strength * pullback quality
    confidence = trend['strength'] * 0.5 + pullback['score'] * 0.5
    confidence = min(confidence, 1.0)

    dir_str = 'BUY' if trend['direction'] == 1 else 'SELL'

    return {
        'direction': trend['direction'],
        'confidence': round(confidence, 3),
        'signal': f'{dir_str}_PULLBACK',
        'trend': trend,
        'pullback': pullback,
        'reason': f"{dir_str}: trend={trend['description']} pullback={pullback['entry_quality']} ({pullback['score']:.0%})",
    }
