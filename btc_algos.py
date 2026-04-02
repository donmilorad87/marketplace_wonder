"""
BTC-Specific Trading Algorithms
=================================
Bitcoin has unique behaviors that general algos miss.
These run ONLY when scanning BTCUSD.

1. Round Number Psychology — $5K levels act as S/R
2. Weekend Drift — BTC dumps on weekends, recovers Monday
3. Large Move Reversion — 3%+ daily moves tend to snap back
4. Liquidation Cascade — Sharp moves = forced liquidations = reversal coming
5. Volatility Cluster — After extreme vol, next move is predictable
6. NY Session Correlation — BTC follows stocks during 13:30-21:00 UTC
7. Funding Rate Proxy — Sustained one-direction = overleveraged = reversal
8. Whale Accumulation — Low volume + tight range = accumulation before breakout
"""

import numpy as np
import pandas as pd
from datetime import datetime


def algo_round_number(price, close_series):
    """
    #BTC1: Round Number Psychology
    BTC respects $5K levels ($60K, $65K, $70K, $75K).
    Price near a round number = strong S/R.
    """
    # Find nearest $5K level
    nearest_5k = round(price / 5000) * 5000
    distance_pct = abs(price - nearest_5k) / price * 100

    # Near round number (within 1%)
    if distance_pct < 1.0:
        # Is it support or resistance?
        recent_avg = close_series[-20:].mean()
        if price > nearest_5k and recent_avg > nearest_5k:
            return 0.3  # bouncing off support = BUY
        elif price < nearest_5k and recent_avg < nearest_5k:
            return -0.3  # rejecting at resistance = SELL

    # Very close to round number (within 0.3%) — strong signal
    if distance_pct < 0.3:
        if price > nearest_5k:
            return 0.5  # just above = support holding
        else:
            return -0.5  # just below = resistance holding

    return 0


def algo_weekend_drift(hour, day_of_week, close_series):
    """
    #BTC2: Weekend Drift
    BTC tends to be weak Saturday-Sunday, especially Saturday morning UTC.
    Recovery typically starts Sunday evening.
    """
    if day_of_week == 5:  # Saturday
        if 0 <= hour <= 12:
            return -0.4  # Saturday morning dump zone
        return -0.2
    elif day_of_week == 6:  # Sunday
        if hour >= 18:
            return 0.3  # Sunday evening recovery
        return -0.1
    elif day_of_week == 0 and hour < 6:  # Monday early
        return 0.2  # Monday morning recovery
    return 0


def algo_large_move_reversion(df, lookback=24):
    """
    #BTC3: Large Move Reversion
    After BTC moves 3%+ in one direction over 24 bars (H1 equivalent),
    it tends to revert. The bigger the move, the stronger the reversion.
    """
    if len(df) < lookback + 1:
        return 0

    close = df['close'].values
    move_pct = (close[-1] - close[-lookback]) / close[-lookback] * 100

    if move_pct > 5:
        return -0.7  # huge pump = sell the top
    elif move_pct > 3:
        return -0.5  # big pump = likely pullback
    elif move_pct < -5:
        return 0.7  # huge dump = buy the dip
    elif move_pct < -3:
        return 0.5  # big dump = likely bounce
    elif move_pct > 2:
        return -0.2
    elif move_pct < -2:
        return 0.2
    return 0


def algo_liquidation_cascade(df, lookback=10):
    """
    #BTC4: Liquidation Cascade Detection
    Sudden sharp moves with high volume = forced liquidations.
    After cascade exhausts, price often reverses.
    """
    if len(df) < lookback + 20:
        return 0

    close = df['close'].values
    volume = df['tick_volume'].values

    # Check last N bars for sudden move
    recent_move = abs(close[-1] - close[-lookback]) / close[-lookback] * 100
    avg_move = np.mean([abs(close[i] - close[i-lookback]) / close[i-lookback] * 100
                        for i in range(-20, -lookback)])

    vol_recent = np.mean(volume[-lookback:])
    vol_avg = np.mean(volume[-60:-lookback]) if len(volume) > 60 else np.mean(volume)

    # Cascade: move > 3x normal AND volume > 2x normal
    if recent_move > avg_move * 3 and vol_recent > vol_avg * 2:
        direction = 1 if close[-1] > close[-lookback] else -1
        # Fade the cascade — reversal coming
        return -direction * 0.6

    return 0


def algo_volatility_cluster(df, lookback=50):
    """
    #BTC5: Volatility Clustering
    After extreme volatility, BTC enters a calmer period.
    Low vol after high vol = breakout imminent.
    Direction predicted by trend before the calm.
    """
    if len(df) < lookback + 20:
        return 0

    close = df['close'].values
    returns = np.diff(close) / close[:-1]

    recent_vol = np.std(returns[-20:])
    older_vol = np.std(returns[-lookback:-20])

    if older_vol == 0:
        return 0

    vol_ratio = recent_vol / older_vol

    # Volatility compression — breakout coming
    if vol_ratio < 0.4:
        # Predict direction from trend before compression
        pre_trend = close[-20] - close[-lookback]
        if pre_trend > 0:
            return 0.4  # was going up, likely breaks up
        elif pre_trend < 0:
            return -0.4  # was going down, likely breaks down

    # Extreme vol spike — reversion to calm
    if vol_ratio > 2.5:
        return -0.2  # too volatile, reduce confidence

    return 0


def algo_ny_session(hour, df):
    """
    #BTC6: NY Session Correlation
    During NY stock market hours (13:30-21:00 UTC), BTC tends to follow
    stock market momentum. Outside these hours, BTC is more mean-reverting.
    """
    if len(df) < 20:
        return 0

    close = df['close'].values
    roc = (close[-1] - close[-5]) / close[-5] * 100

    if 13 <= hour <= 21:
        # During NY: momentum works
        if roc > 0.3: return 0.3
        if roc < -0.3: return -0.3
    else:
        # Outside NY: mean reversion works
        if roc > 0.5: return -0.2  # overbought, fade
        if roc < -0.5: return 0.2  # oversold, fade

    return 0


def algo_funding_proxy(df, lookback=100):
    """
    #BTC7: Funding Rate Proxy
    If BTC has been going in one direction for too long,
    the market is likely overleveraged. Reversal is more probable.
    Uses consecutive candle direction as a proxy for funding pressure.
    """
    if len(df) < lookback:
        return 0

    close = df['close'].values
    opens = df['open'].values

    # Count recent bullish vs bearish candles
    recent = 50
    bulls = sum(1 for i in range(-recent, 0) if close[i] > opens[i])
    bears = recent - bulls

    ratio = bulls / recent

    if ratio > 0.7:
        return -0.5  # too many bulls = overleveraged long = dump coming
    elif ratio < 0.3:
        return 0.5  # too many bears = overleveraged short = squeeze coming
    elif ratio > 0.6:
        return -0.2
    elif ratio < 0.4:
        return 0.2

    return 0


def algo_whale_accumulation(df, lookback=50):
    """
    #BTC8: Whale Accumulation/Distribution
    Low volume + tight range = big players accumulating quietly.
    High volume + tight range = distribution (selling into demand).
    """
    if len(df) < lookback + 20:
        return 0

    close = df['close'].values
    volume = df['tick_volume'].values
    high = df['high'].values
    low = df['low'].values

    # Recent range
    recent_range = (high[-20:].max() - low[-20:].min()) / close[-1] * 100
    older_range = (high[-lookback:-20].max() - low[-lookback:-20].min()) / close[-30] * 100

    range_shrink = recent_range / (older_range + 0.01)

    vol_recent = np.mean(volume[-20:])
    vol_older = np.mean(volume[-lookback:-20])
    vol_ratio = vol_recent / (vol_older + 1)

    # Low vol + tight range = accumulation (bullish)
    if range_shrink < 0.3 and vol_ratio < 0.7:
        return 0.5  # quiet accumulation = breakout up likely

    # High vol + tight range = distribution (bearish)
    if range_shrink < 0.3 and vol_ratio > 1.5:
        return -0.4  # selling into demand = breakdown likely

    # Wide range + low vol = weak move, likely to fade
    if range_shrink > 1.5 and vol_ratio < 0.6:
        recent_dir = 1 if close[-1] > close[-20] else -1
        return -recent_dir * 0.3

    return 0


def compute_btc_score(df_m5, df_h1=None):
    """
    Compute combined BTC-specific score.
    Returns score (-1 to +1) and individual algo results.
    """
    if len(df_m5) < 100:
        return 0, {}

    close = df_m5['close'].values
    price = close[-1]
    now = df_m5.index[-1] if hasattr(df_m5.index[-1], 'hour') else datetime.utcnow()
    hour = now.hour if hasattr(now, 'hour') else 12
    dow = now.weekday() if hasattr(now, 'weekday') else 0

    # Run all BTC algos
    scores = {}
    scores['RoundNum'] = algo_round_number(price, close)
    scores['WeekendDrift'] = algo_weekend_drift(hour, dow, close)
    scores['LargeMove'] = algo_large_move_reversion(df_m5, lookback=60)
    scores['Liquidation'] = algo_liquidation_cascade(df_m5, lookback=10)
    scores['VolCluster'] = algo_volatility_cluster(df_m5, lookback=100)
    scores['NYSession'] = algo_ny_session(hour, df_m5)
    scores['FundingProxy'] = algo_funding_proxy(df_m5, lookback=100)
    scores['WhaleAccum'] = algo_whale_accumulation(df_m5, lookback=100)

    # Also check H1 for larger moves
    if df_h1 is not None and len(df_h1) > 50:
        scores['LargeMove_H1'] = algo_large_move_reversion(df_h1, lookback=24)

    # Weighted combination
    weights = {
        'RoundNum': 0.10,
        'WeekendDrift': 0.08,
        'LargeMove': 0.20,
        'Liquidation': 0.15,
        'VolCluster': 0.12,
        'NYSession': 0.10,
        'FundingProxy': 0.15,
        'WhaleAccum': 0.10,
        'LargeMove_H1': 0.10,
    }

    total = 0
    total_w = 0
    for name, score in scores.items():
        w = weights.get(name, 0.1)
        total += score * w
        total_w += w

    if total_w > 0:
        total /= total_w

    return np.clip(total, -1, 1), scores
