"""
Candle Predictor — ML-based next candle prediction
=====================================================
Predicts the next M1 candle color/direction using:
1. LSTM on OHLCV sequences (temporal patterns)
2. SVM on engineered candle features (pattern classification)
3. Pattern recognition (Doji, Hammer, Engulfing, Morning Star, etc.)

Combined prediction: 40% LSTM + 30% SVM + 30% Patterns
Returns probability of next candle being bullish/bearish.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# ============================================================
# CANDLE PATTERN RECOGNITION (rule-based, fast)
# ============================================================

def _body(o, c):
    return c - o

def _upper_wick(h, o, c):
    return h - max(o, c)

def _lower_wick(l, o, c):
    return min(o, c) - l

def _range(h, l):
    return h - l if h > l else 0.0001


def detect_patterns(df, lookback=20):
    """
    Detect candlestick patterns on the last N bars.
    Returns: dict of pattern scores (-1 bearish to +1 bullish)
    """
    if len(df) < lookback:
        return {'score': 0, 'patterns': []}

    o = df['open'].values[-lookback:]
    h = df['high'].values[-lookback:]
    l = df['low'].values[-lookback:]
    c = df['close'].values[-lookback:]
    v = df['tick_volume'].values[-lookback:] if 'tick_volume' in df else np.ones(lookback)

    patterns = []
    score = 0

    # Last candle stats
    body = _body(o[-1], c[-1])
    uwick = _upper_wick(h[-1], o[-1], c[-1])
    lwick = _lower_wick(l[-1], o[-1], c[-1])
    rng = _range(h[-1], l[-1])
    avg_rng = np.mean([_range(h[i], l[i]) for i in range(-10, 0)])

    # === SINGLE CANDLE PATTERNS ===

    # Doji (indecision — body < 10% of range)
    if rng > 0 and abs(body) / rng < 0.1:
        patterns.append('DOJI')
        # Doji after trend = reversal signal
        trend = c[-1] - c[-5] if len(c) >= 5 else 0
        if trend > 0:
            score -= 0.15  # bearish reversal after uptrend
        elif trend < 0:
            score += 0.15  # bullish reversal after downtrend

    # Hammer (bullish reversal — long lower wick, small body at top)
    if rng > 0 and lwick > body * 2 and uwick < abs(body) * 0.5 and body > 0:
        patterns.append('HAMMER')
        score += 0.25

    # Inverted Hammer (bullish — long upper wick, small body at bottom)
    if rng > 0 and uwick > abs(body) * 2 and lwick < abs(body) * 0.5 and body < 0:
        patterns.append('INVERTED_HAMMER')
        score += 0.15

    # Hanging Man (bearish — same as hammer but in uptrend)
    if rng > 0 and lwick > abs(body) * 2 and uwick < abs(body) * 0.5:
        trend = c[-1] - c[-5] if len(c) >= 5 else 0
        if trend > 0 and body < 0:
            patterns.append('HANGING_MAN')
            score -= 0.20

    # Shooting Star (bearish reversal)
    if rng > 0 and uwick > abs(body) * 2 and lwick < abs(body) * 0.3:
        trend = c[-1] - c[-5] if len(c) >= 5 else 0
        if trend > 0:
            patterns.append('SHOOTING_STAR')
            score -= 0.25

    # Marubozu (strong conviction — very small wicks)
    if rng > 0 and (uwick + lwick) / rng < 0.1:
        if body > 0:
            patterns.append('BULL_MARUBOZU')
            score += 0.30
        else:
            patterns.append('BEAR_MARUBOZU')
            score -= 0.30

    # === TWO CANDLE PATTERNS ===
    if len(c) >= 2:
        prev_body = _body(o[-2], c[-2])
        curr_body = body

        # Bullish Engulfing
        if prev_body < 0 and curr_body > 0 and abs(curr_body) > abs(prev_body) * 1.2:
            patterns.append('BULL_ENGULFING')
            score += 0.30

        # Bearish Engulfing
        if prev_body > 0 and curr_body < 0 and abs(curr_body) > abs(prev_body) * 1.2:
            patterns.append('BEAR_ENGULFING')
            score -= 0.30

        # Piercing Line (bullish)
        if prev_body < 0 and curr_body > 0 and o[-1] < l[-2] and c[-1] > (o[-2] + c[-2]) / 2:
            patterns.append('PIERCING_LINE')
            score += 0.20

        # Dark Cloud Cover (bearish)
        if prev_body > 0 and curr_body < 0 and o[-1] > h[-2] and c[-1] < (o[-2] + c[-2]) / 2:
            patterns.append('DARK_CLOUD')
            score -= 0.20

        # Tweezer Top (bearish)
        if abs(h[-1] - h[-2]) / avg_rng < 0.05 and prev_body > 0 and curr_body < 0:
            patterns.append('TWEEZER_TOP')
            score -= 0.15

        # Tweezer Bottom (bullish)
        if abs(l[-1] - l[-2]) / avg_rng < 0.05 and prev_body < 0 and curr_body > 0:
            patterns.append('TWEEZER_BOTTOM')
            score += 0.15

    # === THREE CANDLE PATTERNS ===
    if len(c) >= 3:
        b1 = _body(o[-3], c[-3])
        b2 = _body(o[-2], c[-2])
        b3 = body

        # Morning Star (bullish reversal)
        if b1 < 0 and abs(b2) < abs(b1) * 0.3 and b3 > 0 and c[-1] > (o[-3] + c[-3]) / 2:
            patterns.append('MORNING_STAR')
            score += 0.35

        # Evening Star (bearish reversal)
        if b1 > 0 and abs(b2) < abs(b1) * 0.3 and b3 < 0 and c[-1] < (o[-3] + c[-3]) / 2:
            patterns.append('EVENING_STAR')
            score -= 0.35

        # Three White Soldiers (strong bullish)
        if b1 > 0 and b2 > 0 and b3 > 0 and c[-1] > c[-2] > c[-3]:
            patterns.append('THREE_SOLDIERS')
            score += 0.30

        # Three Black Crows (strong bearish)
        if b1 < 0 and b2 < 0 and b3 < 0 and c[-1] < c[-2] < c[-3]:
            patterns.append('THREE_CROWS')
            score -= 0.30

        # Three Inside Up (bullish)
        if b1 < 0 and b2 > 0 and abs(b2) < abs(b1) and b3 > 0 and c[-1] > h[-3]:
            patterns.append('THREE_INSIDE_UP')
            score += 0.25

        # Three Inside Down (bearish)
        if b1 > 0 and b2 < 0 and abs(b2) < abs(b1) and b3 < 0 and c[-1] < l[-3]:
            patterns.append('THREE_INSIDE_DOWN')
            score -= 0.25

    # === VOLUME CONFIRMATION ===
    if len(v) >= 5:
        avg_vol = np.mean(v[-10:])
        if v[-1] > avg_vol * 1.5:
            if score > 0:
                score = min(1.0, score + 0.15)
                patterns.append('VOL_CONFIRM_BULL')
            elif score < 0:
                score = max(-1.0, score - 0.15)
                patterns.append('VOL_CONFIRM_BEAR')

    score = max(-1.0, min(1.0, score))
    return {'score': round(score, 3), 'patterns': patterns}


# ============================================================
# SVM CANDLE CLASSIFIER (feature-based)
# ============================================================

def svm_candle_predict(df, lookback=50):
    """
    SVM-style prediction using engineered features from last N candles.
    Returns probability of next candle being bullish (0-1).

    Uses a simplified approach: weighted feature voting instead of trained SVM
    (no pre-trained model needed, works immediately).
    """
    if len(df) < lookback:
        return {'bullish_prob': 0.5, 'features': {}}

    o = df['open'].values[-lookback:]
    h = df['high'].values[-lookback:]
    l = df['low'].values[-lookback:]
    c = df['close'].values[-lookback:]

    features = {}
    bull_votes = 0
    bear_votes = 0
    total_weight = 0

    # Feature 1: Last 3 candle bodies direction (weight 2)
    for i in [-1, -2, -3]:
        w = 2 if i == -1 else 1
        if c[i] > o[i]:
            bull_votes += w
        else:
            bear_votes += w
        total_weight += w
    features['recent_bodies'] = 'BULL' if bull_votes > bear_votes else 'BEAR'

    # Feature 2: Body size trend (increasing = continuation, weight 1.5)
    bodies = [abs(c[i] - o[i]) for i in range(-5, 0)]
    if len(bodies) >= 3:
        increasing = bodies[-1] > bodies[-2] > bodies[-3]
        last_bull = c[-1] > o[-1]
        if increasing and last_bull:
            bull_votes += 1.5
        elif increasing and not last_bull:
            bear_votes += 1.5
        total_weight += 1.5
        features['body_trend'] = 'INCREASING' if increasing else 'FLAT'

    # Feature 3: Wick ratio (long lower = bullish, long upper = bearish, weight 1)
    avg_upper = np.mean([_upper_wick(h[i], o[i], c[i]) for i in range(-5, 0)])
    avg_lower = np.mean([_lower_wick(l[i], o[i], c[i]) for i in range(-5, 0)])
    if avg_lower > avg_upper * 1.5:
        bull_votes += 1
        features['wick_ratio'] = 'LOWER_DOMINANT'
    elif avg_upper > avg_lower * 1.5:
        bear_votes += 1
        features['wick_ratio'] = 'UPPER_DOMINANT'
    else:
        features['wick_ratio'] = 'BALANCED'
    total_weight += 1

    # Feature 4: Close position within range (weight 1.5)
    rng = h[-1] - l[-1]
    if rng > 0:
        close_pos = (c[-1] - l[-1]) / rng  # 0=bottom, 1=top
        if close_pos > 0.7:
            bull_votes += 1.5
            features['close_position'] = f'TOP ({close_pos:.0%})'
        elif close_pos < 0.3:
            bear_votes += 1.5
            features['close_position'] = f'BOTTOM ({close_pos:.0%})'
        else:
            features['close_position'] = f'MID ({close_pos:.0%})'
        total_weight += 1.5

    # Feature 5: Higher highs / Lower lows (weight 2)
    hh = sum(1 for i in range(-4, 0) if h[i] > h[i-1])
    ll = sum(1 for i in range(-4, 0) if l[i] < l[i-1])
    if hh >= 3:
        bull_votes += 2
        features['hh_ll'] = f'HH({hh})'
    elif ll >= 3:
        bear_votes += 2
        features['hh_ll'] = f'LL({ll})'
    else:
        features['hh_ll'] = 'MIXED'
    total_weight += 2

    # Feature 6: Gap direction (weight 1)
    gap = o[-1] - c[-2]
    if gap > 0:
        bull_votes += 1
        features['gap'] = 'UP'
    elif gap < 0:
        bear_votes += 1
        features['gap'] = 'DOWN'
    else:
        features['gap'] = 'NONE'
    total_weight += 1

    # Feature 7: Consecutive same-color candles (weight 1.5)
    streak = 0
    last_dir = 1 if c[-1] > o[-1] else -1
    for i in range(-1, -10, -1):
        if (1 if c[i] > o[i] else -1) == last_dir:
            streak += 1
        else:
            break
    if streak >= 5:
        # Overextended — expect reversal
        if last_dir == 1:
            bear_votes += 1.5
        else:
            bull_votes += 1.5
        features['streak'] = f'{streak} OVEREXTENDED'
    elif streak >= 3:
        if last_dir == 1:
            bull_votes += 1
        else:
            bear_votes += 1
        features['streak'] = f'{streak} CONTINUING'
    total_weight += 1.5

    # Calculate probability
    bullish_prob = bull_votes / total_weight if total_weight > 0 else 0.5

    return {
        'bullish_prob': round(bullish_prob, 3),
        'bearish_prob': round(1 - bullish_prob, 3),
        'features': features,
    }


# ============================================================
# LSTM-STYLE SEQUENCE PREDICTION (lightweight, no training)
# ============================================================

def lstm_candle_predict(df, seq_len=20):
    """
    LSTM-style prediction using weighted sequence analysis.
    Analyzes the last N candles as a sequence, giving more weight to recent bars.

    Uses exponentially weighted moving statistics instead of actual LSTM
    (works immediately without pre-training).
    """
    if len(df) < seq_len + 5:
        return {'direction': 0, 'confidence': 0}

    c = df['close'].values[-(seq_len+5):]
    o = df['open'].values[-(seq_len+5):]
    h = df['high'].values[-(seq_len+5):]
    l = df['low'].values[-(seq_len+5):]

    # Exponential weights (recent bars count more)
    weights = np.exp(np.linspace(-2, 0, seq_len))
    weights /= weights.sum()

    # Weighted directional score
    directions = np.array([1 if c[i] > o[i] else -1 for i in range(-seq_len, 0)])
    weighted_dir = np.sum(directions * weights)

    # Weighted momentum (close-to-close changes)
    changes = np.diff(c[-seq_len-1:])
    if len(changes) >= seq_len:
        weighted_mom = np.sum(changes[-seq_len:] * weights)
    else:
        weighted_mom = 0

    # Weighted volatility (recent vs older)
    recent_vol = np.std(c[-5:])
    older_vol = np.std(c[-seq_len:-5])
    vol_expanding = recent_vol > older_vol * 1.2

    # Trend acceleration
    mom_recent = np.mean(np.diff(c[-5:]))
    mom_older = np.mean(np.diff(c[-10:-5]))
    accelerating = (mom_recent > 0 and mom_recent > mom_older) or (mom_recent < 0 and mom_recent < mom_older)

    # Combine signals
    score = weighted_dir * 0.4 + np.sign(weighted_mom) * 0.3
    if accelerating:
        score += np.sign(mom_recent) * 0.2
    if vol_expanding:
        score += np.sign(weighted_dir) * 0.1

    score = max(-1.0, min(1.0, score))
    direction = 1 if score > 0.1 else (-1 if score < -0.1 else 0)
    confidence = abs(score)

    return {
        'direction': direction,
        'confidence': round(confidence, 3),
        'score': round(score, 3),
        'weighted_dir': round(weighted_dir, 3),
        'accelerating': accelerating,
        'vol_expanding': vol_expanding,
    }


# ============================================================
# COMBINED PREDICTION
# ============================================================

def predict_next_candle(symbol, direction, n_bars=100):
    """
    Combine all candle prediction methods.
    direction: the proposed trade direction (1=BUY, -1=SELL)

    Returns:
        dict with combined score, agreement, recommendation
        Score > 0 = next candle likely in our direction
        Score < 0 = next candle likely against us
    """
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, n_bars)
    if rates is None or len(rates) < 50:
        return {'score': 0, 'recommendation': 'NO_DATA', 'methods': {}}

    df = pd.DataFrame(rates)

    # Method 1: Pattern Recognition (30%)
    patterns = detect_patterns(df)
    pattern_agrees = (patterns['score'] > 0 and direction == 1) or (patterns['score'] < 0 and direction == -1)
    pattern_component = abs(patterns['score']) if pattern_agrees else -abs(patterns['score'])

    # Method 2: SVM Features (30%)
    svm = svm_candle_predict(df)
    svm_dir = 1 if svm['bullish_prob'] > 0.55 else (-1 if svm['bullish_prob'] < 0.45 else 0)
    svm_agrees = svm_dir == direction
    svm_strength = abs(svm['bullish_prob'] - 0.5) * 2  # 0-1 scale
    svm_component = svm_strength if svm_agrees else -svm_strength

    # Method 3: LSTM Sequence (40%)
    lstm = lstm_candle_predict(df)
    lstm_agrees = lstm['direction'] == direction
    lstm_component = lstm['confidence'] if lstm_agrees else -lstm['confidence']

    # Combined: 40% LSTM + 30% SVM + 30% Patterns
    combined = lstm_component * 0.40 + svm_component * 0.30 + pattern_component * 0.30
    combined = max(-1.0, min(1.0, combined))

    # Count agreement
    methods_agree = sum([
        1 if pattern_agrees else 0,
        1 if svm_agrees else 0,
        1 if lstm_agrees else 0,
    ])

    if combined > 0.2 and methods_agree >= 2:
        rec = 'STRONG_AGREE'
    elif combined > 0:
        rec = 'WEAK_AGREE'
    elif combined > -0.2:
        rec = 'NEUTRAL'
    else:
        rec = 'DISAGREE'

    return {
        'score': round(combined, 3),
        'recommendation': rec,
        'agreement': f'{methods_agree}/3',
        'methods': {
            'patterns': {
                'score': patterns['score'],
                'found': patterns['patterns'][:5],
            },
            'svm': {
                'bullish': svm['bullish_prob'],
                'features': svm['features'],
            },
            'lstm': {
                'direction': 'BUY' if lstm['direction'] == 1 else 'SELL' if lstm['direction'] == -1 else 'WAIT',
                'confidence': lstm['confidence'],
                'accelerating': lstm['accelerating'],
            },
        },
    }
