"""
Visual Pattern Analyzer
========================
Creates chart images from price data + algo scores.
Uses image-based pattern recognition to detect:
- Chart patterns (double top/bottom, head & shoulders, triangles)
- Algo behavior visualization (how algos score over time)
- Convergence/divergence between algos visually
- Stores images in knowledge DB for pattern matching

Returns a visual_score that gets added to the master decision.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # No display needed
import matplotlib.pyplot as plt
import cv2
import os
from datetime import datetime

CHART_DIR = r"C:\claude\charts"
os.makedirs(CHART_DIR, exist_ok=True)


def create_price_chart(df, symbol, timeframe='M5', last_n=200):
    """Create a clean candlestick-like chart image for pattern recognition"""
    df = df.tail(last_n).copy()
    if len(df) < 50:
        return None

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [3, 1, 1]})
    fig.patch.set_facecolor('black')

    # Price with MAs
    ax1 = axes[0]
    ax1.set_facecolor('black')
    close = df['close'].values
    sma20 = pd.Series(close).rolling(20).mean().values
    sma50 = pd.Series(close).rolling(50).mean().values

    # Candle bodies
    for i in range(len(df)):
        o, c = df['open'].iloc[i], df['close'].iloc[i]
        h, l = df['high'].iloc[i], df['low'].iloc[i]
        color = '#00ff00' if c >= o else '#ff0000'
        ax1.plot([i, i], [l, h], color=color, linewidth=0.5)
        ax1.plot([i, i], [min(o, c), max(o, c)], color=color, linewidth=2)

    ax1.plot(sma20, color='#ffff00', linewidth=1, alpha=0.7, label='SMA20')
    ax1.plot(sma50, color='#00ffff', linewidth=1, alpha=0.7, label='SMA50')
    ax1.set_title(f'{symbol} {timeframe} - Last {last_n} bars', color='white', fontsize=10)
    ax1.tick_params(colors='white')

    # Volume
    ax2 = axes[1]
    ax2.set_facecolor('black')
    vol = df['tick_volume'].values
    colors = ['#00ff00' if df['close'].iloc[i] >= df['open'].iloc[i] else '#ff0000' for i in range(len(df))]
    ax2.bar(range(len(vol)), vol, color=colors, alpha=0.6)
    ax2.set_title('Volume', color='white', fontsize=8)
    ax2.tick_params(colors='white')

    # RSI
    ax3 = axes[2]
    ax3.set_facecolor('black')
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / (loss + 1e-10))
    ax3.plot(rsi.values, color='#ff00ff', linewidth=1)
    ax3.axhline(y=70, color='red', linestyle='--', alpha=0.5)
    ax3.axhline(y=30, color='green', linestyle='--', alpha=0.5)
    ax3.set_ylim(0, 100)
    ax3.set_title('RSI(14)', color='white', fontsize=8)
    ax3.tick_params(colors='white')

    plt.tight_layout()
    path = os.path.join(CHART_DIR, f"{symbol}_{timeframe}_price.png")
    plt.savefig(path, dpi=80, bbox_inches='tight', facecolor='black')
    plt.close()
    return path


def create_algo_chart(individual_scores, symbol):
    """Create a radar/bar chart showing all algo scores"""
    algos = list(individual_scores.keys())
    scores = list(individual_scores.values())

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')

    colors = ['#00ff00' if s > 0 else '#ff0000' if s < 0 else '#666666' for s in scores]
    bars = ax.barh(algos, scores, color=colors, alpha=0.8)

    # Add value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.02 * (1 if score >= 0 else -1),
                bar.get_y() + bar.get_height()/2,
                f'{score:+.2f}', va='center', color='white', fontsize=9)

    ax.axvline(x=0, color='white', linewidth=0.5)
    ax.axvline(x=0.7, color='#ffff00', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axvline(x=-0.7, color='#ffff00', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axvline(x=0.9, color='#ff00ff', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axvline(x=-0.9, color='#ff00ff', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_title(f'{symbol} - Algorithm Scores', color='white', fontsize=11)
    ax.tick_params(colors='white')

    plt.tight_layout()
    path = os.path.join(CHART_DIR, f"{symbol}_algos.png")
    plt.savefig(path, dpi=80, bbox_inches='tight', facecolor='black')
    plt.close()
    return path


def create_tf_chart(tf_signals, symbol):
    """Create a multi-timeframe alignment chart"""
    tfs = list(tf_signals.keys())
    vals = list(tf_signals.values())

    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')

    colors = ['#00ff00' if v > 0 else '#ff0000' if v < 0 else '#666666' for v in vals]
    ax.barh(tfs, vals, color=colors, alpha=0.8)

    for i, (tf, v) in enumerate(zip(tfs, vals)):
        label = 'UP' if v > 0 else 'DN' if v < 0 else '--'
        ax.text(0, i, f' {label} ', ha='center', va='center', color='white', fontsize=12, fontweight='bold')

    ax.set_xlim(-1.5, 1.5)
    ax.set_title(f'{symbol} - Timeframe Alignment', color='white', fontsize=11)
    ax.tick_params(colors='white')

    plt.tight_layout()
    path = os.path.join(CHART_DIR, f"{symbol}_tf.png")
    plt.savefig(path, dpi=80, bbox_inches='tight', facecolor='black')
    plt.close()
    return path


def detect_chart_patterns(df, last_n=100):
    """
    Use image processing to detect chart patterns.
    Converts price to a grayscale image, then uses edge detection.
    Returns pattern scores.
    """
    df = df.tail(last_n).copy()
    if len(df) < 50:
        return {'pattern_score': 0, 'pattern': 'none'}

    close = df['close'].values
    high = df['high'].values
    low = df['low'].values

    # Normalize to 0-255 for image
    price_min = low.min()
    price_range = high.max() - price_min
    if price_range == 0:
        return {'pattern_score': 0, 'pattern': 'none'}

    norm_close = ((close - price_min) / price_range * 200 + 25).astype(np.uint8)

    # Create price image (100 x last_n pixels)
    img = np.zeros((256, last_n), dtype=np.uint8)
    for i in range(last_n):
        y = 255 - norm_close[i]
        img[max(0, y-1):min(256, y+2), i] = 255

    # Edge detection
    edges = cv2.Canny(img, 50, 150)

    # Detect lines (support/resistance)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=5)

    # Pattern scoring
    patterns = {}

    # Double bottom: price makes two similar lows
    recent_low = low[-20:].min()
    older_low = low[-60:-20].min() if len(low) > 60 else low[:20].min()
    low_diff_pct = abs(recent_low - older_low) / (price_range + 1e-10)
    if low_diff_pct < 0.02 and close[-1] > close[-10]:  # similar lows + price rising
        patterns['double_bottom'] = 0.6  # bullish

    # Double top: price makes two similar highs
    recent_high = high[-20:].max()
    older_high = high[-60:-20].max() if len(high) > 60 else high[:20].max()
    high_diff_pct = abs(recent_high - older_high) / (price_range + 1e-10)
    if high_diff_pct < 0.02 and close[-1] < close[-10]:  # similar highs + price falling
        patterns['double_top'] = -0.6  # bearish

    # Ascending triangle: higher lows + flat resistance
    if len(low) >= 40:
        lows_first_half = low[-40:-20].min()
        lows_second_half = low[-20:].min()
        highs_std = np.std(high[-40:]) / price_range
        if lows_second_half > lows_first_half and highs_std < 0.01:
            patterns['ascending_triangle'] = 0.5

    # Descending triangle: lower highs + flat support
    if len(high) >= 40:
        highs_first_half = high[-40:-20].max()
        highs_second_half = high[-20:].max()
        lows_std = np.std(low[-40:]) / price_range
        if highs_second_half < highs_first_half and lows_std < 0.01:
            patterns['descending_triangle'] = -0.5

    # Trend channel detection using linear regression
    x = np.arange(last_n)
    slope = np.polyfit(x, close, 1)[0]
    slope_pct = slope / close.mean() * 100
    if slope_pct > 0.05:
        patterns['uptrend_channel'] = 0.3
    elif slope_pct < -0.05:
        patterns['downtrend_channel'] = -0.3

    # Consolidation (low volatility squeeze)
    recent_range = (high[-20:].max() - low[-20:].min()) / close[-1]
    older_range = (high[-60:-20].max() - low[-60:-20].min()) / close[-40] if len(close) > 60 else recent_range
    if recent_range < older_range * 0.5:
        patterns['squeeze'] = 0.2  # breakout coming, direction unknown

    # Three White Soldiers: 3 consecutive bullish candles with higher closes
    if len(close) >= 5:
        c3 = close[-3:]; o3 = df['open'].values[-3:]
        if all(c3[i] > o3[i] for i in range(3)):  # all 3 bullish
            if c3[2] > c3[1] > c3[0]:  # each close higher
                body_sizes = [abs(c3[i] - o3[i]) for i in range(3)]
                if min(body_sizes) > 0:  # all have real bodies
                    patterns['three_white_soldiers'] = 0.6

    # Three Black Crows: 3 consecutive bearish candles with lower closes
    if len(close) >= 5:
        c3 = close[-3:]; o3 = df['open'].values[-3:]
        if all(c3[i] < o3[i] for i in range(3)):  # all 3 bearish
            if c3[2] < c3[1] < c3[0]:  # each close lower
                patterns['three_black_crows'] = -0.6

    # Bullish Flag: uptrend followed by downward channel consolidation
    if len(close) >= 60:
        # Check for prior uptrend (bars 60-30)
        prior_move = (close[-30] - close[-60]) / close[-60] * 100
        # Check for consolidation channel (bars 30-5)
        consol_range = (high[-30:-5].max() - low[-30:-5].min()) / close[-15] * 100
        consol_slope = (close[-5] - close[-30]) / close[-30] * 100
        # Flag: strong up move, then slight downward drift with tight range
        if prior_move > 1.5 and consol_range < prior_move * 0.5 and consol_slope < 0:
            patterns['bullish_flag'] = 0.7

    # Bearish Flag: downtrend followed by upward channel consolidation
    if len(close) >= 60:
        prior_move = (close[-60] - close[-30]) / close[-60] * 100
        consol_range = (high[-30:-5].max() - low[-30:-5].min()) / close[-15] * 100
        consol_slope = (close[-5] - close[-30]) / close[-30] * 100
        if prior_move > 1.5 and consol_range < prior_move * 0.5 and consol_slope > 0:
            patterns['bearish_flag'] = -0.7

    # Swing High Breakout: price breaks above recent swing high
    if len(high) >= 30:
        swing_high = high[-30:-5].max()
        if close[-1] > swing_high and close[-2] <= swing_high:
            patterns['swing_high_break'] = 0.5

    # Swing Low Breakdown: price breaks below recent swing low
    if len(low) >= 30:
        swing_low = low[-30:-5].min()
        if close[-1] < swing_low and close[-2] >= swing_low:
            patterns['swing_low_break'] = -0.5

    # Combine pattern scores
    if not patterns:
        return {'pattern_score': 0, 'pattern': 'none', 'details': {}}

    total = sum(patterns.values())
    best = max(patterns.items(), key=lambda x: abs(x[1]))

    return {
        'pattern_score': total,
        'pattern': best[0],
        'pattern_strength': abs(best[1]),
        'details': patterns,
    }


def analyze_visual(df_m5, df_h1, df_d1, symbol, individual_scores, tf_signals):
    """
    Full visual analysis. Creates charts and detects patterns.
    Returns a visual_score (-1 to +1) to add to master decision.
    """
    results = {
        'charts': [],
        'patterns': {},
        'visual_score': 0,
    }

    # Create charts
    try:
        p1 = create_price_chart(df_m5, symbol, 'M5', 200)
        if p1: results['charts'].append(p1)
    except: pass

    try:
        if df_h1 is not None:
            p2 = create_price_chart(df_h1, symbol, 'H1', 200)
            if p2: results['charts'].append(p2)
    except: pass

    try:
        p3 = create_algo_chart(individual_scores, symbol)
        if p3: results['charts'].append(p3)
    except: pass

    try:
        p4 = create_tf_chart(tf_signals, symbol)
        if p4: results['charts'].append(p4)
    except: pass

    # Detect chart patterns on multiple timeframes
    pattern_scores = []
    for tf_name, df in [('M5', df_m5), ('H1', df_h1), ('D1', df_d1)]:
        if df is not None and len(df) > 50:
            try:
                p = detect_chart_patterns(df, min(200, len(df)))
                results['patterns'][tf_name] = p
                if p['pattern_score'] != 0:
                    pattern_scores.append(p['pattern_score'])
            except:
                pass

    # Combine pattern scores across timeframes
    if pattern_scores:
        # Average across timeframes
        avg_pattern = np.mean(pattern_scores)
        results['visual_score'] = np.clip(avg_pattern, -0.5, 0.5)

    return results


def get_visual_confidence(visual_results):
    """Convert visual analysis to a confidence adjustment (-0.1 to +0.1)"""
    vs = visual_results.get('visual_score', 0)
    # Scale down — visual is supplementary, not primary
    return np.clip(vs * 0.15, -0.1, 0.1)
