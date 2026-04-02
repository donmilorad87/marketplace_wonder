"""
Strategy Selector — ML predicts WHICH strategy to use
=======================================================
From YouTube: "Use ML to predict when to run each strategy"

Instead of predicting price, we predict:
- Which of our strategies would have been profitable in the current market?
- Train ML on historical market conditions → strategy outcomes
- Each strategy is backtested independently on recent data
- ML learns the patterns of WHEN each strategy wins

Strategies (each tested independently):
1. MEAN_REVERSION — buy oversold, sell overbought (RSI, BB, Stoch)
2. TREND_FOLLOW — ride the trend (MA crossover, Ichimoku, momentum)
3. BREAKOUT — trade range breaks (S/R levels, volume confirmation)
4. VWAP_FADE — fade moves away from VWAP (institutional mean)
5. SCALP_MOMENTUM — quick trades with strong short-term momentum
6. SMC_CYCLE — Smart Money: accumulation → manipulation → distribution
7. VOLATILITY_SQUEEZE — trade the breakout after low-vol compression

ML model learns: given current RSI, Hurst, ATR, hour, etc.,
which strategy has the highest probability of winning?
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# INDIVIDUAL STRATEGIES (each returns BUY=1, SELL=-1, or SKIP=0)
# ============================================================

def strategy_mean_reversion(feat):
    """Buy oversold, sell overbought"""
    rsi = feat.get('rsi14', 50)
    bb = feat.get('bb_pos', 0.5)
    stoch = feat.get('stoch_k', 50)

    if rsi < 30 and bb < 0.2 and stoch < 20:
        return 1  # strong oversold = BUY
    if rsi > 70 and bb > 0.8 and stoch > 80:
        return -1  # strong overbought = SELL
    if rsi < 35 and bb < 0.3:
        return 1  # moderate oversold
    if rsi > 65 and bb > 0.7:
        return -1  # moderate overbought
    return 0


def strategy_trend_follow(feat):
    """Follow the trend using MA alignment and momentum"""
    d20 = feat.get('d_sma20', 0)
    d50 = feat.get('d_sma50', 0)
    mom = feat.get('roc10', 0)
    ichi = feat.get('ichi_cloud', 0)

    bullish = (d20 > 0) + (d50 > 0) + (mom > 0.3) + (ichi > 0)
    bearish = (d20 < 0) + (d50 < 0) + (mom < -0.3) + (ichi < 0)

    if bullish >= 3:
        return 1
    if bearish >= 3:
        return -1
    return 0


def strategy_breakout(feat):
    """Trade breakouts from ranges"""
    range50 = feat.get('range50', 0.5)
    vol_spike = feat.get('vol_spike', 1.0)
    body = feat.get('body', 0)
    near_res = feat.get('near_res', 0)
    near_sup = feat.get('near_sup', 0)

    # Breakout above resistance with volume
    if range50 > 0.95 and vol_spike > 1.5 and body > 0.05:
        return 1  # bullish breakout
    # Breakdown below support with volume
    if range50 < 0.05 and vol_spike > 1.5 and body < -0.05:
        return -1  # bearish breakdown
    return 0


def strategy_vwap_fade(feat):
    """Fade moves away from VWAP"""
    vwap_dist = feat.get('vwap_dist', 0)

    if vwap_dist < -1.5:
        return 1  # far below VWAP = buy
    if vwap_dist > 1.5:
        return -1  # far above VWAP = sell
    return 0


def strategy_scalp_momentum(feat):
    """Quick momentum scalp"""
    roc3 = feat.get('roc3', 0)
    roc5 = feat.get('roc5', 0)
    vol_spike = feat.get('vol_spike', 1.0)
    macd_h = feat.get('macd_hist', 0)

    if roc3 > 0.3 and roc5 > 0.3 and vol_spike > 1.3 and macd_h > 0:
        return 1  # strong bullish momentum
    if roc3 < -0.3 and roc5 < -0.3 and vol_spike > 1.3 and macd_h < 0:
        return -1  # strong bearish momentum
    return 0


def strategy_volatility_squeeze(feat):
    """Trade breakout after volatility compression"""
    bb_width = feat.get('bb_width', 1.0)
    vol_regime = feat.get('vol_regime', 1.0)
    roc5 = feat.get('roc5', 0)

    # Squeeze: BB very tight + vol compressed
    if bb_width < 0.5 and vol_regime < 0.6:
        # Direction from recent movement
        if roc5 > 0.2:
            return 1  # squeezing, leaning bullish
        if roc5 < -0.2:
            return -1  # squeezing, leaning bearish
    return 0


ALL_STRATEGIES = {
    'mean_reversion': strategy_mean_reversion,
    'trend_follow': strategy_trend_follow,
    'breakout': strategy_breakout,
    'vwap_fade': strategy_vwap_fade,
    'scalp_momentum': strategy_scalp_momentum,
    'vol_squeeze': strategy_volatility_squeeze,
}


# ============================================================
# BACKTEST EACH STRATEGY INDEPENDENTLY
# ============================================================

def backtest_strategy(strategy_func, features_df, close_prices, tp_pct=0.002, sl_pct=0.003, lookforward=20):
    """
    Test a strategy on historical data.
    Returns win_rate and list of (features, signal, outcome) tuples.
    """
    results = []
    n = len(features_df)

    for i in range(200, n - lookforward):
        feat = features_df.iloc[i].to_dict()
        signal = strategy_func(feat)

        if signal == 0:
            continue  # strategy says skip

        entry = close_prices[i]
        future = close_prices[i+1:i+1+lookforward]

        if len(future) < lookforward:
            continue

        if signal == 1:  # BUY
            tp_hit = any(f >= entry * (1 + tp_pct) for f in future)
            sl_hit = any(f <= entry * (1 - sl_pct) for f in future)
        else:  # SELL
            tp_hit = any(f <= entry * (1 - tp_pct) for f in future)
            sl_hit = any(f >= entry * (1 + sl_pct) for f in future)

        won = tp_hit and (not sl_hit or (tp_hit and sl_hit))
        results.append({
            'features': feat,
            'signal': signal,
            'won': won,
            'index': i,
        })

    if not results:
        return 0, results

    win_rate = sum(1 for r in results if r['won']) / len(results)
    return win_rate, results


# ============================================================
# ML STRATEGY SELECTOR
# ============================================================

def build_strategy_features(feat):
    """Build feature vector for strategy selection ML model"""
    keys = ['rsi14', 'rsi7', 'bb_pos', 'bb_width', 'stoch_k',
            'atr_pct', 'atr_ratio', 'vol_spike', 'vol_regime',
            'd_sma20', 'd_sma50', 'roc5', 'roc10', 'roc20',
            'macd_hist', 'ichi_cloud', 'vwap_dist', 'hurst',
            'perm_entropy', 'ofi', 'range50', 'body', 'hour',
            'sar_trend', 'ma_slope']

    return np.array([feat.get(k, 0) for k in keys], dtype=np.float32)


def train_strategy_selector(features_df, close_prices):
    """
    Train ML to predict which strategy wins in current conditions.

    Labels: which strategy would have won? (0-5, or -1 for none)
    Features: current market conditions
    """
    # Backtest each strategy
    strategy_results = {}
    for name, func in ALL_STRATEGIES.items():
        wr, results = backtest_strategy(func, features_df, close_prices)
        strategy_results[name] = results
        print(f"  Strategy {name}: WR={wr:.1%} ({len(results)} signals)", flush=True)

    # Build training data: for each time point, which strategy would have won?
    strategy_names = list(ALL_STRATEGIES.keys())
    X = []
    y = []

    # For each bar where at least one strategy had a signal
    all_indices = set()
    for name, results in strategy_results.items():
        for r in results:
            all_indices.add(r['index'])

    for idx in sorted(all_indices):
        feat = features_df.iloc[idx].to_dict()
        x = build_strategy_features(feat)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # Which strategy won at this point?
        best_strategy = -1  # -1 = none won
        for i, name in enumerate(strategy_names):
            for r in strategy_results[name]:
                if r['index'] == idx and r['won']:
                    best_strategy = i
                    break
            if best_strategy >= 0:
                break

        X.append(x)
        y.append(best_strategy)

    if len(X) < 100:
        return None, None, strategy_names

    X = np.array(X)
    y = np.array(y)

    # Train/test split (chronological)
    split = int(len(X) * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        min_samples_leaf=10, random_state=42
    )
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))

    print(f"  Strategy Selector: accuracy={acc:.1%} on {len(X_te)} test samples", flush=True)

    return model, acc, strategy_names


def predict_best_strategy(model, strategy_names, feat):
    """
    Given current market conditions, which strategy should we use?
    Returns strategy name, confidence, and signal.
    """
    if model is None:
        return None, 0, 0

    x = build_strategy_features(feat)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)

    pred = model.predict(x)[0]
    proba = model.predict_proba(x)[0]

    if pred == -1 or pred >= len(strategy_names):
        return 'none', max(proba), 0

    best_name = strategy_names[pred]
    confidence = proba[list(model.classes_).index(pred)] if pred in model.classes_ else 0

    # Run the predicted best strategy to get the actual signal
    strategy_func = ALL_STRATEGIES.get(best_name)
    if strategy_func:
        signal = strategy_func(feat)
    else:
        signal = 0

    return best_name, confidence, signal


def get_strategy_score(df_m5, features_df, latest_feat):
    """
    Full strategy selection pipeline.
    Returns score, strategy name, and details.
    """
    close = df_m5['close'].values

    # Train the strategy selector
    print(f"[STRAT] Training strategy selector on {len(features_df)} bars...", flush=True)
    model, acc, strategy_names = train_strategy_selector(features_df, close)

    if model is None:
        return 0, 'none', {}

    # Predict best strategy for current conditions
    best_name, confidence, signal = predict_best_strategy(model, strategy_names, latest_feat)

    # Score: strategy confidence * signal direction
    score = signal * confidence * 0.5  # scale to reasonable range

    details = {
        'best_strategy': best_name,
        'confidence': confidence,
        'signal': signal,
        'selector_accuracy': acc,
        'strategies': strategy_names,
    }

    return score, best_name, details
