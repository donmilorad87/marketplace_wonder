"""
Neural Brain — Self-Learning Trading Neural Network
=====================================================
Two neural networks that learn and improve every day:

1. PRICE PREDICTOR — predicts next-bar price direction + magnitude
2. STRATEGY PREDICTOR — predicts which strategy will win

Both networks:
- Save weights to disk after each training cycle
- Load previous weights on startup (incremental learning)
- Track their own accuracy history
- Retrain daily with new data (expanding window)
- Get smarter over time as knowledge DB grows

Runs on GPU (DirectML/RX 590) when available, CPU fallback.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
import json
import time
from datetime import datetime, timedelta
import sqlite3

try:
    import torch_directml
    DEVICE = torch_directml.device()
except:
    DEVICE = torch.device('cpu')

MODELS_DIR = r"C:\claude\models"
DB_PATH = r"C:\claude\knowledge.db"
os.makedirs(MODELS_DIR, exist_ok=True)


# ============================================================
# PRICE PREDICTION NETWORK
# ============================================================

class PricePredictor(nn.Module):
    """
    Predicts next-bar price movement.
    Input: last 32 bars of 20 features each
    Output: [probability_down, probability_flat, probability_up]
    """
    def __init__(self, n_features=20, seq_len=32, hidden=64):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features

        # Lighter Transformer (2 layers, 2 heads — fast but effective)
        self.input_proj = nn.Linear(n_features, hidden)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden, nhead=2, dim_feedforward=hidden*2,
                dropout=0.2, batch_first=True
            ) for _ in range(2)
        ])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, 48),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 3),  # [down, flat, up]
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x[:, -1, :])  # take last timestep
        return self.head(x)


class StrategyPredictor(nn.Module):
    """
    Predicts which strategy will be profitable.
    Input: current market state (30 features)
    Output: [mean_rev, trend, breakout, vwap, scalp, squeeze, none]
    """
    def __init__(self, n_features=30, n_strategies=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_strategies),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_price_features(df, lookback=32):
    """Extract 20 features per bar for price prediction"""
    c = df['close'].values.astype(float)
    o = df['open'].values.astype(float)
    h = df['high'].values.astype(float)
    lo = df['low'].values.astype(float)
    vol = df['tick_volume'].values.astype(float)
    n = len(df)

    feat = np.zeros((n, 20))

    # Normalized returns
    feat[1:, 0] = np.diff(c) / (c[:-1] + 1e-10)

    # RSI normalized
    delta = np.diff(c, prepend=c[0])
    gain = pd.Series(np.where(delta > 0, delta, 0)).rolling(14, min_periods=1).mean().values
    loss_v = pd.Series(np.where(delta < 0, -delta, 0)).rolling(14, min_periods=1).mean().values
    feat[:, 1] = (100 - 100 / (1 + gain / (loss_v + 1e-10))) / 100

    # MACD histogram normalized
    ema12 = pd.Series(c).ewm(span=12).mean().values
    ema26 = pd.Series(c).ewm(span=26).mean().values
    macd_h = ema12 - ema26 - pd.Series(ema12 - ema26).ewm(span=9).mean().values
    feat[:, 2] = macd_h / (pd.Series(np.abs(macd_h)).rolling(50, min_periods=1).mean().values + 1e-10)

    # BB position
    sma20 = pd.Series(c).rolling(20, min_periods=1).mean().values
    std20 = pd.Series(c).rolling(20, min_periods=1).std().values
    feat[:, 3] = (c - (sma20 - 2*std20)) / (4*std20 + 1e-10)

    # Volume ratio
    feat[:, 4] = vol / (pd.Series(vol).rolling(20, min_periods=1).mean().values + 1)

    # ATR normalized
    tr = np.maximum(h - lo, np.maximum(abs(h - np.roll(c, 1)), abs(lo - np.roll(c, 1))))
    feat[:, 5] = pd.Series(tr).rolling(14, min_periods=1).mean().values / (c + 1e-10)

    # Stochastic
    lo14 = pd.Series(lo).rolling(14, min_periods=1).min().values
    hi14 = pd.Series(h).rolling(14, min_periods=1).max().values
    feat[:, 6] = (c - lo14) / (hi14 - lo14 + 1e-10)

    # Body ratio
    feat[:, 7] = (c - o) / (h - lo + 1e-10)

    # SMA distances
    feat[:, 8] = (c - sma20) / (c + 1e-10)
    sma50 = pd.Series(c).rolling(50, min_periods=1).mean().values
    feat[:, 9] = (c - sma50) / (c + 1e-10)

    # ROC various periods
    for j, p in enumerate([3, 5, 10, 20]):
        feat[p:, 10+j] = (c[p:] - c[:-p]) / (c[:-p] + 1e-10)

    # Range position
    rhi = pd.Series(h).rolling(50, min_periods=1).max().values
    rlo = pd.Series(lo).rolling(50, min_periods=1).min().values
    feat[:, 14] = (c - rlo) / (rhi - rlo + 1e-10)

    # Hour normalized
    if hasattr(df.index, 'hour'):
        feat[:, 15] = df.index.hour / 24.0

    # Candle direction streak
    dirs = np.where(c > o, 1, -1)
    streak = np.zeros(n)
    for i in range(1, n):
        if dirs[i] == dirs[i-1]:
            streak[i] = streak[i-1] + dirs[i]
        else:
            streak[i] = dirs[i]
    feat[:, 16] = streak / 10  # normalize

    # VWAP distance proxy
    cumvol = np.cumsum(vol)
    cumtp = np.cumsum(c * vol)
    vwap = cumtp / (cumvol + 1e-10)
    feat[:, 17] = (c - vwap) / (pd.Series(c).rolling(20, min_periods=1).std().values + 1e-10)

    # Volatility regime
    vol_short = pd.Series(c).rolling(5, min_periods=1).std().values
    vol_long = pd.Series(c).rolling(50, min_periods=1).std().values
    feat[:, 18] = vol_short / (vol_long + 1e-10)

    # MA slope
    ma20_slope = np.diff(sma20, prepend=sma20[0])
    feat[:, 19] = ma20_slope / (c + 1e-10) * 100

    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def create_sequences(features, close_prices, seq_len=32, threshold_pct=0.001):
    """Create sliding window sequences for price prediction"""
    n = len(features)
    X = []
    y = []

    for i in range(seq_len, n - 1):
        X.append(features[i-seq_len:i])

        # Label: next bar direction
        pct_change = (close_prices[i+1] - close_prices[i]) / close_prices[i]
        if pct_change > threshold_pct:
            y.append(2)  # UP
        elif pct_change < -threshold_pct:
            y.append(0)  # DOWN
        else:
            y.append(1)  # FLAT

    return np.array(X), np.array(y)


# ============================================================
# TRAINING & SAVING
# ============================================================

def save_model(model, name):
    """Save model weights to disk"""
    path = os.path.join(MODELS_DIR, f"{name}.pt")
    torch.save(model.state_dict(), path)
    # Save training metadata
    meta_path = os.path.join(MODELS_DIR, f"{name}_meta.json")
    with open(meta_path, 'w') as f:
        json.dump({
            'timestamp': datetime.utcnow().isoformat(),
            'epoch': time.time(),
        }, f)


def load_model(model, name):
    """Load model weights from disk if they exist"""
    path = os.path.join(MODELS_DIR, f"{name}.pt")
    if os.path.exists(path):
        try:
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            return True
        except:
            return False
    return False


def should_retrain(name, hours=24):
    """Check if model needs retraining (older than N hours)"""
    meta_path = os.path.join(MODELS_DIR, f"{name}_meta.json")
    if not os.path.exists(meta_path):
        return True
    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        age = time.time() - meta.get('epoch', 0)
        return age > hours * 3600
    except:
        return True


def record_prediction(db_path, model_name, symbol, prediction, actual=None, confidence=0):
    """Record predictions for accuracy tracking"""
    db = sqlite3.connect(db_path)
    db.execute("""
        CREATE TABLE IF NOT EXISTS neural_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, model_name TEXT, symbol TEXT,
            prediction INTEGER, actual INTEGER, confidence REAL,
            correct INTEGER
        )
    """)
    correct = 1 if actual is not None and prediction == actual else (0 if actual is not None else None)
    db.execute("""
        INSERT INTO neural_predictions (timestamp, model_name, symbol, prediction, actual, confidence, correct)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (datetime.utcnow().isoformat(), model_name, symbol, int(prediction), actual, confidence, correct))
    db.commit()
    db.close()


def get_model_accuracy(db_path, model_name, last_n=100):
    """Get recent accuracy of a model"""
    db = sqlite3.connect(db_path)
    try:
        row = db.execute("""
            SELECT AVG(correct), COUNT(*)
            FROM (SELECT correct FROM neural_predictions
                  WHERE model_name = ? AND correct IS NOT NULL
                  ORDER BY timestamp DESC LIMIT ?)
        """, (model_name, last_n)).fetchone()
        db.close()
        if row and row[1] > 0:
            return row[0], row[1]
    except:
        db.close()
    return 0.5, 0


# ============================================================
# MAIN INTERFACE
# ============================================================

def train_price_predictor(df, symbol, force=False):
    """
    Train or load the price prediction neural network.
    Saves weights daily. Loads previous weights for incremental learning.
    """
    model_name = f"price_{symbol}"

    model = PricePredictor(n_features=20, seq_len=32, hidden=64).to(DEVICE)

    # Load previous weights if they exist (incremental learning)
    loaded = load_model(model, model_name)

    # Check if retraining needed (every 24h or if no previous weights)
    if not force and loaded and not should_retrain(model_name, hours=24):
        print(f"[BRAIN] {symbol} price model loaded (cached, <24h old)", flush=True)
        return model, -1  # -1 = cached, no fresh accuracy

    # Extract features and create training data
    features = extract_price_features(df)
    close = df['close'].values
    X, y = create_sequences(features, close, seq_len=32)

    # Limit training data to last 10K sequences (newer = more relevant)
    if len(X) > 10000:
        X = X[-10000:]
        y = y[-10000:]

    if len(X) < 500:
        return model if loaded else None, 0

    # Split
    split = int(len(X) * 0.85)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.LongTensor(y_tr).to(DEVICE)
    X_te_t = torch.FloatTensor(X_te).to(DEVICE)
    y_te_t = y_te  # keep on CPU for accuracy calc

    # Class weights
    counts = np.bincount(y_tr, minlength=3).astype(float)
    counts[counts == 0] = 1
    weights = 1.0 / counts
    weights = weights / weights.sum() * 3
    loss_fn = nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(DEVICE))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    batch_size = 1024
    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Train
    model.train()
    epochs = 8 if loaded else 15  # fast training
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        preds = logits.argmax(dim=1).cpu().numpy()
        acc = (preds == y_te_t).mean()

    # Save weights
    save_model(model, model_name)
    action = "fine-tuned" if loaded else "trained fresh"
    print(f"[BRAIN] {symbol} price model {action}: acc={acc:.1%} ({len(X_tr)} train, {len(X_te)} test)", flush=True)

    return model, acc


def predict_price(model, df, symbol):
    """Predict next bar direction using the price model"""
    if model is None:
        return 0, {}

    features = extract_price_features(df)
    if len(features) < 32:
        return 0, {}

    x = features[-32:]  # last 32 bars
    x_t = torch.FloatTensor(x).unsqueeze(0).to(DEVICE)  # (1, 32, 20)

    model.eval()
    with torch.no_grad():
        logits = model(x_t)
        proba = torch.softmax(logits, dim=1).cpu().numpy()[0]

    # proba: [DOWN, FLAT, UP]
    down_p, flat_p, up_p = float(proba[0]), float(proba[1]), float(proba[2])

    # Score
    score = up_p - down_p  # positive = bullish, negative = bearish

    # Record prediction
    pred_class = int(np.argmax(proba))
    try:
        record_prediction(DB_PATH, f"price_{symbol}", symbol, pred_class, confidence=max(proba))
    except:
        pass

    details = {
        'down': down_p, 'flat': flat_p, 'up': up_p,
        'direction': 'UP' if score > 0.05 else ('DOWN' if score < -0.05 else 'FLAT'),
        'confidence': max(proba),
    }

    return score, details


def get_brain_score(df_m5, symbol):
    """
    Full neural brain analysis.
    Returns combined score from price prediction.
    """
    # Train or load price model
    price_model, price_acc = train_price_predictor(df_m5, symbol)

    # Predict
    price_score, price_details = predict_price(price_model, df_m5, symbol)

    # Check historical accuracy of this model
    hist_acc, hist_n = get_model_accuracy(DB_PATH, f"price_{symbol}", last_n=100)

    details = {
        'price': price_details,
        'train_acc': price_acc,
        'hist_acc': hist_acc,
        'hist_n': hist_n,
    }

    # Scale score by historical accuracy (better models get more weight)
    if hist_n > 20 and hist_acc > 0.55:
        score = price_score * 1.2  # boost proven models
    elif hist_n > 20 and hist_acc < 0.45:
        score = price_score * 0.5  # reduce unreliable models
    else:
        score = price_score

    return np.clip(score, -1, 1), details
