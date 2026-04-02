"""
Temporal Convolutional Network (TCN) for Trading
==================================================
From: YouTube short on neural network stock trading

Architecture:
- 64-bar sliding window of 12 key features per bar
- Causal temporal convolutions (can't look into the future)
- Outputs next-bar probability (BUY/SELL/HOLD)
- Risk map: deadband + volatility scaling + exposure cap

Runs on GPU (DirectML/Radeon RX 590) via PyTorch.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    import torch_directml
    DEVICE = torch_directml.device()
except:
    DEVICE = torch.device('cpu')

WINDOW_SIZE = 64   # bars of history per sample
N_FEATURES = 12    # features per bar


class CausalConv1d(nn.Module):
    """Causal convolution — only looks at past, never future"""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=self.padding, dilation=dilation)

    def forward(self, x):
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]  # remove future padding
        return out


class TCNBlock(nn.Module):
    """Single TCN residual block with causal convolutions"""
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + residual  # skip connection
        return self.relu(out)


class TradingTCN(nn.Module):
    """
    Temporal Convolutional Network for next-bar prediction.
    Input: (batch, n_features, window_size) = (batch, 12, 64)
    Output: (batch, 3) probabilities for [SELL, HOLD, BUY]
    """
    def __init__(self, n_features=N_FEATURES, hidden=64, n_classes=3):
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, hidden, 1)  # project features to hidden dim

        # Stack of TCN blocks with increasing dilation (captures longer patterns)
        self.blocks = nn.Sequential(
            TCNBlock(hidden, kernel_size=3, dilation=1),   # looks at 3 bars
            TCNBlock(hidden, kernel_size=3, dilation=2),   # looks at 7 bars
            TCNBlock(hidden, kernel_size=3, dilation=4),   # looks at 15 bars
            TCNBlock(hidden, kernel_size=3, dilation=8),   # looks at 31 bars
            TCNBlock(hidden, kernel_size=3, dilation=16),  # looks at 63 bars (full window)
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)  # pool across time
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        # x: (batch, features, time)
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.global_pool(x).squeeze(-1)  # (batch, hidden)
        return self.classifier(x)


def prepare_tcn_features(df, window=WINDOW_SIZE):
    """
    Extract 12 key features per bar and create sliding windows.

    Features (per bar):
    0. Returns (pct change)
    1. RSI normalized (0-1)
    2. MACD histogram normalized
    3. BB position (0-1)
    4. Volume ratio (vs 20-bar avg)
    5. ATR normalized
    6. Stochastic K (0-1)
    7. Candle body ratio (-1 to 1)
    8. SMA20 distance normalized
    9. SMA50 distance normalized
    10. High-Low range normalized
    11. Hour of day normalized (0-1)
    """
    c = df['close'].values.astype(float)
    o = df['open'].values.astype(float)
    h = df['high'].values.astype(float)
    lo = df['low'].values.astype(float)
    vol = df['tick_volume'].values.astype(float)

    n = len(df)
    features = np.zeros((n, N_FEATURES))

    # 0. Returns
    features[1:, 0] = np.diff(c) / (c[:-1] + 1e-10)

    # 1. RSI (14) normalized
    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(14, min_periods=1).mean().values
    avg_loss = pd.Series(loss).rolling(14, min_periods=1).mean().values
    rs = avg_gain / (avg_loss + 1e-10)
    features[:, 1] = (100 - 100 / (1 + rs)) / 100  # 0 to 1

    # 2. MACD histogram normalized
    ema12 = pd.Series(c).ewm(span=12).mean().values
    ema26 = pd.Series(c).ewm(span=26).mean().values
    macd = ema12 - ema26
    signal = pd.Series(macd).ewm(span=9).mean().values
    hist = macd - signal
    hist_std = pd.Series(hist).rolling(50, min_periods=1).std().values
    features[:, 2] = hist / (hist_std + 1e-10)

    # 3. BB position (0 to 1)
    sma20 = pd.Series(c).rolling(20, min_periods=1).mean().values
    std20 = pd.Series(c).rolling(20, min_periods=1).std().values
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    features[:, 3] = (c - bb_lower) / (bb_upper - bb_lower + 1e-10)

    # 4. Volume ratio
    vol_avg = pd.Series(vol).rolling(20, min_periods=1).mean().values
    features[:, 4] = vol / (vol_avg + 1)

    # 5. ATR normalized
    tr = np.maximum(h - lo, np.maximum(abs(h - np.roll(c, 1)), abs(lo - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
    features[:, 5] = atr / (c + 1e-10)

    # 6. Stochastic K
    lo14 = pd.Series(lo).rolling(14, min_periods=1).min().values
    hi14 = pd.Series(h).rolling(14, min_periods=1).max().values
    features[:, 6] = (c - lo14) / (hi14 - lo14 + 1e-10)

    # 7. Candle body ratio
    features[:, 7] = (c - o) / (h - lo + 1e-10)

    # 8. SMA20 distance
    features[:, 8] = (c - sma20) / (c + 1e-10)

    # 9. SMA50 distance
    sma50 = pd.Series(c).rolling(50, min_periods=1).mean().values
    features[:, 9] = (c - sma50) / (c + 1e-10)

    # 10. Range normalized
    range_50 = pd.Series(h).rolling(50, min_periods=1).max().values - pd.Series(lo).rolling(50, min_periods=1).min().values
    features[:, 10] = (h - lo) / (range_50 + 1e-10)

    # 11. Hour normalized
    if hasattr(df.index, 'hour'):
        features[:, 11] = df.index.hour / 24.0
    else:
        features[:, 11] = 0.5

    # Replace NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # Create sliding windows: (n_samples, n_features, window_size)
    n_samples = n - window
    if n_samples <= 0:
        return None, None

    X = np.zeros((n_samples, N_FEATURES, window))
    for i in range(n_samples):
        X[i] = features[i:i+window].T  # transpose to (features, time)

    return X, features


def create_tcn_labels(close_prices, window=WINDOW_SIZE, threshold_pct=0.001):
    """
    Label: what happens after each window?
    0 = SELL (price drops > threshold)
    1 = HOLD (price stays flat)
    2 = BUY (price rises > threshold)
    """
    n = len(close_prices) - window
    if n <= 0:
        return None

    labels = np.ones(n, dtype=int)  # default HOLD
    for i in range(n - 1):
        current = close_prices[window + i]
        future = close_prices[window + i + 1] if (window + i + 1) < len(close_prices) else current
        pct = (future - current) / (current + 1e-10)

        if pct > threshold_pct:
            labels[i] = 2  # BUY
        elif pct < -threshold_pct:
            labels[i] = 0  # SELL

    return labels


def train_tcn(df, epochs=30, lr=0.001, batch_size=512):
    """Train TCN on historical data. Returns model + accuracy."""
    X, _ = prepare_tcn_features(df)
    if X is None or len(X) < 1000:
        return None, 0

    y = create_tcn_labels(df['close'].values)
    if y is None or len(y) != len(X):
        return None, 0

    # Chronological split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # To tensors
    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    y_tr = torch.LongTensor(y_train).to(DEVICE)
    X_te = torch.FloatTensor(X_test).to(DEVICE)
    y_te = torch.LongTensor(y_test)

    model = TradingTCN(N_FEATURES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Class weights for imbalanced data
    counts = np.bincount(y_train, minlength=3).astype(float)
    counts[counts == 0] = 1
    weights = 1.0 / counts
    weights = weights / weights.sum() * 3
    loss_fn = nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(DEVICE))

    dataset = torch.utils.data.TensorDataset(X_tr, y_tr)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        logits = model(X_te)
        preds = logits.argmax(dim=1).cpu().numpy()
        acc = (preds == y_te.numpy()).mean()

    return model, acc


def predict_tcn(model, df):
    """Get prediction from trained TCN on latest data."""
    if model is None:
        return 0, {}

    X, _ = prepare_tcn_features(df)
    if X is None or len(X) == 0:
        return 0, {}

    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(X[-1:]).to(DEVICE)
        logits = model(x)
        proba = torch.softmax(logits, dim=1).cpu().numpy()[0]

    # proba: [SELL, HOLD, BUY]
    sell_p = float(proba[0])
    hold_p = float(proba[1])
    buy_p = float(proba[2])

    # DEADBAND: if hold probability is highest, don't trade
    if hold_p > max(buy_p, sell_p):
        return 0, {'sell': sell_p, 'hold': hold_p, 'buy': buy_p, 'signal': 'HOLD'}

    # Score
    score = buy_p - sell_p  # positive = BUY, negative = SELL

    return score, {'sell': sell_p, 'hold': hold_p, 'buy': buy_p, 'signal': 'BUY' if score > 0 else 'SELL'}


def get_risk_scaled_volume(base_volume, forecast_volatility, avg_volatility):
    """
    Scale position size inversely with volatility.
    When market is more volatile, trade smaller.
    When calm, trade normal or slightly larger.
    """
    if avg_volatility == 0 or forecast_volatility == 0:
        return base_volume

    vol_ratio = forecast_volatility / avg_volatility

    if vol_ratio > 2.0:
        return base_volume * 0.25  # very volatile = quarter size
    elif vol_ratio > 1.5:
        return base_volume * 0.5   # volatile = half size
    elif vol_ratio < 0.5:
        return base_volume * 1.5   # very calm = 1.5x size (capped)
    elif vol_ratio < 0.75:
        return base_volume * 1.25  # calm = slightly larger
    else:
        return base_volume  # normal
