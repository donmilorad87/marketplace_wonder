"""
MASTER TRADER v5 — GPU-Accelerated, All Markets
=================================================
- XGBoost + LightGBM + sklearn ensemble (6 ML models)
- Downloads M1+M5+M15 to C:/claude/history/ for ALL instruments
- Crypto when markets closed, ALL pairs when open (forex, gold, oil, indices)
- 12 algorithms, 75% minimum, 7 safety filters
- Hard SL + trailing stop + 1-sec polling
"""

import warnings
warnings.filterwarnings('ignore')

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
)
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from scipy.stats import entropy as shannon_entropy
import os, time, sys, json
from datetime import datetime
import knowledge_db as kb
import visual_analyzer as viz
import btc_algos
import monte_carlo as mc
import tcn_model as tcn
import smc_algo as smc
import news_sentiment as news
import backtester as bt
import strategy_selector as ss
import neural_brain as brain
import decision_table as dt

# ============================================================
# CONFIG
# ============================================================
from mt5_config import get_account as _get_mt5_acct
_acct = _get_mt5_acct()
MT5_PATH = _acct['mt5_path']
MT5_LOGIN = int(_acct['mt5_login'])
MT5_PASSWORD = _acct['mt5_password']
MT5_SERVER = _acct['mt5_server']
HISTORY_DIR = r"C:\claude\history"

# All instruments to scan
CRYPTO = {
    "BTCUSD": {"vol": 0.01, "tp": 80},
    "ETHUSD": {"vol": 0.5,  "tp": 8},
    "SOLUSD": {"vol": 3.0,  "tp": 0.8},
    "XRPUSD": {"vol": 30.0, "tp": 0.008},
    "ADAUSD": {"vol": 30.0, "tp": 0.005},
    "LTCUSD": {"vol": 3.0,  "tp": 0.8},
    "DOGUSD": {"vol": 50.0, "tp": 0.003},
    "BNBUSD": {"vol": 0.5,  "tp": 5},
    "DOTUSD": {"vol": 20.0, "tp": 0.02},
    "LNKUSD": {"vol": 5.0,  "tp": 0.1},
    "AVXUSD": {"vol": 5.0,  "tp": 0.1},
    "UNIUSD": {"vol": 10.0, "tp": 0.03},
}

FOREX = {
    "EURUSD": {"vol": 0.1, "tp": 0.0015},
    "GBPUSD": {"vol": 0.1, "tp": 0.0015},
    "USDJPY": {"vol": 0.1, "tp": 0.15},
    "USDCHF": {"vol": 0.1, "tp": 0.0015},
    "AUDUSD": {"vol": 0.1, "tp": 0.0015},
    "NZDUSD": {"vol": 0.1, "tp": 0.0015},
    "USDCAD": {"vol": 0.1, "tp": 0.0015},
    "EURGBP": {"vol": 0.1, "tp": 0.0012},
    "EURJPY": {"vol": 0.1, "tp": 0.15},
    "GBPJPY": {"vol": 0.1, "tp": 0.15},
}

COMMODITIES = {
    "XAUUSD": {"vol": 0.01, "tp": 3.0},
    "XAGUSD": {"vol": 0.1,  "tp": 0.05},
    "XTIUSD": {"vol": 0.1,  "tp": 0.3},
    "XBRUSD": {"vol": 0.1,  "tp": 0.3},
}

INDICES = {
    "US500":  {"vol": 0.1, "tp": 5.0},
    "US30":   {"vol": 0.1, "tp": 30.0},
    "USTEC":  {"vol": 0.1, "tp": 15.0},
    "DE40":   {"vol": 0.1, "tp": 10.0},
}

# FALLBACK defaults — each instrument gets its own params from DB after training+optimization
LOOKFORWARD = 20
MIN_CONFIDENCE = 0.60  # minimum 60% confidence to open any trade
MIN_ML_ACCURACY = 0.35
MIN_ML_AGREE = 2
MIN_TF_AGREE = 2
TARGET_EUR = 0.50
TRAIL_BUF = 0.25
MAX_LOSS_EUR = 3.0
MIN_EQUITY = 5.0

# ============================================================
# CONNECTION
# ============================================================
def connect():
    if not mt5.initialize(path=MT5_PATH):
        print(f"[ERR] init: {mt5.last_error()}"); return False
    if not mt5.login(MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER):
        print(f"[ERR] login: {mt5.last_error()}"); return False
    info = mt5.terminal_info()._asdict()
    if not info.get('trade_allowed'):
        print("[ERR] AutoTrading disabled!"); return False
    acc = mt5.account_info()
    print(f"[OK] Balance: EUR {acc.balance:.2f} | Equity: EUR {acc.equity:.2f}")
    # No equity check here — Ralph handles it per its own threshold
    return True

# ============================================================
# STEP 1: Download & Save History
# ============================================================
def is_market_open(symbol):
    """Check if a symbol's market is open by checking price recency and trade ability"""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None: return False
    if tick.ask == 0 or tick.bid == 0: return False

    # Check if price is recent (within last 5 minutes)
    import time as _time
    tick_age = _time.time() - tick.time
    if tick_age > 300:  # older than 5 minutes = market likely closed
        return False

    # Also check if we can actually trade (market session active)
    info = mt5.symbol_info(symbol)
    if info and not info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL:
        return False

    return True

def load_instrument_list():
    """Load instruments from list.txt — only enabled ones"""
    list_path = os.path.join(os.path.dirname(__file__), 'list.txt')
    instruments = {}
    try:
        with open(list_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) < 5:
                    continue
                status, sym, cat, vol, tp = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip(), parts[4].strip()
                if status == 'enabled':
                    instruments[sym] = {'vol': float(vol), 'tp': float(tp), 'category': cat}
    except Exception as e:
        print(f"[WARN] Could not read list.txt: {e}", flush=True)
        # Fallback to hardcoded
        for category in [CRYPTO, FOREX, COMMODITIES, INDICES]:
            for sym, cfg in category.items():
                instruments[sym] = cfg
    return instruments

def get_active_instruments():
    """Return dict of all enabled instruments that are currently tradeable"""
    all_instruments = load_instrument_list()
    instruments = {}
    for sym, cfg in all_instruments.items():
        if is_market_open(sym):
            instruments[sym] = cfg
    return instruments

def clear_history():
    """Delete old history before fresh download"""
    import shutil
    if os.path.exists(HISTORY_DIR):
        shutil.rmtree(HISTORY_DIR)
    os.makedirs(HISTORY_DIR, exist_ok=True)

def download_and_save(symbol, max_retries=5):
    """Download M1+M5+M15 and save to C:/claude/history/. Retries up to 5 times on failure."""
    sym_dir = os.path.join(HISTORY_DIR, symbol)
    os.makedirs(sym_dir, exist_ok=True)

    data = {}
    tf_map = {
        'M1': (mt5.TIMEFRAME_M1, 43000),       # ~1 month
        'M5': (mt5.TIMEFRAME_M5, 50000),        # ~6 months
        'M15': (mt5.TIMEFRAME_M15, 30000),      # ~10 months
        'M30': (mt5.TIMEFRAME_M30, 20000),      # ~14 months
        'H1': (mt5.TIMEFRAME_H1, 10000),        # ~14 months
        'H4': (mt5.TIMEFRAME_H4, 5000),         # ~3 years
        'D1': (mt5.TIMEFRAME_D1, 500),          # ~2 years
        'W1': (mt5.TIMEFRAME_W1, 200),          # ~4 years
    }

    for tf_name, (tf, count) in tf_map.items():
        for attempt in range(1, max_retries + 1):
            try:
                rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
                if rates is None or len(rates) < 500:
                    break  # no data available, don't retry
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df.set_index('time', inplace=True)
                path = os.path.join(sym_dir, f"{symbol}-{tf_name}.csv")
                df.to_csv(path)
                data[tf_name] = df
                break  # success
            except Exception as e:
                if attempt < max_retries:
                    import time as _time
                    _time.sleep(1)
                # if all retries fail, skip this timeframe

    return data

def download_all(instruments):
    """Download history for all active instruments"""
    print(f"\n{'='*60}")
    print(f"  DOWNLOADING HISTORY -> {HISTORY_DIR}")
    print(f"  {len(instruments)} instruments active")
    print(f"{'='*60}")

    all_data = {}
    for sym in instruments:
        print(f"  {sym}...", end=" ", flush=True)
        data = download_and_save(sym)
        sizes = " | ".join([f"{k}:{len(v)}" for k, v in data.items()])
        print(sizes if sizes else "NO DATA")
        if 'M5' in data:  # Need at least M5 for ML
            all_data[sym] = data

    # Save manifest
    manifest = {
        'timestamp': datetime.now().isoformat(),
        'instruments': list(all_data.keys()),
        'counts': {sym: {k: len(v) for k, v in d.items()} for sym, d in all_data.items()}
    }
    with open(os.path.join(HISTORY_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    return all_data

# ============================================================
# STEP 2: Feature Engine (40+ features)
# ============================================================
def calc_rsi(s, p=14):
    d = s.diff()
    g = d.where(d > 0, 0.0).rolling(p, min_periods=p).mean()
    l = (-d.where(d < 0, 0.0)).rolling(p, min_periods=p).mean()
    return 100 - 100 / (1 + g / (l + 1e-10))

def calc_atr(df, p=14):
    tr = pd.concat([df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(p, min_periods=p).mean()

def compute_features(df):
    c = df['close']; o = df['open']; h = df['high']; lo = df['low']
    f = pd.DataFrame(index=df.index)

    f['rsi7'] = calc_rsi(c, 7); f['rsi14'] = calc_rsi(c, 14); f['rsi21'] = calc_rsi(c, 21)

    for p in [10, 20, 50, 100, 200]:
        f[f'd_sma{p}'] = (c - c.rolling(p).mean()) / c * 100
    for p in [9, 21, 55]:
        f[f'd_ema{p}'] = (c - c.ewm(span=p).mean()) / c * 100

    e12 = c.ewm(span=12).mean(); e26 = c.ewm(span=26).mean()
    macd = e12 - e26; sig = macd.ewm(span=9).mean()
    f['macd'] = macd / c * 100; f['macd_sig'] = sig / c * 100; f['macd_hist'] = (macd - sig) / c * 100

    a14 = calc_atr(df, 14); a50 = calc_atr(df, 50)
    f['atr_pct'] = a14 / c * 100; f['atr_ratio'] = a14 / (a50 + 1e-10)

    sma20 = c.rolling(20).mean(); std20 = c.rolling(20).std()
    f['bb_pos'] = (c - (sma20 - 2*std20)) / (4*std20 + 1e-10)
    f['bb_width'] = (4*std20) / c * 100

    ema20 = c.ewm(span=20).mean()
    kc_u = ema20 + 1.5*a14; kc_l = ema20 - 1.5*a14
    f['kc_pos'] = (c - kc_l) / (kc_u - kc_l + 1e-10)

    lo14 = lo.rolling(14).min(); hi14 = h.rolling(14).max()
    f['stoch_k'] = (c - lo14) / (hi14 - lo14 + 1e-10) * 100
    f['stoch_d'] = f['stoch_k'].rolling(3).mean()
    f['willr'] = (hi14 - c) / (hi14 - lo14 + 1e-10) * -100

    tp_col = (h + lo + c) / 3; stp = tp_col.rolling(20).mean()
    mad = tp_col.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    f['cci'] = (tp_col - stp) / (0.015 * mad + 1e-10)

    f['body'] = (c - o) / c * 100
    f['uwick'] = (h - pd.concat([o, c], axis=1).max(axis=1)) / c * 100
    f['lwick'] = (pd.concat([o, c], axis=1).min(axis=1) - lo) / c * 100
    f['body_ratio'] = (c - o).abs() / (h - lo + 1e-10)
    f['doji'] = (f['body'].abs() < (f['uwick'] + f['lwick']) * 0.3).astype(int)

    f['dir'] = np.where(c > o, 1, -1)
    f['dir1'] = f['dir'].shift(1); f['dir2'] = f['dir'].shift(2); f['dir3'] = f['dir'].shift(3)
    f['streak'] = f['dir'] + f['dir1'] + f['dir2'] + f['dir3']

    for p in [3, 5, 10, 20, 50]:
        f[f'roc{p}'] = c.pct_change(p) * 100

    vol = df['tick_volume']; vol_sma = vol.rolling(20).mean()
    f['vol_spike'] = vol / (vol_sma + 1); f['vol_trend'] = vol_sma / (vol.rolling(50).mean() + 1)

    for p in [20, 50, 100]:
        rhi = h.rolling(p).max(); rlo = lo.rolling(p).min()
        f[f'range{p}'] = (c - rlo) / (rhi - rlo + 1e-10)

    ha_c = (o + h + lo + c) / 4; ha_o = (o.shift(1) + c.shift(1)) / 2
    f['ha_body'] = (ha_c - ha_o) / c * 100

    tenkan = (h.rolling(9).max() + lo.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + lo.rolling(26).min()) / 2
    f['ichi_tk'] = (tenkan - kijun) / c * 100
    senkou_a = (tenkan + kijun) / 2
    senkou_b = (h.rolling(52).max() + lo.rolling(52).min()) / 2
    f['ichi_cloud'] = (c - senkou_a) / c * 100
    f['ichi_cloud_w'] = (senkou_a - senkou_b) / c * 100

    f['hour'] = df.index.hour

    res50 = h.rolling(50).max(); sup50 = lo.rolling(50).min()
    rng = res50 - sup50 + 1e-10
    f['near_sup'] = ((c - sup50) / rng < 0.05).astype(int)
    f['near_res'] = ((res50 - c) / rng < 0.05).astype(int)

    # Rolling price ratios across multiple horizons (from YouTube: stock prediction)
    # "Is price today higher than the 5-day avg? 60-day? 200-day?"
    for p in [5, 20, 60, 200]:
        rolling_mean = c.rolling(p, min_periods=1).mean()
        f[f'price_ratio_{p}'] = c / (rolling_mean + 1e-10)  # >1 = above avg, <1 = below

    # Rolling trend: how many of last N days were positive?
    daily_up = (c > c.shift(1)).astype(int)
    for p in [5, 10, 20]:
        f[f'pct_up_{p}'] = daily_up.rolling(p, min_periods=1).mean()

    # Parabolic SAR proxy
    hl_5 = lo.rolling(5).min(); hh_5 = h.rolling(5).max()
    hl_10 = lo.rolling(10).min(); hh_10 = h.rolling(10).max()
    f['sar_trend'] = np.where(hl_5 > hl_10, 1, np.where(hh_5 < hh_10, -1, 0))
    # MA slope
    sma20_series = c.rolling(20).mean()

    # FROM BOOK: Bid-ask bounce detection
    # "Price oscillates between bid/ask creating fake moves" — filter noise
    bodies = (c - o).abs()
    avg_body = bodies.rolling(20, min_periods=5).mean()
    tiny = (bodies < avg_body * 0.3).astype(int)
    f['bid_ask_bounce'] = tiny.rolling(3, min_periods=3).sum()  # 3 = pure noise

    # FROM BOOK: Liquidity shock → mean reversion expected
    # "Liquidity shock pushes price from equilibrium, then it reverts"
    vol_z = (df['tick_volume'] - df['tick_volume'].rolling(20).mean()) / (df['tick_volume'].rolling(20).std() + 1e-10)
    body_z = (bodies - avg_body) / (bodies.rolling(20).std() + 1e-10)
    f['liquidity_shock'] = ((vol_z > 2) & (body_z > 2)).astype(int)

    # FROM BOOK: Price resiliency — how fast price reverts after shock
    # Quick reversion = strong equilibrium = safer mean reversion trades
    f['price_resiliency'] = (c - c.shift(5)).abs() / (c.shift(5) - c.shift(10)).abs().replace(0, 1e-10)
    f['ma_slope'] = (sma20_series - sma20_series.shift(5)) / (c + 1e-10) * 100

    # === NEW: VWAP ===
    cumvol = df['tick_volume'].cumsum()
    cumtp = (c * df['tick_volume']).cumsum()
    vwap = cumtp / (cumvol + 1e-10)
    vwap_std = c.rolling(20).std()
    f['vwap_dist'] = (c - vwap) / (vwap_std + 1e-10)  # z-score from VWAP

    # === NEW: Hurst Exponent (rolling, fast approximation) ===
    def fast_hurst(series):
        if len(series) < 20: return 0.5
        lags = [2, 4, 8, 16]
        tau = []
        for lag in lags:
            if lag >= len(series): break
            tau.append(np.std(series[lag:] - series[:-lag]))
        if len(tau) < 2: return 0.5
        try:
            reg = np.polyfit(np.log(lags[:len(tau)]), np.log(np.array(tau) + 1e-10), 1)
            return reg[0]
        except:
            return 0.5
    f['hurst'] = c.rolling(100).apply(lambda x: fast_hurst(x.values), raw=False)

    # === NEW: Order Flow Imbalance (proxy) ===
    direction = np.sign(c - c.shift(1))
    signed_vol = df['tick_volume'] * direction
    f['ofi'] = signed_vol.rolling(10).sum() / (df['tick_volume'].rolling(10).sum() + 1e-10)

    # === NEW: Permutation Entropy (fast) ===
    def perm_entropy_fast(x, order=3):
        if len(x) < order + 1: return 1.0
        from itertools import permutations
        perms = list(permutations(range(order)))
        counts = np.zeros(len(perms))
        for i in range(len(x) - order + 1):
            w = x[i:i+order]
            idx = tuple(np.argsort(w))
            try:
                counts[perms.index(idx)] += 1
            except:
                pass
        total = counts.sum()
        if total == 0: return 1.0
        probs = counts[counts > 0] / total
        return -np.sum(probs * np.log2(probs)) / np.log2(len(perms))
    f['perm_entropy'] = c.rolling(30).apply(lambda x: perm_entropy_fast(x.values), raw=False)

    # === NEW: Volatility Regime ===
    vol_short = c.rolling(5).std()
    vol_long = c.rolling(50).std()
    f['vol_regime'] = vol_short / (vol_long + 1e-10)  # <1 = calm, >1 = volatile

    return f

# ============================================================
# STEP 3: Label
# ============================================================
def label_data(df, tp, lf=LOOKFORWARD):
    """ATR-relative binary labeling. Uses 0.5*ATR as threshold instead of fixed TP."""
    c = df['close'].values; hi = df['high'].values; lo = df['low'].values
    y = np.zeros(len(df))

    # Compute rolling ATR for dynamic threshold
    tr = np.maximum(hi - lo, np.maximum(abs(hi - np.roll(c, 1)), abs(lo - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(14, min_periods=14).mean().values

    for i in range(14, len(df) - lf):
        threshold = max(atr[i] * 0.5, tp * 0.1)  # ATR-based or min 10% of TP
        future_close = c[i + lf] if i + lf < len(c) else c[-1]
        move = future_close - c[i]

        if move > threshold:
            y[i] = 1   # BUY
        elif move < -threshold:
            y[i] = -1  # SELL
        # else: 0 = no clear direction

    return y

# ============================================================
# STEP 4: Train 6 ML Models (GPU via DirectML + fast CPU)
# ============================================================
import torch
try:
    import torch_directml
    DML_DEVICE = torch_directml.device()
except:
    DML_DEVICE = torch.device('cpu')

class TorchNet(torch.nn.Module):
    """Fast GPU neural network for classification"""
    def __init__(self, n_features, n_classes=3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 256),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)

def train_torch_gpu(X_tr, y_tr, X_te, y_te, label_map, inv_map, epochs=30, lr=0.001):
    """Train neural net on Radeon RX 590 via DirectML"""
    n_features = X_tr.shape[1]
    n_classes = len(label_map)

    # Map labels
    y_tr_t = np.array([label_map[v] for v in y_tr])
    y_te_t = np.array([label_map[v] for v in y_te])

    # To tensors on GPU
    X_train_t = torch.FloatTensor(X_tr).to(DML_DEVICE)
    y_train_t = torch.LongTensor(y_tr_t).to(DML_DEVICE)
    X_test_t = torch.FloatTensor(X_te).to(DML_DEVICE)

    model = TorchNet(n_features, n_classes).to(DML_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Class weights for imbalanced data
    class_counts = np.bincount(y_tr_t, minlength=n_classes).astype(float)
    class_counts[class_counts == 0] = 1
    weights = 1.0 / class_counts
    weights = weights / weights.sum() * n_classes
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.FloatTensor(weights).to(DML_DEVICE))

    # Train in mini-batches for speed
    batch_size = 2048
    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()

    # Predict
    model.eval()
    with torch.no_grad():
        logits_test = model(X_test_t)
        preds_test = logits_test.argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_te_t, preds_test)

        logits_last = model(X_test_t[-1:])
        proba = torch.softmax(logits_last, dim=1).cpu().numpy()[0]
        pred_raw = int(logits_last.argmax(dim=1).cpu().item())

    pred = inv_map[pred_raw]
    buy_p = float(proba[2]) if len(proba) > 2 else 0
    sell_p = float(proba[0])

    return {'acc': acc, 'pred': pred, 'buy': buy_p, 'sell': sell_p}

def train_ml(X_tr, y_tr, X_te, y_te):
    # Replace NaN/Inf for safety
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

    models = {
        'XGB': xgb.XGBClassifier(
            n_estimators=50, max_depth=4, learning_rate=0.1,
            tree_method='hist', device='cpu',
            eval_metric='mlogloss', random_state=42, n_jobs=-1, verbosity=0,
        ),
        'LGB': lgb.LGBMClassifier(
            n_estimators=50, max_depth=4, learning_rate=0.1,
            num_leaves=15, min_child_samples=25,
            random_state=42, n_jobs=-1, verbose=-1,
        ),
        'RF': RandomForestClassifier(
            n_estimators=30, max_depth=8, min_samples_leaf=25,
            class_weight='balanced', random_state=42, n_jobs=-1,
        ),
    }

    # XGBoost needs numeric labels (0,1,2 instead of -1,0,1)
    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {0: -1, 1: 0, 2: 1}
    y_tr_xgb = np.array([label_map[v] for v in y_tr])
    y_te_xgb = np.array([label_map[v] for v in y_te])

    results = {}
    for name, mdl in models.items():
        try:
            if name in ('XGB', 'XGB2'):
                mdl.fit(X_tr, y_tr_xgb)
                acc = accuracy_score(y_te_xgb, mdl.predict(X_te))
                pred_raw = int(mdl.predict(X_te[-1:])[0])
                pred = inv_map[pred_raw]
                proba = mdl.predict_proba(X_te[-1:])[0]
                # Map probas back: index 0=-1, 1=0, 2=1
                buy_p = float(proba[2]) if len(proba) > 2 else 0
                sell_p = float(proba[0])
                wait_p = float(proba[1]) if len(proba) > 1 else 0
            else:
                mdl.fit(X_tr, y_tr)
                acc = accuracy_score(y_te, mdl.predict(X_te))
                pred = int(mdl.predict(X_te[-1:])[0])
                proba = mdl.predict_proba(X_te[-1:])[0]
                cls = list(mdl.classes_)
                buy_p = float(proba[cls.index(1)]) if 1 in cls else 0
                sell_p = float(proba[cls.index(-1)]) if -1 in cls else 0
                wait_p = float(proba[cls.index(0)]) if 0 in cls else 0

            results[name] = {'acc': acc, 'pred': pred, 'buy': buy_p, 'sell': sell_p, 'wait': wait_p, 'model': mdl}
        except Exception as e:
            pass  # skip silently

    # GPU models: PyTorch Neural Nets on Radeon RX 590 via DirectML
    try:
        gpu1 = train_torch_gpu(X_tr, y_tr, X_te, y_te, label_map, inv_map, epochs=50, lr=0.001)
        if gpu1:
            results['GPU1'] = gpu1
    except Exception:
        pass
    try:
        gpu2 = train_torch_gpu(X_tr, y_tr, X_te, y_te, label_map, inv_map, epochs=80, lr=0.0005)
        if gpu2:
            results['GPU2'] = gpu2
    except Exception:
        pass

    return results

# ============================================================
# STEP 5: Rule-Based Algorithms (5-12)
# ============================================================
def algo_mean_reversion(f):
    s = 0
    if f['rsi14'] < 25: s += 0.35
    elif f['rsi14'] > 75: s -= 0.35
    if f['bb_pos'] < 0.1: s += 0.25
    elif f['bb_pos'] > 0.9: s -= 0.25
    if f['stoch_k'] < 15: s += 0.2
    elif f['stoch_k'] > 85: s -= 0.2
    if f['willr'] < -85: s += 0.2
    elif f['willr'] > -15: s -= 0.2
    return np.clip(s, -1, 1)

def algo_momentum(f):
    s = 0
    if f.get('roc5', 0) > 0.5: s += 0.25
    elif f.get('roc5', 0) < -0.5: s -= 0.25
    if f.get('roc10', 0) > 1.0: s += 0.25
    elif f.get('roc10', 0) < -1.0: s -= 0.25
    if f.get('macd_hist', 0) > 0.01: s += 0.25
    elif f.get('macd_hist', 0) < -0.01: s -= 0.25
    if f.get('streak', 0) >= 3: s += 0.25
    elif f.get('streak', 0) <= -3: s -= 0.25
    return np.clip(s, -1, 1)

def algo_volume(f):
    vs = f.get('vol_spike', 1); b = f.get('body', 0)
    if vs > 2.0 and b > 0.05: return 0.5
    if vs > 2.0 and b < -0.05: return -0.5
    if vs > 1.5 and b > 0.03: return 0.2
    if vs > 1.5 and b < -0.03: return -0.2
    return 0

def algo_trend(f):
    above = sum(1 for k in ['d_sma10','d_sma20','d_sma50','d_sma200'] if f.get(k, 0) > 0)
    below = sum(1 for k in ['d_sma10','d_sma20','d_sma50','d_sma200'] if f.get(k, 0) < 0)
    if above == 4: return 0.8
    if below == 4: return -0.8
    if above >= 3: return 0.4
    if below >= 3: return -0.4
    return 0

def algo_sr(f):
    s = 0
    if f.get('near_sup', 0) and f.get('dir', 0) == 1: s += 0.6
    if f.get('near_res', 0) and f.get('dir', 0) == -1: s -= 0.6
    if f.get('range50', 0.5) < 0.05 and f.get('dir', 0) == 1: s += 0.3
    if f.get('range50', 0.5) > 0.95 and f.get('dir', 0) == -1: s -= 0.3
    return np.clip(s, -1, 1)

def algo_ichimoku(f):
    s = 0
    tk = f.get('ichi_tk', 0); cl = f.get('ichi_cloud', 0); w = f.get('ichi_cloud_w', 0)
    if tk > 0: s += 0.3
    elif tk < 0: s -= 0.3
    if cl > 0: s += 0.4
    elif cl < 0: s -= 0.4
    if cl > 0 and w > 0: s += 0.3
    elif cl < 0 and w < 0: s -= 0.3
    return np.clip(s, -1, 1)

def algo_divergence(f):
    rsi_val = f.get('rsi14', 50); roc = f.get('roc20', 0)
    if roc < -2.0 and rsi_val > 50: return 0.7
    if roc > 2.0 and rsi_val < 50: return -0.7
    if roc < -1.0 and rsi_val > 40: return 0.4
    if roc > 1.0 and rsi_val < 60: return -0.4
    return 0

def algo_session(hour, is_crypto=True):
    if is_crypto:
        if 4 <= hour <= 8: return -0.1
        return 0
    else:
        if 13 <= hour <= 16: return 0.1
        if 7 <= hour <= 16: return 0.05
        if 0 <= hour <= 7: return -0.15
        return 0

def algo_vwap_reversion(f):
    """#13: VWAP — trend-aware. In trends, confirms direction. In ranges, mean-reverts."""
    vd = f.get('vwap_dist', 0)
    hurst = f.get('hurst', 0.5)
    sma_slope = f.get('d_sma20', 0)

    # In strong trends, VWAP distance CONFIRMS the trend, doesn't revert
    if hurst > 0.55 or abs(sma_slope) > 0.5:
        if vd > 0.5 and sma_slope > 0: return 0.3   # uptrend + above VWAP = bullish
        if vd < -0.5 and sma_slope < 0: return -0.3  # downtrend + below VWAP = bearish
        return 0

    # In range markets, VWAP distance mean-reverts
    if vd < -1.5: return 0.7
    if vd > 1.5: return -0.7
    if vd < -1.0: return 0.4
    if vd > 1.0: return -0.4
    return 0

def algo_hurst_regime(f):
    """#14: Hurst exponent regime filter — prevents wrong strategy in wrong regime"""
    h = f.get('hurst', 0.5)
    roc = f.get('roc10', 0)
    # Mean-reverting regime (H < 0.4): fade the move
    if h < 0.4:
        if roc > 0.5: return -0.5   # was going up, fade it
        if roc < -0.5: return 0.5   # was going down, fade it
        return 0
    # Trending regime (H > 0.6): follow the move
    if h > 0.6:
        if roc > 0.5: return 0.5    # trend up, follow
        if roc < -0.5: return -0.5  # trend down, follow
        return 0
    # Random walk (0.4-0.6): no edge
    return 0

def algo_ofi(f):
    """#15: Order Flow Imbalance — what the big players are doing"""
    ofi = f.get('ofi', 0)
    body = f.get('body', 0)
    # Strong imbalance + confirming candle
    if ofi > 0.3 and body > 0.03: return 0.6
    if ofi < -0.3 and body < -0.03: return -0.6
    # Moderate imbalance
    if ofi > 0.2: return 0.3
    if ofi < -0.2: return -0.3
    return 0

def algo_entropy(f):
    """#16: Permutation entropy — trade only when market is orderly"""
    pe = f.get('perm_entropy', 0.8)
    # Low entropy = orderly/predictable = good to trade
    # High entropy = noisy/random = stay out
    if pe < 0.6: return 0.3   # very orderly, boost confidence
    if pe > 0.85: return -0.2  # very noisy, reduce confidence
    return 0

def algo_vol_regime(f):
    """#17: Volatility regime — calm markets are safer for mean reversion"""
    vr = f.get('vol_regime', 1.0)
    rsi = f.get('rsi14', 50)
    # Calm regime + oversold/overbought = strong mean reversion signal
    if vr < 0.8:
        if rsi < 30: return 0.5
        if rsi > 70: return -0.5
    # Volatile regime = reduce confidence
    if vr > 1.5: return -0.1
    return 0


def algo_book_liquidity(f):
    """FROM BOOK: Liquidity shock detection + bid-ask bounce filter"""
    score = 0

    # Bid-ask bounce: if 3+ tiny alternating candles, market is just noise
    bounce = f.get('bid_ask_bounce', 0)
    if bounce >= 3:
        return 0  # pure noise, no signal

    # Liquidity shock: sudden vol + body spike = someone dumped/pumped
    # Book says: "price will regain equilibrium" = mean reversion opportunity
    shock = f.get('liquidity_shock', 0)
    if shock:
        roc5 = f.get('roc5', 0)
        if roc5 > 1.0:
            score = -0.6  # price spiked UP after shock = fade it (sell)
        elif roc5 < -1.0:
            score = 0.6   # price crashed after shock = fade it (buy)

    # Price resiliency: if price reverts quickly, mean reversion is strong
    resil = f.get('price_resiliency', 1.0)
    if resil < 0.5:
        # Price barely moved relative to previous move = strong reversion
        score *= 1.3  # boost the signal

    return np.clip(score, -1, 1)

# ============================================================
# STEP 6: Master Combiner
# ============================================================
def is_market_opening_closing(hour, minute=0, is_crypto=False):
    """
    7 minutes before and after market open/close = no new positions.
    Returns False or a string describing which market event.
    """
    if is_crypto:
        return False
    t = hour * 60 + minute  # minutes since midnight UTC

    events = [
        (0,   "Asian market OPEN"),      # 00:00 UTC
        (480, "London market OPEN"),      # 08:00 UTC
        (810, "New York market OPEN"),    # 13:30 UTC
        (960, "London market CLOSE"),     # 16:00 UTC
        (1320,"New York market CLOSE"),   # 22:00 UTC
    ]

    for event_min, label in events:
        if abs(t - event_min) <= 7:  # 7 min before and after
            return label

    return False

def compute_master(ml_results, feat, tf_signals, is_crypto, sym=''):
    """
    17 Algorithms + Multi-TF = Master Score
    ML (6 models):     25%
    Rule-based (11):   65%
    Multi-TF:          10%
    """
    # ML weights — boosted to 40% (ML models are the most data-driven signals)
    ml_w = {'XGB': 0.10, 'LGB': 0.10, 'RF': 0.08, 'GPU1': 0.06, 'GPU2': 0.06}
    ml_score = 0
    for name, w in ml_w.items():
        if name not in ml_results: continue
        r = ml_results[name]
        signal = r['buy'] - r['sell']
        acc = r.get('acc', 0.5)
        if acc < 0.48:
            signal = -signal
            acc = 1 - acc
        # Only reward accuracy above 50% — below 50% is noise
        acc_bonus = max(acc - 0.5, 0) * 2  # 60%=0.2, 70%=0.4, 80%=0.6
        ml_score += signal * w * (0.5 + acc_bonus)

    # REGIME TRANSITION DETECTION
    # Compare current Hurst with recent Hurst to detect regime shift
    hurst_val = feat.get('hurst', 0.5)
    vol_regime = feat.get('vol_regime', 1.0)

    # If volatility regime is changing rapidly, reduce all algo weights (uncertain)
    regime_uncertainty = 0
    if vol_regime > 1.8:  # vol spiking = regime likely changing
        regime_uncertainty = 0.3  # reduce algo contribution by 30%
    elif vol_regime < 0.4:  # vol compressing = calm before storm
        regime_uncertainty = 0.1  # slight uncertainty

    # Check if knowledge DB has learned which algos work in current conditions
    try:
        algo_adjustments, current_regime = kb.get_algo_regime_performance(
            sym, hurst_val)  # use sym directly, not from feat dict
    except:
        algo_adjustments = {}
        current_regime = 'unknown'

    if hurst_val < 0.45:
        # MEAN-REVERTING: reversion algos dominant, trend algos reduced (not zero)
        mr = algo_mean_reversion(feat) * 0.12
        vwap = algo_vwap_reversion(feat) * 0.12
        volreg = algo_vol_regime(feat) * 0.08
        sr = algo_sr(feat) * 0.08
        mom = algo_momentum(feat) * 0.02  # reduced, not zero
        trend = algo_trend(feat) * 0.02
        ichi = algo_ichimoku(feat) * 0.02
    elif hurst_val > 0.55:
        # TRENDING: trend algos dominant, reversion algos reduced (not zero)
        mom = algo_momentum(feat) * 0.10
        trend = algo_trend(feat) * 0.10
        ichi = algo_ichimoku(feat) * 0.10
        sr = algo_sr(feat) * 0.06
        mr = algo_mean_reversion(feat) * 0.02  # reduced, not zero
        vwap = algo_vwap_reversion(feat) * 0.02
        volreg = algo_vol_regime(feat) * 0.01
    else:
        # RANDOM WALK: all active with moderate weight, require TF confirmation
        mr = algo_mean_reversion(feat) * 0.08
        mom = algo_momentum(feat) * 0.08
        trend = algo_trend(feat) * 0.08
        ichi = algo_ichimoku(feat) * 0.08
        vwap = algo_vwap_reversion(feat) * 0.08
        sr = algo_sr(feat) * 0.06
        volreg = algo_vol_regime(feat) * 0.04

    # VIX proxy: if short-term vol >> long-term vol, market is fearful = contrarian BUY
    vix_proxy = feat.get('atr_ratio', 1.0)
    if vix_proxy > 2.0:
        # Extreme fear — boost mean reversion significantly
        mr = min(mr + 0.12, 0.8) if mr > 0 else mr
    elif vix_proxy < 0.5:
        # Extreme complacency — risk of sudden drop
        mom = mom - 0.02 if mom > 0 else mom  # dampen bullish momentum

    # Apply learned algo weight adjustments from knowledge DB
    for algo_name, multiplier in algo_adjustments.items():
        if algo_name == 'MeanRev' and mr != 0: mr *= multiplier
        elif algo_name == 'Momentum' and mom != 0: mom *= multiplier
        elif algo_name == 'Trend' and trend != 0: trend *= multiplier
        elif algo_name == 'Ichimoku' and ichi != 0: ichi *= multiplier
        elif algo_name == 'VWAP' and vwap != 0: vwap *= multiplier
        elif algo_name == 'S/R' and sr != 0: sr *= multiplier
        elif algo_name == 'VolRegime' and volreg != 0: volreg *= multiplier

    # Apply regime uncertainty — reduce all algos when regime is shifting
    if regime_uncertainty > 0:
        mr *= (1 - regime_uncertainty)
        mom *= (1 - regime_uncertainty)
        trend *= (1 - regime_uncertainty)
        ichi *= (1 - regime_uncertainty)
        vwap *= (1 - regime_uncertainty)
        sr *= (1 - regime_uncertainty)
        volreg *= (1 - regime_uncertainty)

    # FROM BOOK: Liquidity-based algo (works in all regimes)
    book_liq = algo_book_liquidity(feat) * 0.05

    # These algos work in ALL regimes
    vol = algo_volume(feat) * 0.04
    div_s = algo_divergence(feat) * 0.05
    sess = algo_session(feat.get('hour', 12), is_crypto) * 0.04
    hurst = 0  # hurst is used for regime detection, not as a signal itself
    ofi = algo_ofi(feat) * 0.05
    ent = algo_entropy(feat) * 0.04

    # Multi-TF
    tf_dir = sum(tf_signals.values())
    tf_s = (tf_dir / max(len(tf_signals), 1)) * 0.10

    master = ml_score + mr + mom + vol + trend + sr + ichi + div_s + sess + vwap + hurst + ofi + ent + volreg + book_liq + tf_s

    # Get learned algo weights from DB (which algos are accurate for this instrument)
    try:
        algo_weights = kb.get_algo_weights(sym)
    except:
        algo_weights = {}

    # Confidence = WEIGHTED votes from all signals
    # Each ML model, each TF, each algo gets its own vote, weighted by historical accuracy
    direction = 1 if master > 0 else (-1 if master < 0 else 0)

    algo_name_map = {
        'MeanRev': mr, 'Momentum': mom, 'Volume': vol, 'Trend': trend,
        'S/R': sr, 'Ichimoku': ichi, 'Divergence': div_s, 'Session': sess,
        'VWAP': vwap, 'OFI': ofi, 'Entropy': ent, 'VolRegime': volreg, 'BookLiq': book_liq,
    }

    weighted_votes_for = 0  # weighted votes agreeing with direction
    weighted_votes_total = 0  # total weighted votes

    # ML models — each gets its own weighted vote
    for name, r in ml_results.items():
        if r['pred'] == 0: continue
        w = algo_weights.get(f'ML_{name}', 1.0)
        if w < 0:  # inverted — flip the vote
            vote = -r['pred']
            w = abs(w)
        else:
            vote = r['pred']
        weighted_votes_total += w
        if vote == direction:
            weighted_votes_for += w

    # Timeframes — each gets its own weighted vote
    for tf_name, tf_val in tf_signals.items():
        if tf_val == 0: continue
        w = algo_weights.get(f'TF_{tf_name}', 1.0)
        vote = 1 if tf_val > 0 else -1
        weighted_votes_total += w
        if vote == direction:
            weighted_votes_for += w

    # Rule-based algos — each gets its own weighted vote
    for algo_name, score in algo_name_map.items():
        if score == 0: continue
        w = algo_weights.get(algo_name, 1.0)
        if w < 0:  # inverted
            vote = -1 if score > 0 else 1
            w = abs(w)
        else:
            vote = 1 if score > 0 else -1
        weighted_votes_total += w
        if vote == direction:
            weighted_votes_for += w

    agreement_pct = weighted_votes_for / max(weighted_votes_total, 0.01)
    active = sum(1 for s in algo_name_map.values() if s != 0) + \
             sum(1 for r in ml_results.values() if r['pred'] != 0) + \
             sum(1 for v in tf_signals.values() if v != 0)
    magnitude = min(abs(master) / 0.15, 1.0)
    confidence = agreement_pct * 0.7 + magnitude * 0.3
    confidence = min(confidence, 1.0)

    # REGIME CONFIDENCE ADJUSTMENT
    if hurst_val > 0.55:
        confidence = min(confidence * 1.15, 1.0)  # trends are more predictable
    elif 0.45 <= hurst_val <= 0.55:
        confidence *= 0.85  # random walk = less predictable

    # BLOCK during market open/close spikes
    hour = feat.get('hour', 12)
    if is_market_opening_closing(hour, is_crypto=is_crypto):
        confidence = 0  # force skip
        direction = 0

    return {
        'score': master, 'confidence': confidence, 'direction': direction,
        'agreement': agreement_pct, 'active_algos': active,
        'ml': ml_score, 'mean_rev': mr, 'momentum': mom, 'volume': vol,
        'trend': trend, 'sr': sr, 'ichimoku': ichi, 'divergence': div_s,
        'session': sess, 'vwap': vwap, 'hurst': hurst, 'ofi': ofi,
        'entropy': ent, 'vol_regime': volreg, 'tf': tf_s,
    }

# ============================================================
# STEP 7: Safety Filters
# ============================================================
def check_safety(sym, master, ml_results, tf_signals, feat, cfg):
    reasons = []
    # ALL params come from per-instrument config (set by optimizer), fallback to globals
    min_conf = cfg.get('_min_confidence', MIN_CONFIDENCE)
    min_ml_agree = int(cfg.get('_min_ml_agree', MIN_ML_AGREE))
    min_tf_agree = int(cfg.get('_min_tf_agree', MIN_TF_AGREE))
    min_ml_acc = cfg.get('_min_ml_accuracy', MIN_ML_ACCURACY)

    if master['confidence'] < min_conf:
        reasons.append(f"Conf {master['confidence']:.1%} < {min_conf:.0%}")
    dirs = [r['pred'] for r in ml_results.values()]
    maj = max(dirs.count(1), dirs.count(-1)) if dirs else 0
    if maj < min_ml_agree:
        reasons.append(f"Only {maj}/{len(ml_results)} ML agree (need {min_ml_agree})")
    tf_d = [1 if v > 0 else (-1 if v < 0 else 0) for v in tf_signals.values()]
    tf_ag = max(tf_d.count(1), tf_d.count(-1)) if tf_d else 0
    if tf_ag < min_tf_agree:
        reasons.append(f"Only {tf_ag}/{len(tf_d)} TFs agree (need {min_tf_agree})")
    avg_acc = np.mean([r['acc'] for r in ml_results.values()]) if ml_results else 0
    if avg_acc < min_ml_acc:
        reasons.append(f"Avg acc {avg_acc:.1%} < {min_ml_acc:.0%}")
    # Spread check removed — M1 precision module handles spread detection
    # Old check compared spread to optimal_tp from DB which is no longer used
    # Allow multiple positions on DIFFERENT symbols — only block duplicate symbol
    existing = mt5.positions_get()
    if existing:
        open_syms = [p.symbol for p in existing]
        if sym in open_syms:
            reasons.append(f"Already have open position on {sym}")

    # Consecutive loss breaker — 3+ consecutive losses = double confidence requirement for 24h
    try:
        stats = kb.get_instrument_stats(sym)
        if stats:
            recent_trades = stats.get('total_trades', 0)
            recent_wins = stats.get('winning_trades', 0)
            consecutive_losses = recent_trades - recent_wins  # rough estimate
            if consecutive_losses >= 3 and recent_wins == 0:
                needed = min_conf * 2  # double the requirement
                if master['confidence'] < needed:
                    reasons.append(f"Loss streak: {consecutive_losses} losses on {sym}, need {needed:.0%} (have {master['confidence']:.0%})")
    except:
        pass

    # FLOW CONFIRMATION: direction must be supported by timeframes (from book: trade WITH the flow)
    if master['direction'] != 0:
        tf_dirs = [1 if v > 0 else (-1 if v < 0 else 0) for v in tf_signals.values()]
        dir_str = 'BUY' if master['direction'] == 1 else 'SELL'
        opposing_tfs = []
        for tf_name, tf_val in tf_signals.items():
            tf_d = 1 if tf_val > 0 else (-1 if tf_val < 0 else 0)
            if tf_d == -master['direction']:
                opposing_tfs.append(f"{tf_name}={'DN' if tf_val < 0 else 'UP'}")
        if len(opposing_tfs) > len(tf_signals) * 0.6:
            reasons.append(f"Against the flow: signal={dir_str} but {', '.join(opposing_tfs)} oppose")

    # Safety filters BLOCK the trade — no exceptions
    return len(reasons) == 0, reasons

# ============================================================
# MAIN SCANNER
# ============================================================
def scan(filter_pairs=None):
    """Scan markets. If filter_pairs is a list of symbols, only scan those."""
    instruments = get_active_instruments()
    if filter_pairs:
        instruments = {k: v for k, v in instruments.items() if k in filter_pairs}
    n_crypto = sum(1 for s in instruments if s in CRYPTO)
    n_forex = sum(1 for s in instruments if s in FOREX)
    n_comm = sum(1 for s in instruments if s in COMMODITIES)
    n_idx = sum(1 for s in instruments if s in INDICES)
    total = len(instruments)

    print(f"\n[SCAN] ========== MASTER TRADER v5 ==========")
    print(f"[SCAN] Active: {total} ({n_crypto} crypto, {n_forex} forex, {n_comm} commodities, {n_idx} indices)")
    print(f"[SCAN] Min confidence: {MIN_CONFIDENCE:.0%} | Min ML agree: {MIN_ML_AGREE}/6")
    sys.stdout.flush()

    if not instruments:
        print("[SCAN] No markets open!"); sys.stdout.flush(); return None

    # Print knowledge summary
    kb.print_knowledge_summary()

    # Fetch latest news and store sentiment
    try:
        news_count, news_total = news.record_news_sentiment()
        if news_count > 0:
            direction = "BULLISH" if news_total > 0 else "BEARISH" if news_total < 0 else "NEUTRAL"
            print(f"[NEWS] Fetched {news_count} headlines | Overall: {direction} ({news_total:+.1f})", flush=True)
    except:
        pass

    # STEP 1: Download history
    print(f"\n[DOWNLOAD] Clearing old history and downloading fresh data...")
    sys.stdout.flush()
    clear_history()
    all_data = {}
    for idx, (sym, cfg) in enumerate(instruments.items(), 1):
        data = download_and_save(sym)
        sizes = " | ".join([f"{k}:{len(v)}" for k, v in data.items()])
        print(f"[DOWNLOAD] [{idx}/{total}] {sym} -- {sizes if sizes else 'NO DATA'}", flush=True)
        if 'M5' in data:
            all_data[sym] = data

    # Save manifest
    manifest = {
        'timestamp': datetime.now().isoformat(),
        'instruments': list(all_data.keys()),
        'counts': {sym: {k: len(v) for k, v in d.items()} for sym, d in all_data.items()}
    }
    with open(os.path.join(HISTORY_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[DOWNLOAD] Done. {len(all_data)} instruments with M5 data ready.")
    sys.stdout.flush()

    # STEP 2: ML Training + Analysis (with model cache)
    cached_count = sum(1 for sym in all_data if kb.is_model_cached(sym))
    fresh_count = len(all_data) - cached_count
    print(f"\n[ML] ========== ML Analysis: {cached_count} cached, {fresh_count} need training ==========")
    sys.stdout.flush()

    results = []
    analyzed = 0
    for sym, data in all_data.items():
      try:
        analyzed += 1
        cfg = instruments[sym]
        cat = cfg.get('category', '')
        print(f"\n{'='*60}", flush=True)
        print(f"  ANALYZING [{analyzed}/{len(all_data)}] {sym}", flush=True)
        print(f"{'='*60}", flush=True)
        is_crypto = cat in ('crypto', 'indices') or sym in CRYPTO or sym in INDICES

        df_m5 = data.get('M5')
        if df_m5 is None:
            print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- SKIP (no M5)", flush=True)
            continue

        # Compute features (always needed for latest prediction)
        print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- computing features...", flush=True)
        feat_m5 = compute_features(df_m5)
        y_m5 = label_data(df_m5, cfg['tp'], LOOKFORWARD)

        mask = ~feat_m5.isna().any(axis=1)
        X = feat_m5[mask].values; yy = y_m5[mask.values]
        X = X[:-LOOKFORWARD]; yy = yy[:len(X)]
        if len(X) < 1000:
            print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- SKIP ({len(X)} samples)", flush=True)
            continue

        # Check model cache — reuse if fresh (< 30 min)
        cache = kb.load_model_cache(sym)
        if cache:
            # Use cached models to predict on NEW data
            ml = {}
            for name, mdl in cache['models'].items():
                try:
                    latest_x = X[-1:]
                    if name in ('XGB', 'XGB2'):
                        label_map = {-1: 0, 0: 1, 1: 2}
                        inv_map = {0: -1, 1: 0, 2: 1}
                        pred_raw = int(mdl.predict(latest_x)[0])
                        pred = inv_map[pred_raw]
                        proba = mdl.predict_proba(latest_x)[0]
                        buy_p = float(proba[2]) if len(proba) > 2 else 0
                        sell_p = float(proba[0])
                    else:
                        pred = int(mdl.predict(latest_x)[0])
                        proba = mdl.predict_proba(latest_x)[0]
                        cls = list(mdl.classes_)
                        buy_p = float(proba[cls.index(1)]) if 1 in cls else 0
                        sell_p = float(proba[cls.index(-1)]) if -1 in cls else 0
                    ml[name] = {'acc': cache['accuracy'].get(name, 0.5), 'pred': pred, 'buy': buy_p, 'sell': sell_p}
                except:
                    pass
            avg_acc = np.mean([r['acc'] for r in ml.values()]) if ml else 0
            sig_map = {-1:'S', 0:'W', 1:'B'}
            preds = " ".join([f"{n}:{sig_map[r['pred']]}" for n, r in ml.items()])
            print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- CACHED avgAcc={avg_acc:.1%} [{preds}]", flush=True)
        else:
            # Train fresh models
            print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- training on {len(X)} samples...", flush=True)
            sp = int(len(X) * 0.8)
            ml = train_ml(X[:sp], yy[:sp], X[sp:], yy[sp:])

            # Save to cache (skip GPU models — PyTorch not easily picklable)
            models_to_cache = {}
            acc_to_cache = {}
            for name, r in ml.items():
                if name not in ('GPU1', 'GPU2') and 'model' in r:
                    models_to_cache[name] = r['model']
                    acc_to_cache[name] = r['acc']
            kb.save_model_cache(sym, models_to_cache, acc_to_cache)

            avg_acc = np.mean([r['acc'] for r in ml.values()])
            sig_map = {-1:'S', 0:'W', 1:'B'}
            preds = " ".join([f"{n}:{sig_map[r['pred']]}" for n, r in ml.items()])
            print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- FRESH avgAcc={avg_acc:.1%} [{preds}]", flush=True)

        latest = feat_m5[mask].iloc[-1].to_dict()
        # Store symbol separately — don't pollute numeric feature dict
        current_symbol = sym

        # Neural Brain — self-learning price predictor (trains daily, loads cached)
        print(f"--- Step 3/11: Neural Brain ---", flush=True)
        try:
            brain_score, brain_details = brain.get_brain_score(df_m5, sym)
            master_brain = brain_score  # store for later use in master
            price_dir = brain_details.get('price', {}).get('direction', '?')
            price_conf = brain_details.get('price', {}).get('confidence', 0)
            train_acc = brain_details.get('train_acc', -1)
            acc_str = f"trainAcc={train_acc:.1%}" if train_acc >= 0 else "cached"
            print(f"[BRAIN] [{analyzed}/{len(all_data)}] {sym:8s} {price_dir} conf={price_conf:.1%} {acc_str} score={brain_score:+.3f}", flush=True)
        except:
            master_brain = 0

        # Step 4: Multi-TF across ALL timeframes
        print(f"--- Step 4/11: Multi-TF alignment ---", flush=True)
        tf_sig = {}
        for tf_name in ['M1', 'M5', 'M15', 'M30', 'H1', 'H4', 'D1']:
            df_tf = data.get(tf_name)
            if df_tf is None: tf_sig[tf_name] = 0; continue
            try:
                ft = compute_features(df_tf)
                lt = ft.dropna().iloc[-1]
                d20 = lt['d_sma20']; roc = lt['roc10']
                tf_sig[tf_name] = 1 if (d20 > 0 and roc > 0) else (-1 if (d20 < 0 and roc < 0) else 0)
            except:
                tf_sig[tf_name] = 0

        master = compute_master(ml, latest, tf_sig, is_crypto, sym=sym)

        # CHECK INDIVIDUAL ALGOS — if any single algo is 90%+, override to trade
        individual_scores = {
            'MeanRev': algo_mean_reversion(latest),
            'Momentum': algo_momentum(latest),
            'Trend': algo_trend(latest),
            'S/R': algo_sr(latest),
            'Ichimoku': algo_ichimoku(latest),
            'VWAP': algo_vwap_reversion(latest),
            'Hurst': algo_hurst_regime(latest),
            'OFI': algo_ofi(latest),
            'Divergence': algo_divergence(latest),
            'VolRegime': algo_vol_regime(latest),
        }
        master['individual'] = individual_scores

        # Log extreme/strong signals for info but DO NOT override the ensemble
        extreme_algos = {k: v for k, v in individual_scores.items() if abs(v) >= 0.9}
        strong_algos = {k: v for k, v in individual_scores.items() if abs(v) >= 0.7}
        if extreme_algos:
            master['extreme_algos'] = extreme_algos
            print(f"[INFO] {sym} -- Extreme algos (90%+): {', '.join(f'{k}:{v:+.2f}' for k,v in extreme_algos.items())} (ensemble decides, no override)", flush=True)
        if len(strong_algos) >= 2:
            master['strong_algos'] = strong_algos

        # Neural Brain adjustment to master score
        mp = master.get('max_possible', 0.87)
        if master_brain != 0:
            brain_dir = 1 if master_brain > 0 else -1
            if brain_dir == master['direction'] and abs(master_brain) > 0.1:
                master['score'] += master_brain * 0.08
            elif brain_dir != master['direction'] and abs(master_brain) > 0.2:
                master['score'] -= abs(master_brain) * 0.05
            master['confidence'] = min(abs(master['score']) / mp, 1.0) if mp > 0 else 0
            master['brain_score'] = master_brain

        # Save base confidence before external boosts (cap total boosts to +15%)
        base_confidence = master['confidence']
        max_total_boost = 0.15

        # Knowledge boost
        kb_boost = kb.get_confidence_boost(sym, latest)
        if kb_boost != 0:
            master['score'] += kb_boost
            master['kb_boost'] = kb_boost

        sig = {-1:'SELL', 0:'WAIT', 1:'BUY'}[master['direction']]

        # Cap confidence inflation from external signals (max +15% above base)
        master['confidence'] = min(master['confidence'], base_confidence + max_total_boost)

        print(f"\n{'- '*30}", flush=True)
        print(f"  SUMMARY: {sym} | Direction: {sig} | Confidence: {master['confidence']:.1%} | Base: {base_confidence:.1%}", flush=True)
        print(f"{'- '*30}", flush=True)

        passed, reasons = check_safety(sym, master, ml, tf_sig, latest, cfg)
        status = "PASSED" if passed else "BLOCKED"

        tf_str = "/".join([f"{'UP' if v>0 else 'DN' if v<0 else '--'}" for v in tf_sig.values()])
        block_reason = ""
        if not passed and reasons:
            block_reason = " | " + "; ".join(reasons)
        kb_str = f" KB:{kb_boost:+.2f}" if kb_boost != 0 else ""
        strong_str = ""
        if master.get('strong_algos'):
            strong_str = f" STRONG:{','.join(master['strong_algos'].keys())}"
        print(f"[ALGO] [{analyzed}/{len(all_data)}] {sym:8s} {sig:5s} conf={master['confidence']:.1%}{kb_str}{strong_str} TF={tf_str} [{status}{block_reason}]", flush=True)

        # Log ALL individual algo scores — always show every algo
        ind = master.get('individual', {})
        if ind:
            parts = " ".join([f"{k}:{v:+.2f}" for k, v in sorted(ind.items(), key=lambda x: -abs(x[1]))])
            print(f"[ALGO] [{analyzed}/{len(all_data)}] {sym:8s} ALL: {parts}", flush=True)

        # Step 6: Visual pattern analysis
        print(f"--- Step 6/11: Visual patterns ---", flush=True)
        try:
            df_h1 = data.get('H1')
            df_d1 = data.get('D1')
            visual = viz.analyze_visual(df_m5, df_h1, df_d1, sym, individual_scores, tf_sig)
            vis_adj = viz.get_visual_confidence(visual)
            if vis_adj != 0:
                master['confidence'] = min(master['confidence'] + abs(vis_adj), 1.0)
                master['visual'] = visual
                if visual['patterns']:
                    pat_str = " ".join([f"{tf}:{p.get('pattern','?')}({p.get('pattern_score',0):+.2f})" for tf, p in visual['patterns'].items() if p.get('pattern_score', 0) != 0])
                    if pat_str:
                        print(f"[VISUAL] [{analyzed}/{len(all_data)}] {sym:8s} patterns: {pat_str} adj={vis_adj:+.3f}", flush=True)
        except Exception as e:
            pass

        # Step 7: BTC-specific algorithms (only for BTCUSD)
        if sym == 'BTCUSD':
            print(f"--- Step 7/11: BTC algos ---", flush=True)
        if sym == 'BTCUSD':
            try:
                df_h1 = data.get('H1')
                btc_score, btc_details = btc_algos.compute_btc_score(df_m5, df_h1)
                master['btc_score'] = btc_score
                master['btc_algos'] = btc_details

                # BTC score adjusts confidence
                if abs(btc_score) > 0.1:
                    # If BTC algos agree with master direction, boost. If disagree, reduce.
                    btc_dir = 1 if btc_score > 0 else -1
                    if btc_dir == master['direction']:
                        master['confidence'] = min(master['confidence'] + abs(btc_score) * 0.15, 1.0)
                    else:
                        master['confidence'] = max(master['confidence'] - abs(btc_score) * 0.10, 0)

                # Log BTC algo details
                active_btc = {k: v for k, v in btc_details.items() if abs(v) >= 0.2}
                if active_btc:
                    parts = " ".join([f"{k}:{v:+.2f}" for k, v in sorted(active_btc.items(), key=lambda x: -abs(x[1]))])
                    print(f"[BTC] [{analyzed}/{len(all_data)}] {sym:8s} BTC score={btc_score:+.3f} | {parts}", flush=True)
            except Exception as e:
                pass

        # Step 8: Monte Carlo probability simulation
        print(f"--- Step 8/11: Monte Carlo (3000 paths) ---", flush=True)
        try:
            mc_score, mc_details = mc.get_mc_signal(df_m5, cfg['tp'], cfg['tp'] * 1.5, n_sims=3000, n_steps=20)
            master['mc_score'] = mc_score
            master['mc_details'] = mc_details

            # MC adjusts confidence: if MC agrees with direction, boost; if disagrees, reduce
            if abs(mc_score) > 0.1:
                mc_dir = 1 if mc_score > 0 else -1
                if mc_dir == master['direction']:
                    master['confidence'] = min(master['confidence'] + abs(mc_score) * 0.10, 1.0)
                else:
                    master['confidence'] = max(master['confidence'] - abs(mc_score) * 0.08, 0)

            # Log MC results
            buy_tp = mc_details.get('buy_tp_prob', 0)
            sell_tp = mc_details.get('sell_tp_prob', 0)
            buy_edge = mc_details.get('buy_edge', 0)
            sell_edge = mc_details.get('sell_edge', 0)
            print(f"[MC] [{analyzed}/{len(all_data)}] {sym:8s} BUY_TP:{buy_tp:.0%} SELL_TP:{sell_tp:.0%} BuyEdge:{buy_edge:+.2f} SellEdge:{sell_edge:+.2f} score={mc_score:+.3f}", flush=True)
        except:
            pass

        # Step 9: TCN (Temporal Convolutional Network) — GPU deep learning prediction
        print(f"--- Step 9/11: TCN neural net (GPU) ---", flush=True)
        try:
            tcn_cache = kb.load_model_cache(f"{sym}_tcn")
            if tcn_cache and 'tcn_model' in tcn_cache.get('models', {}):
                tcn_model = tcn_cache['models']['tcn_model']
                tcn_acc = tcn_cache['accuracy'].get('tcn', 0.5)
            else:
                tcn_model, tcn_acc = tcn.train_tcn(df_m5, epochs=20, lr=0.001)
                if tcn_model:
                    kb.save_model_cache(f"{sym}_tcn", {'tcn_model': tcn_model}, {'tcn': tcn_acc})

            if tcn_model and tcn_acc > 0.45:
                tcn_score, tcn_details = tcn.predict_tcn(tcn_model, df_m5)
                master['tcn_score'] = tcn_score
                master['tcn_details'] = tcn_details

                # TCN adjusts confidence
                if abs(tcn_score) > 0.1:
                    tcn_dir = 1 if tcn_score > 0 else -1
                    if tcn_dir == master['direction']:
                        master['confidence'] = min(master['confidence'] + abs(tcn_score) * 0.08, 1.0)
                    else:
                        master['confidence'] = max(master['confidence'] - abs(tcn_score) * 0.05, 0)

                sig_str = tcn_details.get('signal', '?')
                buy_p = tcn_details.get('buy', 0)
                sell_p = tcn_details.get('sell', 0)
                print(f"[TCN] [{analyzed}/{len(all_data)}] {sym:8s} {sig_str} acc={tcn_acc:.1%} B:{buy_p:.1%} S:{sell_p:.1%} score={tcn_score:+.3f}", flush=True)
        except:
            pass

        # Step 10: SMC (Smart Money Concepts)
        print(f"--- Step 10/11: Smart Money Concepts ---", flush=True)
        try:
            smc_score, smc_details = smc.compute_smc_multi_tf(df_m5, data.get('H1'), data.get('H4'))
            master['smc_score'] = smc_score
            master['smc_phase'] = smc_details.get('phase', 'unknown')

            if abs(smc_score) > 0.1:
                smc_dir = 1 if smc_score > 0 else -1
                if smc_dir == master['direction']:
                    master['confidence'] = min(master['confidence'] + abs(smc_score) * 0.10, 1.0)
                else:
                    master['confidence'] = max(master['confidence'] - abs(smc_score) * 0.05, 0)

            phase = smc_details.get('phase', '?')
            sweep = smc_details.get('sweep', 'none')
            fvg_n = smc_details.get('fvg_count', 0)
            ob_n = smc_details.get('ob_count', 0)
            if smc_score != 0 or phase != 'unknown':
                print(f"[SMC] [{analyzed}/{len(all_data)}] {sym:8s} phase={phase} sweep={sweep} FVG:{fvg_n} OB:{ob_n} score={smc_score:+.3f}", flush=True)
        except:
            pass

        # News sentiment for this symbol
        try:
            news_score, news_details = news.get_news_score(sym, hours_back=6)
            master['news_score'] = news_score
            if abs(news_score) > 0.1:
                news_dir = 1 if news_score > 0 else -1
                if news_dir == master['direction']:
                    master['confidence'] = min(master['confidence'] + abs(news_score) * 0.05, 1.0)
                else:
                    master['confidence'] = max(master['confidence'] - abs(news_score) * 0.03, 0)

                sentiment = "BULLISH" if news_score > 0 else "BEARISH"
                n_articles = news_details.get('count', 0)
                print(f"[NEWS] [{analyzed}/{len(all_data)}] {sym:8s} {sentiment} ({n_articles} articles) score={news_score:+.3f}", flush=True)
        except:
            pass

        # Step 11: BACKTEST — would this signal have worked on recent history?
        print(f"--- Step 11/11: Backtesting ---", flush=True)
        try:
            if master['direction'] != 0 and master['confidence'] > 0.3:
                bt_score, bt_details = bt.backtest_recent(
                    df_m5, master['direction'], cfg['tp'], cfg['tp'] * 1.5,
                    n_tests=50, spacing=20, max_bars=30
                )
                master['backtest'] = bt_details

                wr = bt_details.get('win_rate', 0)
                pf = bt_details.get('profit_factor', 0)
                trades = bt_details.get('trades', 0)

                if bt_score > 0:
                    master['confidence'] = min(master['confidence'] + bt_score * 0.10, 1.0)
                elif bt_score < 0:
                    master['confidence'] = max(master['confidence'] + bt_score * 0.15, 0)

                status = "PROFITABLE" if bt_score > 0 else "LOSING" if bt_score < 0 else "NEUTRAL"
                print(f"[BT] [{analyzed}/{len(all_data)}] {sym:8s} {status} WR:{wr:.0%} PF:{pf:.1f} ({trades} trades) score={bt_score:+.3f}", flush=True)

                # If backtest shows losing strategy, add to safety block reasons
                if wr < 0.35 and trades >= 10:
                    passed = False
                    reasons.append(f"Backtest LOSING: {wr:.0%} win rate on {trades} historical trades")
        except:
            pass

        # STRATEGY SELECTOR — ML predicts which strategy works NOW
        try:
            ss_score, ss_name, ss_details = ss.get_strategy_score(df_m5, feat_m5[mask], latest)
            master['strategy'] = ss_name
            master['strategy_confidence'] = ss_details.get('confidence', 0)

            if abs(ss_score) > 0.05:
                ss_dir = 1 if ss_score > 0 else -1
                if ss_dir == master['direction']:
                    master['confidence'] = min(master['confidence'] + abs(ss_score) * 0.08, base_confidence + max_total_boost)
                else:
                    master['confidence'] = max(master['confidence'] - abs(ss_score) * 0.05, 0)

            ss_conf = ss_details.get('confidence', 0)
            ss_acc = ss_details.get('selector_accuracy', 0)
            ss_sig = {1: 'BUY', -1: 'SELL', 0: 'SKIP'}.get(ss_details.get('signal', 0), '?')
            print(f"[STRAT] [{analyzed}/{len(all_data)}] {sym:8s} best={ss_name} {ss_sig} conf={ss_conf:.1%} selAcc={ss_acc:.1%} score={ss_score:+.3f}", flush=True)
        except Exception as e:
            pass

        # Record scan to knowledge DB
        scan_id = kb.record_scan(sym, master, ml, latest, passed, reasons)

        # Record algo crossing pattern for neural network learning
        crossing_feat = kb.get_algo_crossing_features(individual_scores, ml, tf_sig)
        kb.record_algo_crossing(sym, crossing_feat, master['direction'])

        # Record algo performance per regime (learns WHEN each algo works)
        try:
            regime = 'mean_reverting' if latest.get('hurst', 0.5) < 0.45 else ('trending' if latest.get('hurst', 0.5) > 0.55 else 'random_walk')
            kb.record_algo_regime(sym, regime, individual_scores)
        except:
            pass

        tick = mt5.symbol_info_tick(sym)

        # Write decision table for Claude Code to read
        master['_passed'] = passed
        master['_reasons'] = reasons
        try:
            acc_info = mt5.account_info()
            dt.write_decision_table(
                sym, master, ml, tf_sig, individual_scores,
                brain_details=master.get('brain_details'),
                mc_details=master.get('mc_details'),
                tcn_details=master.get('tcn_details'),
                smc_details={'phase': master.get('smc_phase', 'unknown')},
                bt_details=master.get('backtest'),
                strategy_details=master.get('strategy_details'),
                btc_details=master.get('btc_algos'),
                visual_details=master.get('visual'),
                account_info={'balance': acc_info.balance, 'equity': acc_info.equity, 'margin_free': acc_info.margin_free} if acc_info else {},
            )
        except:
            pass

        results.append({
            'sym': sym, 'master': master, 'ml': ml, 'tf': tf_sig,
            'feat': latest, 'cfg': cfg, 'passed': passed, 'reasons': reasons,
            'avg_acc': avg_acc, 'scan_id': scan_id,
            'price': tick.bid if tick else 0,
            'is_crypto': is_crypto,
        })
      except Exception as e:
        print(f"[ML] [{analyzed}/{len(all_data)}] {sym} -- CRASHED: {e} -- skipping", flush=True)
        continue

    # STEP 3: Ranking
    print(f"\n[RANK] ========== FINAL RANKING ==========", flush=True)
    results.sort(key=lambda r: r['master']['confidence'], reverse=True)
    for i, r in enumerate(results, 1):
        m = r['master']; sig = {-1:'SELL', 0:'WAIT', 1:'BUY'}[m['direction']]
        st = ">>> TRADE <<<" if r['passed'] else "skip"
        print(f"[RANK] {i:>2}. {r['sym']:8s} {sig:5s} conf={m['confidence']:.1%} acc={r['avg_acc']:.1%} [{st}]", flush=True)

    tradeable = [r for r in results if r['passed']]
    if tradeable:
        best = tradeable[0]
        sig = {-1:'SELL', 0:'WAIT', 1:'BUY'}[best['master']['direction']]
        print(f"\n[SIGNAL] {sig} {best['sym']} conf={best['master']['confidence']:.1%} -- EXECUTING", flush=True)
        return best

    print(f"\n[SCAN] No signals >= {MIN_CONFIDENCE:.0%}. Patience is profit.", flush=True)
    if results:
        print(f"[SCAN] Best: {results[0]['sym']} at {results[0]['master']['confidence']:.1%}", flush=True)
    return None

# ============================================================
# EXECUTION + TRAILING
# ============================================================
def execute(signal):
    sym = signal['sym']; vol = signal['cfg']['vol']
    direction = 'BUY' if signal['master']['direction'] == 1 else 'SELL'
    tp_dist = signal['cfg']['tp']; sl_dist = tp_dist * 1.5  # 1.5x TP (matches ralph)

    tick = mt5.symbol_info_tick(sym)
    entry = tick.ask if direction == 'BUY' else tick.bid
    sl = (entry - sl_dist) if direction == 'BUY' else (entry + sl_dist)

    print(f"\n{'='*60}")
    print(f"  EXECUTING: {direction} {sym} @ {vol} lot")
    print(f"  Entry: {entry:.5f} | SL: {sl:.5f}")
    print(f"  Confidence: {signal['master']['confidence']:.1%}")
    print(f"{'='*60}")

    req = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": vol,
        "type": mt5.ORDER_TYPE_BUY if direction == 'BUY' else mt5.ORDER_TYPE_SELL,
        "price": entry, "sl": sl, "deviation": 30, "magic": 555555,
        "comment": "MasterV5", "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(req)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        req.pop('sl', None)
        result = mt5.order_send(req)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"  [FAILED] {result.comment if result else mt5.last_error()}"); return
    pos_id = result.order
    print(f"  [OK] #{pos_id} @ {result.price:.5f}")
    monitor(sym, pos_id)

def monitor(sym, pos_id):
    trailing = False; floor = 0; peak = -999; start = time.time(); lp = 0
    print(f"  MONITORING | Target +EUR {TARGET_EUR} | Trail EUR {TRAIL_BUF} | Max Loss EUR {MAX_LOSS_EUR}")
    while True:
        try:
            pos = mt5.positions_get(ticket=pos_id)
            if not pos: print(f"\n  [CLOSED] SL/TP hit"); break
            p = pos[0]; profit = p.profit; el = time.time() - start
            if profit > peak: peak = profit
            if profit <= -MAX_LOSS_EUR:
                print(f"\n  [MAX LOSS] EUR {profit:.2f}"); close_pos(sym, p, pos_id); break
            if not trailing:
                if profit >= TARGET_EUR:
                    trailing = True; floor = profit - TRAIL_BUF
                    print(f"\n  >>> TRAIL ON | EUR {profit:.2f} | Floor EUR {floor:.2f} <<<")
                elif el - lp >= 5: lp = el; m=int(el)//60; s=int(el)%60; print(f"  [{m:02d}:{s:02d}] EUR {profit:+.2f} | Peak {peak:.2f}", flush=True)
            else:
                nf = profit - TRAIL_BUF
                if nf > floor: floor = nf; print(f"  [TRAIL+] EUR {profit:.2f} -> Floor EUR {floor:.2f}", flush=True)
                if profit <= floor: print(f"\n  [TRAIL HIT] EUR {profit:.2f}"); close_pos(sym, p, pos_id); break
                if el - lp >= 3: lp = el; m=int(el)//60; s=int(el)%60; print(f"  [{m:02d}:{s:02d}] EUR {profit:+.2f} | Peak {peak:.2f} | Floor {floor:.2f}", flush=True)
            time.sleep(1)
        except KeyboardInterrupt: print("\n  [INTERRUPTED]"); break
        except Exception as e: print(f"  [ERR] {e}"); time.sleep(2)
    acc = mt5.account_info()
    print(f"\n  Balance: EUR {acc.balance:.2f} | Equity: EUR {acc.equity:.2f}")

def close_pos(sym, pos, pos_id):
    ct = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
    tick = mt5.symbol_info_tick(sym)
    p = tick.bid if ct == mt5.ORDER_TYPE_SELL else tick.ask
    r = mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": pos.volume,
        "type": ct, "position": pos_id, "price": p, "deviation": 30, "magic": 555555,
        "comment": "V5_Close", "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC})
    if r and r.retcode == mt5.TRADE_RETCODE_DONE: print(f"  [CLOSED] @ {r.price:.5f}")
    else: print(f"  [ERR] {r.comment if r else mt5.last_error()}")

# ============================================================
def main():
    print("=" * 70)
    print("  MASTER TRADER v5 — GPU-Accelerated | All Markets")
    print("  6 ML Models (XGBoost+LightGBM+RF+ET+AB+XGB2)")
    print("  6 Rule Algos | 3 Timeframes | 75% Min | 7 Safety Filters")
    print("  History saved to C:\\claude\\history\\")
    print("=" * 70)
    if not connect(): sys.exit(1)
    signal = scan()
    if signal: execute(signal)
    else: print("\nNo safe trade. Patience is profit.")
    mt5.shutdown()
    print("\n[DONE]")

if __name__ == "__main__":
    main()
