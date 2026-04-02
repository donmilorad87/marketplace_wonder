"""
TRAINER — Heavy Learning Script (Run every 15 days)
=====================================================
Downloads 1 year of data for ALL instruments across ALL timeframes.
Trains ALL ML models, neural networks, strategy selectors.
Stores everything in knowledge.db so Ralph can load it instantly.

Usage:
  python trainer.py              # train all enabled instruments
  python trainer.py BTCUSD,ETHUSD  # train specific instruments

Takes 10-30 minutes depending on instrument count.
After training, Ralph loads everything from DB in ~5 seconds.
"""

import warnings
warnings.filterwarnings('ignore')

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
import time
from datetime import datetime

# ML
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import torch

try:
    import torch_directml
    DEVICE = torch_directml.device()
except:
    DEVICE = torch.device('cpu')

# Our modules
sys.path.insert(0, r"C:\claude")
import knowledge_db as kb
from master_trader_v5 import (
    compute_features, label_data, train_ml,
    algo_mean_reversion, algo_momentum, algo_volume, algo_trend,
    algo_sr, algo_ichimoku, algo_vwap_reversion, algo_hurst_regime,
    algo_ofi, algo_entropy, algo_vol_regime, algo_divergence,
    algo_session, is_market_open, LOOKFORWARD
)
from neural_brain import PricePredictor, extract_price_features, create_sequences
from tcn_model import TradingTCN, prepare_tcn_features, create_tcn_labels, N_FEATURES as TCN_FEATURES
from strategy_selector import ALL_STRATEGIES, backtest_strategy, build_strategy_features
from backtester import backtest_recent

# ============================================================
# CONFIG
# ============================================================
from mt5_config import get_account as _get_mt5_acct
_acct = _get_mt5_acct()
MT5_PATH = _acct['mt5_path']
MT5_LOGIN = int(_acct['mt5_login'])
MT5_PASSWORD = _acct['mt5_password']
MT5_SERVER = _acct['mt5_server']

MODELS_DB = r"C:\claude\knowledge.db"
MODELS_DIR = r"C:\claude\models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Timeframes and data amounts (1 year where possible)
TIMEFRAMES = {
    'M1': (mt5.TIMEFRAME_M1, 50000),      # ~1 month
    'M5': (mt5.TIMEFRAME_M5, 60000),       # ~7 months
    'M15': (mt5.TIMEFRAME_M15, 35000),     # ~1 year
    'M30': (mt5.TIMEFRAME_M30, 20000),     # ~1 year
    'H1': (mt5.TIMEFRAME_H1, 12000),       # ~1.5 years
    'H4': (mt5.TIMEFRAME_H4, 6000),        # ~3 years
    'D1': (mt5.TIMEFRAME_D1, 500),         # ~2 years
    'W1': (mt5.TIMEFRAME_W1, 200),         # ~4 years
}

LOG_FILE = r"C:\claude\trainer_log.txt"


def log(msg):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, 'a') as f:
            f.write(line + '\n')
    except:
        pass


def connect():
    if not mt5.initialize(path=MT5_PATH):
        log(f"[ERR] MT5 init failed"); return False
    if not mt5.login(MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER):
        log(f"[ERR] MT5 login failed"); return False
    acc = mt5.account_info()
    log(f"[OK] Connected | Balance: EUR {acc.balance:.2f}")
    return True


def load_instrument_list():
    """Load enabled instruments from list.txt"""
    instruments = {}
    try:
        with open(r'C:\claude\list.txt', 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'): continue
                parts = line.split(',')
                if len(parts) < 5: continue
                status, sym, cat, vol, tp = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip(), parts[4].strip()
                if status == 'enabled':
                    instruments[sym] = {'vol': float(vol), 'tp': float(tp), 'category': cat}
    except:
        pass
    return instruments


def download_all_data(symbol):
    """Download ALL timeframes for a symbol. Returns dict of DataFrames."""
    data = {}
    for tf_name, (tf, count) in TIMEFRAMES.items():
        for attempt in range(3):
            try:
                rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
                if rates is not None and len(rates) > 100:
                    df = pd.DataFrame(rates)
                    df['time'] = pd.to_datetime(df['time'], unit='s')
                    df.set_index('time', inplace=True)
                    data[tf_name] = df
                    break
            except:
                time.sleep(1)
    return data


def train_instrument(sym, cfg, data):
    """Train ALL models for one instrument. Returns trained models dict."""
    log(f"\n{'='*50}")
    log(f"  TRAINING: {sym}")
    log(f"{'='*50}")

    df_m5 = data.get('M5')
    if df_m5 is None or len(df_m5) < 1000:
        log(f"  [SKIP] No M5 data for {sym}")
        return None

    models = {}
    start_time = time.time()

    # === 1. Compute features (M5 + H1/H4 context) ===
    log(f"  [1/6] Computing features ({len(df_m5)} M5 bars + higher TF context)...")
    feat_m5 = compute_features(df_m5)

    # Add higher TF trend context as extra features (multi-TF training)
    # M15, M30, H1, H4, D1 all provide context that M5 alone misses
    for tf_name, tf_df in [('M15', data.get('M15')), ('M30', data.get('M30')),
                            ('H1', data.get('H1')), ('H4', data.get('H4')),
                            ('D1', data.get('D1'))]:
        if tf_df is not None and len(tf_df) > 50:
            try:
                tf_feat = compute_features(tf_df)
                # Resample higher TF features to M5 index (forward fill)
                for col in ['d_sma20', 'd_sma50', 'rsi14', 'macd_hist', 'atr_pct']:
                    if col in tf_feat.columns:
                        resampled = tf_feat[col].reindex(feat_m5.index, method='ffill')
                        feat_m5[f'{tf_name}_{col}'] = resampled
            except:
                pass

    y_m5 = label_data(df_m5, cfg['tp'], LOOKFORWARD)

    mask = ~feat_m5.isna().any(axis=1)
    X = feat_m5[mask].values
    yy = y_m5[mask.values]
    X = np.nan_to_num(X[:-LOOKFORWARD], nan=0.0, posinf=0.0, neginf=0.0)
    yy = yy[:len(X)]

    if len(X) < 1000:
        log(f"  [SKIP] Only {len(X)} clean samples")
        return None

    # Walk-forward: train on 70%, validate on next 15%, test on last 15%
    sp = int(len(X) * 0.70)
    vp = int(len(X) * 0.85)

    # === 2. Train tree models ===
    log(f"  [2/6] Training XGBoost + LightGBM + RF on {sp} samples...")

    label_map = {-1: 0, 0: 1, 1: 2}
    inv_map = {0: -1, 1: 0, 2: 1}
    y_xgb = np.array([label_map[v] for v in yy])

    # XGBoost
    xgb_model = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.03,
                                    tree_method='hist', eval_metric='mlogloss',
                                    subsample=0.8, colsample_bytree=0.8,
                                    reg_alpha=0.1, reg_lambda=1.0,
                                    min_child_weight=5,
                                    random_state=42, n_jobs=-1, verbosity=0)
    xgb_model.fit(X[:sp], y_xgb[:sp])
    xgb_acc = (xgb_model.predict(X[sp:]) == y_xgb[sp:]).mean()
    models['XGB'] = {'model': xgb_model, 'acc': float(xgb_acc), 'type': 'xgb'}
    log(f"    XGB: acc={xgb_acc:.1%}")

    # LightGBM
    lgb_model = lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.03,
                                    num_leaves=63, min_child_samples=10,
                                    subsample=0.8, colsample_bytree=0.8,
                                    reg_alpha=0.1, reg_lambda=1.0,
                                    random_state=42, n_jobs=-1, verbose=-1)
    lgb_model.fit(X[:sp], yy[:sp])
    lgb_acc = (lgb_model.predict(X[sp:]) == yy[sp:]).mean()
    models['LGB'] = {'model': lgb_model, 'acc': float(lgb_acc), 'type': 'sklearn'}
    log(f"    LGB: acc={lgb_acc:.1%}")

    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=15,
                                       class_weight='balanced', random_state=42, n_jobs=-1)
    rf_model.fit(X[:sp], yy[:sp])
    rf_acc = (rf_model.predict(X[sp:]) == yy[sp:]).mean()
    models['RF'] = {'model': rf_model, 'acc': float(rf_acc), 'type': 'sklearn'}
    log(f"    RF:  acc={rf_acc:.1%}")

    # === 3. Train Neural Brain (Transformer) ===
    log(f"  [3/6] Training Neural Brain (Transformer, GPU)...")
    try:
        features = extract_price_features(df_m5)
        seqs, labels = create_sequences(features, df_m5['close'].values, seq_len=32)
        if seqs is not None and len(seqs) > 1000:
            if len(seqs) > 10000:
                seqs = seqs[-10000:]
                labels = labels[-10000:]
            brain_split = int(len(seqs) * 0.85)

            brain_model = PricePredictor(n_features=20, seq_len=32, hidden=64).to(DEVICE)
            optimizer = torch.optim.Adam(brain_model.parameters(), lr=0.0005, weight_decay=1e-4)

            counts = np.bincount(labels[:brain_split], minlength=3).astype(float)
            counts[counts == 0] = 1
            weights = torch.FloatTensor((1.0 / counts) / (1.0 / counts).sum() * 3).to(DEVICE)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

            X_tr = torch.FloatTensor(seqs[:brain_split]).to(DEVICE)
            y_tr = torch.LongTensor(labels[:brain_split]).to(DEVICE)
            X_te = torch.FloatTensor(seqs[brain_split:]).to(DEVICE)

            dataset = torch.utils.data.TensorDataset(X_tr, y_tr)
            loader = torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=True)

            brain_model.train()
            for epoch in range(15):
                for xb, yb in loader:
                    optimizer.zero_grad()
                    out = brain_model(xb)
                    loss = loss_fn(out, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain_model.parameters(), 1.0)
                    optimizer.step()

            brain_model.eval()
            with torch.no_grad():
                preds = brain_model(X_te).argmax(dim=1).cpu().numpy()
                brain_acc = (preds == labels[brain_split:]).mean()

            # Save state dict
            brain_state = brain_model.cpu().state_dict()
            models['BRAIN'] = {'state_dict': brain_state, 'acc': float(brain_acc), 'type': 'torch'}
            log(f"    BRAIN: acc={brain_acc:.1%}")
        else:
            log(f"    BRAIN: skipped (not enough sequences)")
    except Exception as e:
        log(f"    BRAIN: failed ({e})")

    # === 4. Train TCN ===
    log(f"  [4/6] Training TCN (Temporal Conv Network, GPU)...")
    try:
        tcn_X, _ = prepare_tcn_features(df_m5)
        tcn_y = create_tcn_labels(df_m5['close'].values)
        if tcn_X is not None and tcn_y is not None and len(tcn_X) > 1000:
            tcn_split = int(len(tcn_X) * 0.85)

            tcn_model = TradingTCN(TCN_FEATURES).to(DEVICE)
            tcn_opt = torch.optim.Adam(tcn_model.parameters(), lr=0.001, weight_decay=1e-4)

            tcn_counts = np.bincount(tcn_y[:tcn_split], minlength=3).astype(float)
            tcn_counts[tcn_counts == 0] = 1
            tcn_weights = torch.FloatTensor((1.0 / tcn_counts) / (1.0 / tcn_counts).sum() * 3).to(DEVICE)
            tcn_loss = torch.nn.CrossEntropyLoss(weight=tcn_weights)

            tcn_Xtr = torch.FloatTensor(tcn_X[:tcn_split]).to(DEVICE)
            tcn_ytr = torch.LongTensor(tcn_y[:tcn_split]).to(DEVICE)
            tcn_Xte = torch.FloatTensor(tcn_X[tcn_split:]).to(DEVICE)

            tcn_ds = torch.utils.data.TensorDataset(tcn_Xtr, tcn_ytr)
            tcn_loader = torch.utils.data.DataLoader(tcn_ds, batch_size=1024, shuffle=True)

            tcn_model.train()
            for epoch in range(15):
                for xb, yb in tcn_loader:
                    tcn_opt.zero_grad()
                    out = tcn_model(xb)
                    loss = tcn_loss(out, yb)
                    loss.backward()
                    tcn_opt.step()

            tcn_model.eval()
            with torch.no_grad():
                tcn_preds = tcn_model(tcn_Xte).argmax(dim=1).cpu().numpy()
                tcn_acc = (tcn_preds == tcn_y[tcn_split:]).mean()

            tcn_state = tcn_model.cpu().state_dict()
            models['TCN'] = {'state_dict': tcn_state, 'acc': float(tcn_acc), 'type': 'torch'}
            log(f"    TCN: acc={tcn_acc:.1%}")
        else:
            log(f"    TCN: skipped (not enough data)")
    except Exception as e:
        log(f"    TCN: failed ({e})")

    # === 5. Strategy selector ===
    log(f"  [5/6] Training Strategy Selector...")
    try:
        from sklearn.ensemble import GradientBoostingClassifier

        feat_clean = feat_m5[mask].reset_index(drop=True)
        strategy_results = {}
        for name, func in ALL_STRATEGIES.items():
            wr, results = backtest_strategy(func, feat_clean, df_m5['close'].values)
            strategy_results[name] = results

        # Build training data
        strategy_names = list(ALL_STRATEGIES.keys())
        ss_X, ss_y = [], []
        all_indices = set()
        for name, results in strategy_results.items():
            for r in results: all_indices.add(r['index'])

        for idx in sorted(all_indices):
            if idx >= len(feat_clean): continue
            try:
                feat = feat_clean.iloc[idx].to_dict()
                x = build_strategy_features(feat)
                x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
                best = -1
                for i, name in enumerate(strategy_names):
                    for r in strategy_results[name]:
                        if r['index'] == idx and r['won']:
                            best = i; break
                    if best >= 0: break
                ss_X.append(x); ss_y.append(best)
            except:
                continue

        if len(ss_X) > 100:
            ss_X = np.array(ss_X); ss_y = np.array(ss_y)
            ss_split = int(len(ss_X) * 0.8)
            ss_model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
            ss_model.fit(ss_X[:ss_split], ss_y[:ss_split])
            ss_acc = (ss_model.predict(ss_X[ss_split:]) == ss_y[ss_split:]).mean()
            models['STRAT'] = {'model': ss_model, 'acc': float(ss_acc), 'type': 'sklearn', 'names': strategy_names}
            log(f"    STRAT: acc={ss_acc:.1%}")
        else:
            log(f"    STRAT: skipped (not enough data)")
    except Exception as e:
        log(f"    STRAT: failed ({e})")

    # === 6. Store feature stats for normalization ===
    log(f"  [6/6] Saving feature statistics...")
    models['_feature_cols'] = list(feat_m5.columns)
    models['_latest_features'] = feat_m5[mask].iloc[-1].to_dict()
    models['_train_samples'] = len(X)
    models['_train_date'] = datetime.utcnow().isoformat()

    elapsed = time.time() - start_time
    avg_acc = np.mean([m['acc'] for m in models.values() if isinstance(m, dict) and 'acc' in m])
    log(f"  DONE: {sym} | {len(models)-3} models | avgAcc={avg_acc:.1%} | {elapsed:.0f}s")

    return models


def save_all_models(symbol, models):
    """Save all trained models to a single pickle file + DB metadata"""
    # Separate torch models (save state_dict) from sklearn (pickle whole model)
    save_data = {}
    for name, m in models.items():
        if isinstance(m, dict) and m.get('type') == 'torch':
            save_data[name] = {'state_dict': m['state_dict'], 'acc': m['acc'], 'type': 'torch'}
        elif isinstance(m, dict) and m.get('type') in ('sklearn', 'xgb'):
            save_data[name] = m
        elif isinstance(m, str) or isinstance(m, list) or isinstance(m, dict):
            save_data[name] = m

    path = os.path.join(MODELS_DIR, f"{symbol}_trained.pkl")
    with open(path, 'wb') as f:
        pickle.dump(save_data, f)

    log(f"  Saved to {path} ({os.path.getsize(path) / 1024:.0f} KB)")


def main():
    log("\n" + "=" * 60)
    log("  TRAINER — Full Learning Pipeline")
    log("  Downloads 1 year data | Trains ALL models | Stores in DB")
    log("=" * 60)

    if not connect():
        sys.exit(1)

    # Parse args
    filter_pairs = None
    if len(sys.argv) > 1:
        filter_pairs = [p.strip().upper() for p in sys.argv[1].split(',')]

    instruments = load_instrument_list()
    if filter_pairs:
        instruments = {k: v for k, v in instruments.items() if k in filter_pairs}

    # Train ALL requested instruments (uses historical data, doesn't need live market)
    active = instruments
    log(f"  Instruments to train: {len(active)}")
    for sym in active:
        log(f"    - {sym}")

    total_start = time.time()
    trained = 0
    _phase1_data = {}  # store downloaded data for Phase 2 reuse

    # When training ALL: skip fully trained (model exists + < 30 days), train everything else
    skip_recent = (filter_pairs is None)  # only skip when "Train ALL", not explicit single
    skipped = 0
    needs_training = 0

    for idx, (sym, cfg) in enumerate(active.items(), 1):
        model_path = os.path.join(MODELS_DIR, f"{sym}_trained.pkl")
        has_model = os.path.exists(model_path)

        if skip_recent and has_model:
            age_days = (time.time() - os.path.getmtime(model_path)) / 86400
            if age_days < 30:
                log(f"  [{idx}/{len(active)}] SKIP {sym} — fully trained {age_days:.0f}d ago")
                skipped += 1
                continue

        # This instrument needs training (no model OR model > 30 days old)
        needs_training += 1
        reason = "no model" if not has_model else f"model {(time.time() - os.path.getmtime(model_path)) / 86400:.0f}d old"
        log(f"\n[{idx}/{len(active)}] TRAINING {sym} ({reason})")
        log(f"  Downloading data...")

        # Download all timeframes
        data = download_all_data(sym)
        tf_summary = " | ".join([f"{k}:{len(v)}" for k, v in data.items()])
        log(f"  Downloaded: {tf_summary}")

        # Store for Phase 2 reuse
        _phase1_data[sym] = data

        # Phase 1: Train ML models
        models = train_instrument(sym, cfg, data)
        if models:
            save_all_models(sym, models)
            trained += 1

    log(f"\n  Phase 1 done: {trained} trained, {skipped} skipped (fully trained), {len(active) - trained - skipped} failed")

    # ============================================================
    # PHASE 2: Optimize per-instrument parameters
    # ============================================================
    log(f"\n{'='*60}")
    log(f"  PHASE 2: OPTIMIZING PARAMETERS")
    log(f"  Comparing confidence with real price movements...")
    log(f"{'='*60}")

    from instrument_optimizer import analyze_instrument, save_instrument_params, init_instrument_params_table
    init_instrument_params_table()

    optimized = 0
    for idx, (sym, cfg) in enumerate(active.items(), 1):
        # Skip if fully trained and Phase 1 skipped it
        if sym not in _phase1_data and skip_recent:
            model_path = os.path.join(MODELS_DIR, f"{sym}_trained.pkl")
            if os.path.exists(model_path):
                age_days = (time.time() - os.path.getmtime(model_path)) / 86400
                if age_days < 30:
                    log(f"  [{idx}/{len(active)}] SKIP optimizing {sym} — fully trained")
                    continue
        log(f"\n[{idx}/{len(active)}] Optimizing {sym}...")

        # Reuse M5 data from Phase 1 if available
        if sym in _phase1_data and 'M5' in _phase1_data[sym]:
            df_m5 = _phase1_data[sym]['M5']
            log(f"  Reusing Phase 1 M5 data ({len(df_m5)} bars)")
        else:
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 50000)
            if rates is None or len(rates) < 1000:
                log(f"  SKIP: not enough M5 data"); continue
            df_m5 = pd.DataFrame(rates)
            df_m5['time'] = pd.to_datetime(df_m5['time'], unit='s')
            df_m5.set_index('time', inplace=True)

        # Download H1 data for daily move estimation
        df_h1 = None
        if sym in _phase1_data and 'H1' in _phase1_data[sym]:
            df_h1 = _phase1_data[sym]['H1']
            log(f"  Reusing Phase 1 H1 data ({len(df_h1)} bars)")
        else:
            h1_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 5000)
            if h1_rates is not None and len(h1_rates) > 50:
                df_h1 = pd.DataFrame(h1_rates)
                df_h1['time'] = pd.to_datetime(df_h1['time'], unit='s')
                df_h1.set_index('time', inplace=True)
                log(f"  Downloaded H1 data ({len(df_h1)} bars)")

        try:
            results = analyze_instrument(sym, df_m5, df_h1=df_h1)
            save_instrument_params(sym, results)
            optimized += 1
            log(f"  OPTIMIZED: {sym} | conf={results['optimal_confidence']:.0%} | TP={results['optimal_tp']:.5f} | regime={results['regime']}")
        except Exception as e:
            log(f"  FAILED: {sym} | {e}")

    total_elapsed = time.time() - total_start
    log(f"\n{'='*60}")
    log(f"  ALL COMPLETE")
    log(f"  Phase 1: Trained {trained}/{len(active)} ML models")
    log(f"  Phase 2: Optimized {optimized}/{len(active)} instrument params")
    log(f"  Total time: {total_elapsed/60:.1f} minutes")
    log(f"  Models: {MODELS_DIR}")
    log(f"  Next training: in 15 days")
    log(f"{'='*60}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
