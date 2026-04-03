"""
RALPH WIGGUM v5 — 1% Daily Target Trading Watchdog
=====================================================
"I'm helping!"

Scans 30 instruments every 60s. Opens the HIGHEST confidence signal.
While positions are open, keeps scanning — if another instrument qualifies,
opens that too. NEVER opens 2 positions on the same instrument.
Daily target: 1% of balance. When reached, closes all and sleeps until midnight.
If a trade loses, keeps scanning to recover and still hit the daily target.

Usage:
  python ralph_wiggum.py                    # scan all enabled
  python ralph_wiggum.py BTCUSD,ETHUSD      # scan specific
  python ralph_wiggum.py BTCUSD no_logging  # silent mode
"""

import warnings
warnings.filterwarnings('ignore')

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pickle
import json as _json
import time, sys, os
from datetime import datetime, timedelta
import torch

try:
    import torch_directml
    DEVICE = torch_directml.device()
except:
    DEVICE = torch.device('cpu')

sys.path.insert(0, r"C:\claude")
import knowledge_db as kb
from master_trader_v5 import (
    connect, compute_features, is_market_open, is_market_opening_closing,
    load_instrument_list, compute_master, check_safety,
    algo_mean_reversion, algo_momentum, algo_volume, algo_trend,
    algo_sr, algo_ichimoku, algo_vwap_reversion, algo_hurst_regime,
    algo_ofi, algo_entropy, algo_vol_regime, algo_divergence, algo_session,
    MIN_CONFIDENCE, MIN_ML_AGREE, MIN_TF_AGREE, MIN_ML_ACCURACY, LOOKFORWARD
)
from neural_brain import PricePredictor, extract_price_features
from tcn_model import TradingTCN, prepare_tcn_features, N_FEATURES as TCN_FEATURES
from strategy_selector import ALL_STRATEGIES, build_strategy_features
from monte_carlo import get_mc_signal
from smc_algo import compute_smc_multi_tf
from btc_algos import compute_btc_score
from news_sentiment import record_news_sentiment, get_news_score
from backtester import backtest_recent
from visual_analyzer import analyze_visual, get_visual_confidence
import decision_table as dt
import scan_recorder as sr
from scan_recorder import get_volume, get_param
from instrument_optimizer import get_instrument_params
from m1_precision import get_combined_micro_score

# ============================================================
# CONFIG
# ============================================================
LOG_FILE = r"C:\claude\ralph_log.txt"
SESSION_FILE = r"C:\claude\session.md"
MODELS_DIR = r"C:\claude\models"

FILTER_PAIRS = None
NO_LOGGING = False
for arg in sys.argv[1:]:
    if arg.lower() == 'no_logging':
        NO_LOGGING = True
    else:
        FILTER_PAIRS = [p.strip().upper() for p in arg.split(',')]

def load_params():
    """Load all params from DB — called at start of each cycle"""
    return {
        'SCAN_INTERVAL': get_param('SCAN_INTERVAL', 60),
        'BG_SCAN_INTERVAL': get_param('BG_SCAN_INTERVAL', 60),
        'TARGET_EUR': get_param('TARGET_EUR', 0.50),
        'TRAIL_BUF': get_param('TRAIL_BUF', 0.25),
        'MAX_LOSS_EUR': get_param('MAX_LOSS_EUR', 3.0),
        'MIN_EQUITY': 1.0,  # hardcoded minimum — almost never stops
        'SL_MULTIPLIER': get_param('SL_MULTIPLIER', 1.5),
    }

# Initial load
P = load_params()

STATE = "IDLE"

# ============================================================
# LOGGING
# ============================================================
def set_state(s):
    global STATE; STATE = s

_original_stdout = sys.__stdout__

def log(msg, level="INFO"):
    if NO_LOGGING: return
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    syms = {"INFO":"  ","SCAN":">>","TRADE":"$$","OPEN":"++","CLOSE":"--",
            "TRAIL":"~~","WARN":"!!","ERR":"XX","WAIT":"..","BG":"**","RANK":"##"}
    line = f"[{ts}] [{STATE:10s}] {syms.get(level,'  ')} {msg}"
    # Write to log file
    try:
        with open(LOG_FILE, 'a') as f:
            f.write(line + '\n'); f.flush()
    except: pass
    # Also write to stdout (captured by process_manager when started from web)
    try:
        _original_stdout.write(line + '\n')
        _original_stdout.flush()
    except: pass

def log_account():
    acc = mt5.account_info()
    if acc: log(f"Balance: EUR {acc.balance:.2f} | Equity: EUR {acc.equity:.2f} | Free: EUR {acc.margin_free:.2f}")

# ============================================================
# LOAD PRE-TRAINED MODELS INTO RAM (one time on startup)
# ============================================================
LOADED_MODELS = {}  # symbol -> {model_name -> model_object}

def load_all_models(instruments):
    """Load all pre-trained models from disk into RAM"""
    global LOADED_MODELS
    log("Loading pre-trained models into RAM...")

    for sym in instruments:
        path = os.path.join(MODELS_DIR, f"{sym}_trained.pkl")
        if not os.path.exists(path):
            log(f"  {sym}: no trained model found — run trainer.py first", "WARN")
            continue

        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)

            models = {}
            for name, m in data.items():
                if name.startswith('_'):
                    models[name] = m  # metadata
                    continue
                if isinstance(m, dict):
                    if m.get('type') == 'torch' and 'state_dict' in m:
                        # Reconstruct PyTorch model
                        if name == 'BRAIN':
                            model = PricePredictor(n_features=20, seq_len=32, hidden=64)
                            model.load_state_dict(m['state_dict'])
                            model.to(DEVICE).eval()
                            models[name] = {'model': model, 'acc': m['acc']}
                        elif name == 'TCN':
                            model = TradingTCN(TCN_FEATURES)
                            model.load_state_dict(m['state_dict'])
                            model.to(DEVICE).eval()
                            models[name] = {'model': model, 'acc': m['acc']}
                    elif 'model' in m:
                        models[name] = m  # sklearn/xgb model already loaded

            LOADED_MODELS[sym] = models
            n_models = sum(1 for k in models if not k.startswith('_'))
            age_str = ""
            if '_train_date' in models:
                try:
                    train_dt = datetime.fromisoformat(models['_train_date'])
                    age = (datetime.utcnow() - train_dt).days
                    age_str = f" ({age}d old)"
                except: pass
            log(f"  {sym}: {n_models} models loaded{age_str}")
        except Exception as e:
            log(f"  {sym}: load failed ({e})", "ERR")

    log(f"Total: {len(LOADED_MODELS)} instruments ready in RAM")

# ============================================================
# FAST SCAN (no training, just predict from loaded models)
# ============================================================
def fast_scan(instruments):
    """Download latest candles + predict from pre-loaded models. FAST."""
    set_state("SCANNING")

    active = {k: v for k, v in instruments.items() if is_market_open(k)}
    if FILTER_PAIRS:
        active = {k: v for k, v in active.items() if k in FILTER_PAIRS}

    if not active:
        log("No markets open", "WAIT"); return []

    # Fetch news once per scan
    try:
        nc, ns = record_news_sentiment()
        if nc > 0:
            d = "BULLISH" if ns > 0 else "BEARISH" if ns < 0 else "NEUTRAL"
            log(f"[NEWS] {nc} headlines | {d} ({ns:+.1f})")
    except: pass

    results = []

    # Update algo accuracy — check past predictions against current prices
    for sym_check in active:
        try:
            kb.update_algo_outcomes(sym_check, lookback_hours=4)
        except: pass

    for sym, cfg in active.items():
        # Override volume/TP from DB settings (editable via /settings page)
        db_vol = get_volume(sym)
        if db_vol:
            cfg = dict(cfg)
            cfg['vol'] = db_vol['vol']
            cfg['tp'] = db_vol['tp']

        # Per-instrument params — instrument MUST have params in DB to trade
        inst_params = get_instrument_params(sym)
        if not inst_params:
            log(f"  {sym}: NOT TRAINED — run training first. Skipping.", "WARN")
            continue

        # All params from per-instrument optimization (no global fallbacks)
        cfg['tp'] = inst_params['optimal_tp']
        cfg['_min_confidence'] = inst_params.get('min_confidence', 0.20)
        cfg['_min_ml_agree'] = inst_params.get('min_ml_agree', 2)
        cfg['_min_tf_agree'] = inst_params.get('min_tf_agree', 2)
        cfg['_min_ml_accuracy'] = inst_params.get('min_ml_accuracy', 0.35)
        cfg['_best_algo'] = inst_params.get('best_algo', 'ALL')
        cfg['_worst_algo'] = inst_params.get('worst_algo', 'NONE')
        cfg['_sl_multiplier'] = inst_params.get('sl_multiplier', 1.5)
        cfg['_target_eur'] = inst_params.get('target_eur', 0.50)
        cfg['_trail_buf'] = inst_params.get('trail_buf', 0.25)
        cfg['_max_loss_eur'] = inst_params.get('max_loss_eur', 3.0)
        cfg['_min_equity'] = inst_params.get('min_equity', 1.0)

        # Check per-instrument equity requirement
        acc = mt5.account_info()
        if acc and acc.equity < cfg['_min_equity']:
            log(f"  {sym}: Equity EUR {acc.equity:.2f} < min EUR {cfg['_min_equity']:.2f} — skip", "WARN")
            continue

        # Skip worst trading hour
        worst_h = inst_params.get('worst_hour')
        if worst_h is not None:
            current_hour = datetime.utcnow().hour
            if current_hour == int(worst_h):
                log(f"  {sym}: Worst hour ({worst_h}:00 UTC) — skip", "WAIT")
                continue

        if sym not in LOADED_MODELS:
            # No pre-trained model — still scan with rule-based algos only
            pass

        models = LOADED_MODELS.get(sym, {})
        log(f"\n{'='*50}")
        log(f"  SCANNING: {sym}")
        log(f"{'='*50}")

        # Download ONLY latest M5 candles (fast — just 500 bars for features)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 500)
        if rates is None or len(rates) < 200:
            log(f"  {sym}: no M5 data", "WARN"); continue

        df_m5 = pd.DataFrame(rates)
        df_m5['time'] = pd.to_datetime(df_m5['time'], unit='s')
        df_m5.set_index('time', inplace=True)

        # Compute features on latest data
        feat = compute_features(df_m5)

        # Add multi-TF features (same as trainer: M15, M30, H1, H4, D1)
        for tf_name, tf_code, tf_bars in [('M15', mt5.TIMEFRAME_M15, 300), ('M30', mt5.TIMEFRAME_M30, 200),
                                           ('H1', mt5.TIMEFRAME_H1, 200), ('H4', mt5.TIMEFRAME_H4, 200),
                                           ('D1', mt5.TIMEFRAME_D1, 100)]:
            try:
                r = mt5.copy_rates_from_pos(sym, tf_code, 0, tf_bars)
                if r is not None and len(r) > 50:
                    tf_df = pd.DataFrame(r)
                    tf_df['time'] = pd.to_datetime(tf_df['time'], unit='s')
                    tf_df.set_index('time', inplace=True)
                    tf_feat = compute_features(tf_df)
                    for col in ['d_sma20', 'd_sma50', 'rsi14', 'macd_hist', 'atr_pct']:
                        if col in tf_feat.columns:
                            feat[f'{tf_name}_{col}'] = tf_feat[col].reindex(feat.index, method='ffill')
            except:
                pass

        mask = ~feat.isna().any(axis=1)
        if mask.sum() < 50:
            log(f"  {sym}: not enough clean features"); continue

        latest = feat[mask].iloc[-1].to_dict()
        X_latest = feat[mask].values[-1:]
        X_latest = np.nan_to_num(X_latest, nan=0.0, posinf=0.0, neginf=0.0)

        # === ML PREDICTIONS (from loaded models, instant) ===
        log(f"  --- ML Models ---")
        ml = {}
        label_map = {-1: 0, 0: 1, 1: 2}; inv_map = {0: -1, 1: 0, 2: 1}

        for name in ['XGB', 'LGB', 'RF']:
            if name not in models: continue
            m = models[name]
            try:
                mdl = m['model']
                if name == 'XGB':
                    pred_raw = int(mdl.predict(X_latest)[0])
                    pred = inv_map[pred_raw]
                    proba = mdl.predict_proba(X_latest)[0]
                    buy_p = float(proba[2]) if len(proba) > 2 else 0
                    sell_p = float(proba[0])
                else:
                    pred = int(mdl.predict(X_latest)[0])
                    proba = mdl.predict_proba(X_latest)[0]
                    cls = list(mdl.classes_)
                    buy_p = float(proba[cls.index(1)]) if 1 in cls else 0
                    sell_p = float(proba[cls.index(-1)]) if -1 in cls else 0
                ml[name] = {'acc': m['acc'], 'pred': pred, 'buy': buy_p, 'sell': sell_p}
                sig = {-1:'S', 0:'W', 1:'B'}[pred]
                log(f"    {name}: {sig} acc={m['acc']:.1%} B:{buy_p:.1%} S:{sell_p:.1%}")
            except: pass

        if not ml:
            log(f"  {sym}: no ML models worked"); continue

        avg_acc = np.mean([r['acc'] for r in ml.values()])

        # === NEURAL BRAIN (from loaded model, instant) ===
        log(f"  --- Neural Brain ---")
        brain_score = 0
        if 'BRAIN' in models:
            try:
                brain_mdl = models['BRAIN']['model']
                brain_features = extract_price_features(df_m5)
                if len(brain_features) >= 32:
                    x = torch.FloatTensor(brain_features[-32:]).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        proba = torch.softmax(brain_mdl(x), dim=1).cpu().numpy()[0]
                    brain_score = float(proba[2]) - float(proba[0])
                    d = 'UP' if brain_score > 0.05 else ('DOWN' if brain_score < -0.05 else 'FLAT')
                    log(f"    BRAIN: {d} conf={max(proba)*100:.1f}% score={brain_score:+.3f}")
            except: pass

        # === TCN (from loaded model, instant) ===
        log(f"  --- TCN ---")
        tcn_score = 0
        if 'TCN' in models:
            try:
                tcn_mdl = models['TCN']['model']
                tcn_X, _ = prepare_tcn_features(df_m5)
                if tcn_X is not None and len(tcn_X) > 0:
                    x = torch.FloatTensor(tcn_X[-1:]).to(DEVICE)
                    with torch.no_grad():
                        proba = torch.softmax(tcn_mdl(x), dim=1).cpu().numpy()[0]
                    tcn_score = float(proba[2]) - float(proba[0])
                    d = 'BUY' if tcn_score > 0 else ('SELL' if tcn_score < 0 else 'HOLD')
                    log(f"    TCN: {d} score={tcn_score:+.3f}")
            except: pass

        # === MULTI-TF ALIGNMENT (fast — just download H1, use existing M5) ===
        log(f"  --- Timeframes ---")
        tf_sig = {}
        for tf_name, tf_code in [('M5', mt5.TIMEFRAME_M5), ('H1', mt5.TIMEFRAME_H1), ('H4', mt5.TIMEFRAME_H4), ('D1', mt5.TIMEFRAME_D1)]:
            try:
                if tf_name == 'M5':
                    tf_df = df_m5
                else:
                    r = mt5.copy_rates_from_pos(sym, tf_code, 0, 200)
                    if r is None: tf_sig[tf_name] = 0; continue
                    tf_df = pd.DataFrame(r); tf_df['time'] = pd.to_datetime(tf_df['time'], unit='s'); tf_df.set_index('time', inplace=True)
                ft = compute_features(tf_df)
                lt = ft.dropna().iloc[-1]
                tf_sig[tf_name] = 1 if (lt['d_sma20'] > 0 and lt['roc10'] > 0) else (-1 if (lt['d_sma20'] < 0 and lt['roc10'] < 0) else 0)
            except:
                tf_sig[tf_name] = 0

        tf_str = " ".join([f"{k}:{'UP' if v>0 else 'DN' if v<0 else '--'}" for k,v in tf_sig.items()])
        log(f"    TF: {tf_str}")

        # === RULE-BASED ALGOS (instant — just compute from features) ===
        log(f"  --- Algorithms ---")
        is_crypto = cfg.get('category', '') in ('crypto', 'indices')
        master = compute_master(ml, latest, tf_sig, is_crypto, sym=sym)

        # Collect individual scores
        individual = {
            'MeanRev': algo_mean_reversion(latest), 'Momentum': algo_momentum(latest),
            'Trend': algo_trend(latest), 'S/R': algo_sr(latest),
            'Ichimoku': algo_ichimoku(latest), 'VWAP': algo_vwap_reversion(latest),
            'OFI': algo_ofi(latest), 'Divergence': algo_divergence(latest),
            'VolRegime': algo_vol_regime(latest),
        }
        active_algos = {k: v for k, v in individual.items() if abs(v) >= 0.1}
        if active_algos:
            parts = " ".join([f"{k}:{v:+.2f}" for k, v in sorted(active_algos.items(), key=lambda x: -abs(x[1]))])
            log(f"    ALGOS: {parts}")

        # === MONTE CARLO (fast — 1000 paths instead of 3000) ===
        log(f"  --- Monte Carlo ---")
        try:
            mc_score, mc_details = get_mc_signal(df_m5, cfg['tp'], cfg['tp']*1.5, n_sims=1000, n_steps=20)
            log(f"    MC: BUY_TP={mc_details.get('buy_tp_prob',0):.0%} SELL_TP={mc_details.get('sell_tp_prob',0):.0%} score={mc_score:+.3f}")
        except:
            mc_score = 0; mc_details = {}

        # === SMC (fast) ===
        log(f"  --- Smart Money ---")
        try:
            smc_score, smc_details = compute_smc_multi_tf(df_m5)
            if smc_score != 0:
                log(f"    SMC: phase={smc_details.get('phase','?')} score={smc_score:+.3f}")
        except:
            smc_score = 0; smc_details = {}

        # === BTC specific ===
        btc_score = 0
        if sym == 'BTCUSD':
            log(f"  --- BTC Algos ---")
            try:
                btc_score, btc_details = compute_btc_score(df_m5)
                active_btc = {k: v for k, v in btc_details.items() if abs(v) >= 0.2}
                if active_btc:
                    log(f"    BTC: {' '.join(f'{k}:{v:+.2f}' for k,v in active_btc.items())}")
            except:
                btc_details = {}

        # === NEWS per symbol ===
        try:
            news_score, news_details = get_news_score(sym, hours_back=6)
            if abs(news_score) > 0.1:
                log(f"    NEWS: {'BULLISH' if news_score>0 else 'BEARISH'} score={news_score:+.3f}")
        except:
            news_score = 0; news_details = {}

        # === STRATEGY SELECTOR (from loaded model) ===
        strat_name = 'none'; strat_score = 0
        if 'STRAT' in models:
            try:
                ss_mdl = models['STRAT']['model']
                ss_names = models['STRAT'].get('names', list(ALL_STRATEGIES.keys()))
                x = build_strategy_features(latest)
                x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
                pred = ss_mdl.predict(x)[0]
                proba = ss_mdl.predict_proba(x)[0]
                if pred >= 0 and pred < len(ss_names):
                    strat_name = ss_names[pred]
                    conf = proba[list(ss_mdl.classes_).index(pred)] if pred in ss_mdl.classes_ else 0
                    strat_func = ALL_STRATEGIES.get(strat_name)
                    strat_signal = strat_func(latest) if strat_func else 0
                    strat_score = strat_signal * conf * 0.5
                    log(f"    STRAT: best={strat_name} conf={conf:.1%} score={strat_score:+.3f}")
            except: pass

        # === EXCHANGE ORDER FLOW (Binance, Bybit, Coinbase) ===
        exflow_score = 0
        try:
            from exchange_flow import get_exchange_flow_score
            exflow = get_exchange_flow_score(sym, master['direction'])
            if exflow.get('available'):
                exflow_score = exflow['score']
                hm = exflow.get('heatmap', {})
                fl = exflow.get('flow', {})
                lq = exflow.get('liquidations', {})
                sw = exflow.get('sweeps', {})

                log(f"  --- Exchange Flow ({hm.get('exchanges',0)} exchanges) ---")
                log(f"    Heatmap: imb={hm.get('imbalance',0):+.3f} | walls: bid={hm.get('bid_walls',0)} ask={hm.get('ask_walls',0)}")
                log(f"    Flow: imb={fl.get('imbalance',0):+.3f} | whales={fl.get('whale_count',0)}")
                if fl.get('absorption'):
                    log(f"    ABSORPTION: {fl['absorption']['type']}")
                if lq.get('cascade'):
                    log(f"    CASCADE: {lq['cascade']}")
                if sw.get('detected'):
                    log(f"    SWEEP: {sw['type']}")
                log(f"    Score: {exflow_score:+.3f}")
        except:
            pass

        # === CONFIDENCE ADJUSTMENTS ===
        base_conf = master['confidence']

        # Brain adjusts confidence
        if abs(brain_score) > 0.1:
            b_dir = 1 if brain_score > 0 else -1
            if b_dir == master['direction']:
                master['confidence'] = min(master['confidence'] + abs(brain_score) * 0.10, 1.0)
            else:
                master['confidence'] = max(master['confidence'] - abs(brain_score) * 0.05, master['confidence'] * 0.7)

        # External boosts (capped +15%)
        boosts = [
            mc_score * 0.10 if abs(mc_score) > 0.1 else 0,
            tcn_score * 0.08 if abs(tcn_score) > 0.1 else 0,
            smc_score * 0.10 if abs(smc_score) > 0.1 else 0,
            news_score * 0.05 if abs(news_score) > 0.1 else 0,
            btc_score * 0.08 if abs(btc_score) > 0.1 else 0,
            strat_score * 0.08 if abs(strat_score) > 0.05 else 0,
            exflow_score * 0.10 if abs(exflow_score) > 0.05 else 0,  # exchange flow
        ]

        # Apply boosts/penalties (cap at +15% boost, never reduce below 50% of base)
        min_conf = base_conf * 0.5
        for b in boosts:
            if b != 0:
                if (b > 0) == (master['direction'] == 1):
                    master['confidence'] = min(master['confidence'] + abs(b), base_conf + 0.15)
                else:
                    master['confidence'] = max(master['confidence'] - abs(b) * 0.3, min_conf)

        # === SIMPLE EDGE: Trend + Pullback check (the most important signal) ===
        try:
            from simple_edge import simple_edge_signal
            se = simple_edge_signal(sym)
            if se['direction'] != 0:
                se_dir = 'BUY' if se['direction'] == 1 else 'SELL'
                log(f"  --- Simple Edge ---")
                log(f"    {se['signal']} conf={se['confidence']:.0%} | {se['reason']}")
                if se['pullback']:
                    log(f"    Entry: {se['pullback']['entry_quality']} | {' | '.join(se['pullback']['reasons'][:4])}")

                # If Simple Edge agrees with master direction → BIG confidence boost
                if se['direction'] == master['direction']:
                    boost = se['confidence'] * 0.20  # up to +20% boost
                    master['confidence'] = min(master['confidence'] + boost, 1.0)
                    log(f"    TREND CONFIRMS {sig} → +{boost:.0%} confidence", "SCAN")
                # If Simple Edge DISAGREES → reduce confidence
                elif se['direction'] == -master['direction']:
                    penalty = se['confidence'] * 0.15
                    master['confidence'] = max(master['confidence'] - penalty, 0.05)
                    log(f"    TREND OPPOSES {sig} → -{penalty:.0%} confidence", "WARN")
            else:
                log(f"  --- Simple Edge: {se['reason']} ---")
        except Exception as e:
            log(f"  Simple Edge failed: {e}", "WARN")

        # === SUMMARY ===
        sig = {-1:'SELL', 0:'WAIT', 1:'BUY'}[master['direction']]
        log(f"\n{'- '*25}")
        log(f"  RESULT: {sym} | {sig} | Confidence: {master['confidence']:.1%} | Base: {base_conf:.1%}")
        log(f"{'- '*25}")

        # Safety check
        passed, reasons = check_safety(sym, master, ml, tf_sig, latest, cfg)
        if passed:
            log(f"  SAFETY: ALL PASSED", "SCAN")
        else:
            # Log detailed breakdown when blocked
            log(f"  SAFETY: BLOCKED", "WARN")
            for reason in reasons:
                log(f"    X {reason}", "WARN")
            # Show algo agreement breakdown
            dir_s = {-1:'SELL', 0:'WAIT', 1:'BUY'}[master['direction']]
            agree = master.get('agreement', 0)
            active_n = master.get('active_algos', 0)
            log(f"    Direction: {dir_s} | Agreement: {agree:.0%} of {active_n} active algos", "WARN")
            # Show ML votes
            ml_votes = " ".join([f"{n}:{'B' if r['pred']==1 else 'S' if r['pred']==-1 else 'W'}({r['acc']:.0%})" for n, r in ml.items()])
            log(f"    ML: {ml_votes}", "WARN")
            # Show TF directions
            tf_str = " ".join([f"{k}:{'UP' if v>0 else 'DN' if v<0 else '--'}" for k, v in tf_sig.items()])
            log(f"    TF: {tf_str}", "WARN")
            # Show individual algo scores
            algo_parts = " ".join([f"{k}:{v:+.2f}" for k, v in sorted(individual.items(), key=lambda x: -abs(x[1])) if abs(v) >= 0.05])
            log(f"    Algos: {algo_parts}", "WARN")

        # Write decision table
        try:
            master['_passed'] = passed; master['_reasons'] = reasons
            acc_info = mt5.account_info()
            dt.write_decision_table(sym, master, ml, tf_sig, individual,
                mc_details=mc_details, smc_details=smc_details,
                news_details=news_details,
                account_info={'balance': acc_info.balance, 'equity': acc_info.equity} if acc_info else {})
        except: pass

        # Record to KB
        try:
            kb.record_scan(sym, master, ml, latest, passed, reasons)
        except: pass

        # Record algo predictions for accuracy tracking
        try:
            price_now = mt5.symbol_info_tick(sym).bid if mt5.symbol_info_tick(sym) else 0
            kb.record_algo_predictions(sym, individual, ml, tf_sig, price_now)
        except: pass

        results.append({
            'sym': sym, 'master': master, 'ml': ml, 'tf': tf_sig,
            'cfg': cfg, 'passed': passed, 'reasons': reasons,
            'avg_acc': avg_acc, 'individual': individual,
            'price': mt5.symbol_info_tick(sym).bid if mt5.symbol_info_tick(sym) else 0,
        })

    # Ranking
    if results:
        results.sort(key=lambda r: r['master']['confidence'], reverse=True)
        log(f"\n{'#'*50}", "RANK")
        log(f"  RANKING", "RANK")
        log(f"{'#'*50}", "RANK")
        for i, r in enumerate(results, 1):
            m = r['master']; s = {-1:'SELL', 0:'WAIT', 1:'BUY'}[m['direction']]
            st = ">>> TRADE <<<" if r['passed'] else "skip"
            log(f"  ================================================================", "RANK")
            log(f"  {i}. {r['sym']:8s} {s:5s} conf={m['confidence']:.1%} [{st}]", "RANK")
            log(f"  ================================================================", "RANK")

            # Show detailed breakdown for every instrument
            ind = r.get('individual', {})
            ml_d = r.get('ml', {})
            tf_d = r.get('tf', {})
            agree = m.get('agreement', 0)
            active_n = m.get('active_algos', 0)

            # ML models line
            ml_parts = []
            for n, v in ml_d.items():
                vote = 'BUY' if v['pred'] == 1 else 'SELL' if v['pred'] == -1 else 'WAIT'
                icon = '+' if (v['pred'] == m['direction']) else '-' if v['pred'] == -m['direction'] else '.'
                ml_parts.append(f"{icon}{n}={vote}({v['acc']:.0%})")
            log(f"     ML:    {' | '.join(ml_parts)}", "RANK")

            # Timeframes line
            tf_parts = []
            for tf_name, tf_val in tf_d.items():
                tf_dir = 'UP' if tf_val > 0 else 'DN' if tf_val < 0 else '--'
                icon = '+' if (tf_val > 0 and m['direction'] == 1) or (tf_val < 0 and m['direction'] == -1) else '-' if tf_val != 0 else '.'
                tf_parts.append(f"{icon}{tf_name}={tf_dir}")
            log(f"     TF:    {' | '.join(tf_parts)}", "RANK")

            # Algo scores — sorted by absolute value, show agree/disagree
            algo_parts = []
            for k, v in sorted(ind.items(), key=lambda x: -abs(x[1])):
                if abs(v) < 0.05: continue
                algo_dir = 'BUY' if v > 0 else 'SELL'
                icon = '+' if (v > 0 and m['direction'] == 1) or (v < 0 and m['direction'] == -1) else '-'
                algo_parts.append(f"{icon}{k}={algo_dir}({abs(v):.0%})")
            log(f"     Algos: {' | '.join(algo_parts)}", "RANK")

            # Agreement summary + learned weights
            try:
                learned = kb.get_algo_weights(r['sym'])
                if learned:
                    hot = [f"{k}:{w:.1f}" for k, w in sorted(learned.items(), key=lambda x: -x[1]) if w != 1.0]
                    if hot:
                        log(f"     Learned: {' | '.join(hot[:6])}", "RANK")
            except: pass
            log(f"     Score: {m['score']:+.4f} | Agreement: {agree:.0%} of {active_n} | Conf: {m['confidence']:.1%}", "RANK")

            # Block reasons if skipped
            if not r['passed'] and r['reasons']:
                for reason in r['reasons']:
                    log(f"     X {reason}", "WARN")

    # Record to database
    try:
        best = results[0] if results else None
        scan_end = time.time()
        round_id = sr.record_round(
            cycle_number=0,
            instruments_scanned=len(results),
            best_symbol=best['sym'] if best else '',
            best_direction={-1:'SELL', 0:'WAIT', 1:'BUY'}.get(best['master']['direction'], 'WAIT') if best else 'WAIT',
            best_confidence=best['master']['confidence'] if best else 0,
            best_passed=best['passed'] if best else False,
            scan_duration_ms=int((scan_end - time.time()) * -1000) if best else 0,
        )
        for r in results:
            tick = mt5.symbol_info_tick(r['sym'])
            sr.record_signal(
                round_id, r['sym'], r['master'], r['ml'], r['tf'],
                r.get('individual', {}),
                price_bid=tick.bid if tick else 0,
                price_ask=tick.ask if tick else 0,
            )
    except:
        pass

    tradeable = [r for r in results if r['passed']]

    # Filter: never open 2 positions on same instrument
    open_syms = set(p.symbol for p in (mt5.positions_get() or []))
    if tradeable:
        tradeable = [t for t in tradeable if t['sym'] not in open_syms]
        for sym_skip in open_syms:
            if any(r['sym'] == sym_skip for r in results if r['passed']):
                log(f"  {sym_skip}: already has open position — skip", "INFO")

    return tradeable  # return ALL viable signals, sorted by confidence (highest first)

def close_pos(sym, pos, pid):
    ct = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
    tick = mt5.symbol_info_tick(sym)
    if not tick:
        log(f"Close failed: no tick for {sym}", "ERR"); return
    p = tick.bid if ct == mt5.ORDER_TYPE_SELL else tick.ask
    r = mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": pos.volume,
        "type": ct, "position": pid, "price": p, "deviation": 30, "magic": 555555,
        "comment": "RalphV5_Close", "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC})
    if r and r.retcode == mt5.TRADE_RETCODE_DONE: log(f"CLOSED #{pid} {sym} @ {r.price:.5f}", "CLOSE")
    else: log(f"Close failed #{pid} {sym}: {r.comment if r else mt5.last_error()}", "ERR")

# ============================================================
# MAIN
# ============================================================
# DAILY STATE
# ============================================================
DAILY = {
    'date': None,
    'balance_start': 0,
    'target_eur': 0,
    'target_pct': 1.0,
    'daily_pnl': 0,
    'peak_pnl': 0,           # highest P&L reached today
    'trade_taken': False,
    'trade_symbol': None,
    'trade_direction': None,
    'trade_volume': 0,
    'predicted_move': 0,
    'status': 'OBSERVING',    # OBSERVING, SCANNING, TRADING, DONE_WIN, DONE_LOSS
    'trades_today': 0,
    'losses_today': 0,
    'target_balance': 0,
    'warmup_until': 0,        # timestamp: don't trade until this time (5min warmup)
    'sl_eur': 0,              # current stop loss in EUR (dynamic)
}

DAILY_STATE_FILE = r"C:\claude\ralph_daily_state.json"
PENDING_SIGNALS_FILE = r"C:\claude\ralph_pending_signals.json"
APPROVED_TRADES_FILE = r"C:\claude\ralph_approved_trades.json"

def save_daily_state():
    """Write DAILY dict to JSON so dashboard can read it"""
    try:
        with open(DAILY_STATE_FILE, 'w') as f:
            _json.dump(DAILY, f, default=str)
    except:
        pass

def save_pending_signals(signals):
    """Write pending signals for manual approval on dashboard"""
    pending = []
    for s in signals:
        m = s['master']
        pending.append({
            'sym': s['sym'],
            'direction': 'BUY' if m['direction'] == 1 else 'SELL',
            'confidence': round(m['confidence'] * 100, 1),
            'agreement': round(m.get('agreement', 0) * 100),
            'active_algos': m.get('active_algos', 0),
            'score': round(m['score'], 4),
            'ml': {n: {'pred': 'BUY' if v['pred']==1 else 'SELL' if v['pred']==-1 else 'WAIT',
                        'acc': round(v['acc']*100)} for n, v in s['ml'].items()},
            'tf': {k: ('UP' if v > 0 else 'DN' if v < 0 else '--') for k, v in s['tf'].items()},
            'algos': {k: round(v, 2) for k, v in s.get('individual', {}).items() if abs(v) >= 0.05},
            'timestamp': datetime.utcnow().isoformat(),
        })
    try:
        with open(PENDING_SIGNALS_FILE, 'w') as f:
            _json.dump(pending, f, default=str)
    except:
        pass

def check_approved_trades():
    """Check if user approved any trades from the dashboard"""
    try:
        if not os.path.exists(APPROVED_TRADES_FILE):
            return []
        with open(APPROVED_TRADES_FILE, 'r') as f:
            trades = _json.load(f)
        # Clear the file after reading
        with open(APPROVED_TRADES_FILE, 'w') as f:
            _json.dump([], f)
        return trades
    except:
        return []

def is_autopilot():
    """Check if autopilot is ON (from DB setting)"""
    return int(get_param('AUTOPILOT', 1)) == 1


def reset_daily_cycle(is_startup=False):
    """Reset at 00:00 UTC or on startup. 5min warmup on startup only."""
    acc = mt5.account_info()
    if not acc: return

    today = datetime.utcnow().strftime('%Y-%m-%d')
    DAILY['date'] = today
    DAILY['balance_start'] = acc.balance
    DAILY['target_pct'] = 1.0
    DAILY['target_eur'] = acc.balance * DAILY['target_pct'] / 100
    DAILY['target_balance'] = acc.balance + DAILY['target_eur']
    DAILY['daily_pnl'] = 0
    DAILY['peak_pnl'] = 0
    DAILY['trades_today'] = 0
    DAILY['losses_today'] = 0
    DAILY['trade_taken'] = False
    DAILY['trade_symbol'] = None
    DAILY['trade_direction'] = None
    DAILY['trade_volume'] = 0
    DAILY['predicted_move'] = 0
    DAILY['sl_eur'] = acc.balance * 0.05  # initial SL = 5% of balance

    # 5 minute warmup on first startup (can be disabled via dashboard)
    warmup_on = int(get_param('WARMUP_ENABLED', 1))
    if is_startup and warmup_on:
        DAILY['warmup_until'] = time.time() + 300
        DAILY['status'] = 'OBSERVING'
    else:
        DAILY['warmup_until'] = 0
        DAILY['status'] = 'SCANNING'

    log(f"{'='*60}", "SCAN")
    log(f"  NEW DAY: {today}", "SCAN")
    log(f"  Balance: EUR {acc.balance:.2f}", "SCAN")
    log(f"  Target: +1% = EUR {DAILY['target_eur']:.2f} → EUR {DAILY['target_balance']:.2f}", "SCAN")
    log(f"  Stop Loss: EUR {DAILY['sl_eur']:.2f} (5% of balance)", "SCAN")
    if is_startup:
        log(f"  WARMUP: Observing market for 5 minutes before trading...", "SCAN")
    log(f"{'='*60}", "SCAN")


def sleep_until_midnight():
    """Sleep until 00:00 UTC, logging countdown every 30 min"""
    now = datetime.utcnow()
    midnight = datetime(now.year, now.month, now.day) + timedelta(days=1)
    remaining = (midnight - now).total_seconds()

    log(f"Daily cycle complete. Sleeping until {midnight.strftime('%Y-%m-%d 00:00 UTC')} ({remaining/3600:.1f}h)", "WAIT")

    while remaining > 0:
        hours = int(remaining // 3600)
        mins = int((remaining % 3600) // 60)
        log(f"Next day in {hours}h {mins}m | Status: {DAILY['status']} | P&L: EUR {DAILY['daily_pnl']:+.2f}", "WAIT")
        sleep_time = min(1800, remaining)  # wake every 30 min
        time.sleep(sleep_time)
        remaining -= sleep_time


def execute_signal(signal):
    """Execute a trade for one signal. Returns trade info or None."""
    sym = signal['sym']
    direction = signal['master']['direction']
    dir_str = 'BUY' if direction == 1 else 'SELL'

    # Never open same instrument twice
    open_syms = set(p.symbol for p in (mt5.positions_get() or []))
    if sym in open_syms:
        log(f"{sym}: already has open position — skip", "INFO")
        return None

    acc = mt5.account_info()
    if not acc: log(f"No account info", "ERR"); return None

    # === M1 PRECISION TIMING + ORDER BOOK ===
    log(f"  ================================================================", "SCAN")
    log(f"  PRE-OPENING CHECKS for {sym} {dir_str}", "SCAN")
    log(f"  ================================================================", "SCAN")
    try:
        micro = get_combined_micro_score(sym, direction)
        m1 = micro['m1']
        book = micro['order_book']

        # Log M1 signals
        m1_parts = [f"{k}={v}" for k, v in m1['signals'].items()]
        log(f"  M1 Timing: {micro['recommendation']} (score={micro['combined_score']:+.3f})", "SCAN")
        log(f"    {' | '.join(m1_parts)}", "SCAN")
        if book['available']:
            log(f"    OrderBook: bid={book['bid_volume']} ask={book['ask_volume']} imbalance={book['imbalance']:+.2f}", "SCAN")
            if book['large_orders']:
                lo_parts = [f"{lo['side']}@{lo['price']:.2f}({lo['ratio']}x)" for lo in book['large_orders'][:3]]
                log(f"    Large orders: {' | '.join(lo_parts)}", "SCAN")

        # If M1 says DO_NOT_ENTER, skip this trade
        if micro['recommendation'] == 'DO_NOT_ENTER':
            log(f"  M1 says DO NOT ENTER — waiting for better timing", "WAIT")
            return None
    except Exception as e:
        log(f"  M1 check failed: {e} — proceeding anyway", "WARN")

    # === CANDLE PREDICTION (LSTM + SVM + Patterns) ===
    try:
        from candle_predictor import predict_next_candle
        candle_pred = predict_next_candle(sym, direction)
        cp = candle_pred
        methods = cp.get('methods', {})

        log(f"  Candle Predictor: {cp['recommendation']} (score={cp['score']:+.3f}) agree={cp['agreement']}", "SCAN")

        # Show details
        pat = methods.get('patterns', {})
        if pat.get('found'):
            log(f"    Patterns: {', '.join(pat['found'][:4])} (score={pat['score']:+.3f})", "SCAN")

        svm = methods.get('svm', {})
        log(f"    SVM: bull={svm.get('bullish',0):.0%}", "SCAN")

        lstm = methods.get('lstm', {})
        log(f"    LSTM: {lstm.get('direction','?')} conf={lstm.get('confidence',0):.0%} accel={'Y' if lstm.get('accelerating') else 'N'}", "SCAN")

        # Only block on EXTREME disagreement + low master confidence
        # Candle patterns predict 1-2min; main algos predict 5-15min — don't over-block
        if cp['recommendation'] == 'DISAGREE' and cp['score'] < -0.5 and signal['master']['confidence'] < 0.70:
            log(f"  Candle STRONGLY DISAGREES ({cp['score']:+.3f}) + low conf — skipping", "WARN")
            return None
    except Exception as e:
        log(f"  Candle prediction failed: {e} — proceeding", "WARN")

    # === BOOKMAP ORDER FLOW (resting orders, absorption, walls) ===
    try:
        from bookmap_algo import bookmap_signal
        bm = bookmap_signal(sym)
        if bm.get('absorption') and bm['absorption'].get('detected'):
            ab = bm['absorption']
            log(f"  Bookmap: {ab['type']} strength={ab['strength']} zone={ab['zone'][0]:.2f}-{ab['zone'][1]:.2f}", "SCAN")
            log(f"    {ab['details']}", "SCAN")
        if bm['bid_walls']:
            w = bm['bid_walls'][0]
            log(f"    Bid wall: ${w['price']:,.2f} ({w['strength']}x avg) dist={w['dist_pct']:.3f}%", "SCAN")
        if bm['ask_walls']:
            w = bm['ask_walls'][0]
            log(f"    Ask wall: ${w['price']:,.2f} ({w['strength']}x avg) dist={w['dist_pct']:.3f}%", "SCAN")
        if bm['signal'] != 0:
            bm_dir = bm['direction']
            if (bm['signal'] == 1 and direction == 1) or (bm['signal'] == -1 and direction == -1):
                log(f"    Bookmap CONFIRMS {dir_str} (conf={bm['confidence']:.0%} R:R={bm['rr_ratio']:.1f})", "OPEN")
            else:
                log(f"    Bookmap says {bm_dir} but we want {dir_str} — CONFLICT", "WARN")
                # Block if master confidence is borderline + bookmap conflicts
                if signal['master']['confidence'] < 0.70:
                    log(f"    Low confidence + bookmap conflict — SKIP", "WARN")
                    return None
        elif bm['reason']:
            log(f"    Bookmap: {bm['reason']}", "SCAN")
    except Exception as e:
        log(f"  Bookmap check failed: {e}", "WARN")

    # === MONTE CARLO SIMULATION — predict probability before opening ===
    try:
        rates_mc = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 200)
        if rates_mc is not None and len(rates_mc) >= 100:
            df_mc = pd.DataFrame(rates_mc)
            df_mc['time'] = pd.to_datetime(df_mc['time'], unit='s')
            df_mc.set_index('time', inplace=True)

            inst_p = get_instrument_params(sym) or {}
            mc_tp = df_mc['close'].iloc[-1] * 0.01  # 1% of price as TP target
            mc_sl = df_mc['close'].iloc[-1] * 0.02  # 2% as SL

            mc_score, mc_details = get_mc_signal(df_mc, mc_tp, mc_sl, n_sims=2000, n_steps=30)

            buy_prob = mc_details.get('buy_tp_prob', 0)
            sell_prob = mc_details.get('sell_tp_prob', 0)
            my_prob = buy_prob if direction == 1 else sell_prob
            against_prob = sell_prob if direction == 1 else buy_prob

            log(f"  Monte Carlo: {dir_str}_TP={my_prob:.0%} | Against_TP={against_prob:.0%} | 2000 sims", "SCAN")

            # Block if MC says opponent has much higher probability
            if against_prob > my_prob * 1.5 and against_prob > 0.5:
                log(f"  MC says AGAINST direction ({against_prob:.0%} vs {my_prob:.0%}) — skipping", "WARN")
                return None
    except Exception as e:
        log(f"  MC simulation failed: {e} — proceeding", "WARN")

    info = mt5.symbol_info(sym)
    tick = mt5.symbol_info_tick(sym)
    if not info or not tick: log(f"No info/tick {sym}", "ERR"); return None

    entry = tick.ask if dir_str == 'BUY' else tick.bid

    # === VOLUME: BTC-proportional exposure ===
    # Get per-instrument volume coefficient (default 2)
    inst_params = get_instrument_params(sym) or {}
    vol_coeff = float(inst_params.get('vol_coefficient', 2.0))

    # Simple formula: use the raw instrument price
    instrument_value_eur = entry  # price of the instrument
    vol = ((acc.balance / entry) * 100) / vol_coeff if entry > 0 else info.volume_min

    # Clamp to broker limits
    if vol < info.volume_min: vol = info.volume_min
    if vol > info.volume_max: vol = info.volume_max
    if info.volume_step > 0:
        vol = round(vol / info.volume_step) * info.volume_step

    # Margin check — don't exceed 80% of free margin
    try:
        margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, vol, entry)
        if margin and margin > acc.margin_free * 0.8:
            vol = vol * (acc.margin_free * 0.8 / margin)
            vol = max(info.volume_min, round(vol / info.volume_step) * info.volume_step if info.volume_step > 0 else vol)
    except:
        pass

    # === DYNAMIC TP: max(1% balance, 3x spread, 0.5x M1 ATR) ===
    spread = tick.ask - tick.bid
    profit_per_price = 0
    if info.trade_tick_size > 0 and info.trade_tick_value > 0:
        profit_per_price = vol * info.trade_tick_value / info.trade_tick_size

    # Method 1: 1% of balance in price distance
    tp_from_balance = 0
    if profit_per_price > 0:
        tp_from_balance = (acc.balance * 0.01) / profit_per_price

    # Method 2: 3x spread (minimum to cover transaction cost + profit)
    tp_from_spread = spread * 3

    # Method 3: 0.5x M1 ATR (realistic move in next few minutes)
    tp_from_atr = 0
    try:
        m1_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 0, 30)
        if m1_rates is not None and len(m1_rates) >= 14:
            m1_df = pd.DataFrame(m1_rates)
            m1_tr = np.maximum(m1_df['high'].values[1:] - m1_df['low'].values[1:],
                        np.maximum(np.abs(m1_df['high'].values[1:] - m1_df['close'].values[:-1]),
                                   np.abs(m1_df['low'].values[1:] - m1_df['close'].values[:-1])))
            m1_atr = np.mean(m1_tr[-14:])
            tp_from_atr = m1_atr * 0.5  # half of M1 ATR = realistic short-term target
    except:
        pass

    # Take the LARGEST of the three (most profitable realistic target)
    tp_distance = max(tp_from_balance, tp_from_spread, tp_from_atr)

    # Calculate EUR values for logging
    tp_eur = tp_distance * profit_per_price if profit_per_price > 0 else 0
    tp_method = 'balance' if tp_distance == tp_from_balance else ('spread' if tp_distance == tp_from_spread else 'ATR')

    tp = (entry + tp_distance) if dir_str == 'BUY' else (entry - tp_distance)

    # === SL: 10% of account balance ===
    sl_profit = acc.balance * 0.10
    if profit_per_price > 0:
        sl_distance = sl_profit / profit_per_price
    else:
        sl_distance = entry * 0.10
    sl = (entry - sl_distance) if dir_str == 'BUY' else (entry + sl_distance)

    log(f"{'='*50}", "TRADE")
    log(f"  OPEN: {dir_str} {sym} | Conf: {signal['master']['confidence']:.1%}", "TRADE")
    bal_pct = (acc.balance / instrument_value_eur * 100) if instrument_value_eur > 0 else 0
    log(f"  Volume: {vol:.2f} | Balance: EUR {acc.balance:.2f} ({bal_pct:.1f}% of {sym}) | Coeff: {vol_coeff}", "TRADE")
    log(f"  Entry: {entry:.5f} | Spread: {spread:.5f}", "TRADE")
    log(f"  TP: {tp:.5f} (+EUR {tp_eur:.2f}) [{tp_method}] (bal={tp_from_balance:.5f} | 3xSpread={tp_from_spread:.5f} | ATR={tp_from_atr:.5f})", "TRADE")
    log(f"  SL: {sl:.5f} (-EUR {sl_profit:.2f} = 10% balance)", "TRADE")
    log(f"  Trail: activates at +1% balance, trails 0.5% balance", "TRADE")
    log(f"{'='*50}", "TRADE")

    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": vol,
           "type": mt5.ORDER_TYPE_BUY if dir_str == 'BUY' else mt5.ORDER_TYPE_SELL,
           "price": entry, "tp": tp, "sl": sl, "deviation": 30, "magic": 111111,
           "comment": "DailyTarget", "type_time": mt5.ORDER_TIME_GTC,
           "type_filling": mt5.ORDER_FILLING_IOC}

    # Enforce broker minimum SL distance
    if info.trade_stops_level > 0:
        min_dist = info.trade_stops_level * info.point * 1.5
        if sl_distance < min_dist:
            log(f"  SL distance {sl_distance:.5f} < broker min {min_dist:.5f} — widening", "WARN")
            sl_distance = min_dist
            sl = (entry - sl_distance) if dir_str == 'BUY' else (entry + sl_distance)
            req['sl'] = sl

    result = mt5.order_send(req)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        err = result.comment if result else str(mt5.last_error())
        log(f"  Order rejected: {err} | SL_dist={sl_distance:.5f} vol={vol:.2f}", "WARN")
        # Try without SL, add via modify after
        req_no_sl = dict(req)
        req_no_sl.pop('sl', None)
        result = mt5.order_send(req_no_sl)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err2 = result.comment if result else str(mt5.last_error())
            log(f"  Order FAILED: {err2}", "ERR")
            return None
        else:
            pos_ticket = result.order
            log(f"  Opened without SL — adding via modify...", "WARN")
            import time as _t; _t.sleep(0.5)
            mod_req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": sym,
                       "position": pos_ticket, "sl": sl}
            mod_result = mt5.order_send(mod_req)
            if mod_result and mod_result.retcode == mt5.TRADE_RETCODE_DONE:
                log(f"  SL added to #{pos_ticket}", "OPEN")
            else:
                log(f"  Could not add SL — position open without stop!", "ERR")

    pos_id = result.order
    log(f"OPENED #{pos_id} {dir_str} {sym} {vol}lot @ {result.price:.5f}", "OPEN")

    DAILY['trades_today'] += 1
    DAILY['trade_taken'] = True
    DAILY['status'] = 'TRADING'

    return {'pos_id': pos_id, 'sym': sym, 'vol': vol, 'entry': entry, 'dir': dir_str}


# Trailing stop state per position: {ticket: {'active': bool, 'peak_price': float}}
_trail_state = {}

def monitor_positions():
    """Monitor all open positions. Non-blocking.
    TP is set at 1% on the order. Trailing stop activates at +0.5%, trails at 0.1%."""
    global _trail_state
    positions = mt5.positions_get()
    if not positions or len(positions) == 0:
        _trail_state = {}
        return 'NO_POSITIONS'

    acc = mt5.account_info()
    if not acc:
        return 'NO_ACCOUNT'

    total_pnl = sum(p.profit for p in positions)
    DAILY['daily_pnl'] = acc.balance - DAILY['balance_start']

    for p in positions:
        pid = p.ticket
        entry = p.price_open
        current = p.price_current
        is_buy = p.type == 0

        # Calculate price move as % of entry
        if is_buy:
            move_pct = (current - entry) / entry * 100
        else:
            move_pct = (entry - current) / entry * 100

        # Init trail state
        if pid not in _trail_state:
            _trail_state[pid] = {'active': False, 'peak_price': current}

        ts = _trail_state[pid]

        # Update peak price
        if is_buy and current > ts['peak_price']:
            ts['peak_price'] = current
        elif not is_buy and current < ts['peak_price']:
            ts['peak_price'] = current

        # Activate trailing stop at +1%
        if not ts['active'] and move_pct >= 1.0:
            ts['active'] = True
            ts['peak_price'] = current
            log(f"  TRAIL ON #{pid} {p.symbol} | +{move_pct:.2f}% | Peak: {current:.5f}", "TRAIL")

        # If trailing is active, check if price dropped 0.5% from peak
        if ts['active']:
            if is_buy:
                drop_from_peak = (ts['peak_price'] - current) / entry * 100
            else:
                drop_from_peak = (current - ts['peak_price']) / entry * 100

            if drop_from_peak >= 0.5:
                log(f"  TRAIL HIT #{pid} {p.symbol} | Dropped {drop_from_peak:.2f}% from peak {ts['peak_price']:.5f}", "CLOSE")
                close_pos(p.symbol, p, pid)
                del _trail_state[pid]
                continue

    # Clean up closed positions from trail state
    open_tickets = {p.ticket for p in positions}
    _trail_state = {k: v for k, v in _trail_state.items() if k in open_tickets}

    # Status update
    target = DAILY['target_eur']
    parts = []
    for p in positions:
        entry = p.price_open
        current = p.price_current
        move_pct = ((current - entry) / entry * 100) if p.type == 0 else ((entry - current) / entry * 100)
        trail = "T" if _trail_state.get(p.ticket, {}).get('active') else ""
        parts.append(f"{p.symbol}:{p.profit:+.2f}({move_pct:+.2f}%){trail}")
    pct = total_pnl / target * 100 if target > 0 else 0
    log(f"[MONITOR] {len(positions)} pos | EUR {total_pnl:+.2f} ({pct:+.0f}%) | {' | '.join(parts)}")

    return 'ACTIVE'


# ============================================================
# MAIN
# ============================================================
def main():
    log("=" * 60)
    log("  RALPH WIGGUM v5 — Dynamic Stop Loss")
    if FILTER_PAIRS: log(f"  Instruments: {', '.join(FILTER_PAIRS)}")
    else: log("  Instruments: ALL trained")
    log("  5min warmup | SL 5% | After +5% profit: lock (profit - 3%)")
    log("=" * 60)

    if not connect(): sys.exit(1)
    log_account()

    instruments = load_instrument_list()
    if FILTER_PAIRS:
        instruments = {k: v for k, v in instruments.items() if k in FILTER_PAIRS}

    load_all_models(instruments)

    if not LOADED_MODELS:
        log("No pre-trained models. Run: python trainer.py BTCUSD,EURUSD", "WARN")

    # Initialize daily cycle — startup warmup
    reset_daily_cycle(is_startup=True)

    cycle = 0
    while True:
        try:
            cycle += 1; set_state("IDLE")
            P = load_params()

            # Check if new day
            today = datetime.utcnow().strftime('%Y-%m-%d')
            if DAILY['date'] != today:
                reset_daily_cycle(is_startup=False)
                save_daily_state()

            # If done for the day, sleep
            if DAILY['status'] in ('DONE_WIN', 'DONE_LOSS'):
                sleep_until_midnight()
                continue

            # Update P&L
            acc = mt5.account_info()
            if not acc:
                time.sleep(5); continue
            DAILY['daily_pnl'] = acc.balance - DAILY['balance_start']

            # === 1% DAILY TARGET (can be disabled via dashboard) ===
            daily_target_on = int(get_param('DAILY_TARGET_ENABLED', 1))
            if daily_target_on and DAILY['daily_pnl'] >= DAILY['target_eur']:
                # Close all positions and stop for the day
                positions = mt5.positions_get()
                if positions:
                    for p in positions:
                        close_pos(p.symbol, p, p.ticket)
                DAILY['status'] = 'DONE_WIN'
                log(f"{'#'*50}", "RANK")
                log(f"  DAILY TARGET +1% REACHED!", "RANK")
                log(f"  P&L: EUR {DAILY['daily_pnl']:+.2f} >= Target: EUR {DAILY['target_eur']:.2f}", "RANK")
                log(f"  Trades: {DAILY['trades_today']} | Stopping for today.", "RANK")
                log(f"{'#'*50}", "RANK")
                try:
                    kb.record_daily_result(
                        DAILY['date'], DAILY['balance_start'], DAILY['target_eur'], DAILY['target_pct'],
                        pnl_eur=DAILY['daily_pnl'], result='WIN', close_reason='TARGET_1PCT'
                    )
                except: pass
                save_daily_state()
                sleep_until_midnight()
                continue

            # === DAILY STOP LOSS -10% (can be disabled via dashboard Daily SL toggle) ===
            daily_sl_on = int(get_param('DAILY_SL_ENABLED', 1))
            balance_10pct = DAILY['balance_start'] * 0.10
            if daily_sl_on and DAILY['daily_pnl'] <= -balance_10pct:
                positions = mt5.positions_get()
                if positions:
                    for p in positions:
                        close_pos(p.symbol, p, p.ticket)
                log(f"{'#'*50}", "ERR")
                log(f"  DAILY STOP LOSS HIT! -10%", "ERR")
                log(f"  P&L: EUR {DAILY['daily_pnl']:+.2f} | Trades: {DAILY['trades_today']}", "ERR")
                log(f"  Taking 30 min break...", "ERR")
                log(f"{'#'*50}", "ERR")
                DAILY['losses_today'] += 1
                for mins_left in range(30, 0, -1):
                    log(f"  Cooldown: {mins_left} min left | P&L: EUR {DAILY['daily_pnl']:+.2f}", "WAIT")
                    time.sleep(60)
                acc = mt5.account_info()
                if acc:
                    DAILY['balance_start'] = acc.balance
                    DAILY['daily_pnl'] = 0
                    DAILY['peak_pnl'] = 0
                    DAILY['sl_eur'] = acc.balance * 0.10
                    log(f"  Back online! New base: EUR {acc.balance:.2f} | SL: EUR {DAILY['sl_eur']:.2f}", "SCAN")
                save_daily_state()
                continue

            # === 5 MINUTE WARMUP (startup only) ===
            if DAILY['status'] == 'OBSERVING' and time.time() < DAILY['warmup_until']:
                warmup_left = int(DAILY['warmup_until'] - time.time())
                log(f"OBSERVING: {warmup_left}s left | P&L: EUR {DAILY['daily_pnl']:+.2f}", "WAIT")
                # Still scan to observe trends, just don't open
                fast_scan(instruments)
                time.sleep(int(P.get("SCAN_INTERVAL", 60)))
                save_daily_state()
                continue
            elif DAILY['status'] == 'OBSERVING':
                DAILY['status'] = 'SCANNING'
                log(f"Warmup complete. Ready to trade!", "SCAN")

            # Monitor existing positions (quick check, non-blocking)
            positions = mt5.positions_get()
            if positions and len(positions) > 0:
                monitor_positions()

            # Market open/close — scan normally but don't open new positions
            now = datetime.utcnow()
            market_event = is_market_opening_closing(now.hour, now.minute)
            if market_event:
                log(f"Note: {market_event} — scanning but no new openings for 7min", "INFO")

            # SCAN all 30 instruments for signals
            open_count = len(mt5.positions_get() or [])
            sl_info = f"SL: -10% (EUR {DAILY['balance_start'] * 0.10:.2f})" if daily_sl_on else "SL: OFF"
            log(f"\n--- CYCLE {cycle} | P&L: EUR {DAILY['daily_pnl']:+.2f} | Peak: EUR {DAILY['peak_pnl']:+.2f} | {sl_info} | Open: {open_count} ---")
            log_account()

            signals = fast_scan(instruments)

            # Check for manually approved trades (from dashboard)
            approved = check_approved_trades()
            for trade in approved:
                # Find the signal matching the approved symbol
                match = next((s for s in (signals or []) if s['sym'] == trade.get('sym')), None)
                if match:
                    log(f"MANUAL APPROVE: {trade['sym']} — executing!", "OPEN")
                    execute_signal(match)
                else:
                    log(f"MANUAL APPROVE: {trade['sym']} — no fresh signal, skipping", "WARN")

            if signals:
                log(f"  {len(signals)} signal(s) passed safety checks", "RANK")
                autopilot = is_autopilot()

                if market_event:
                    log(f"  Skipping all — {market_event} (7min buffer)", "WAIT")
                elif autopilot:
                    opened = 0
                    for sig in signals:
                        sym_s = sig['sym']
                        conf_s = sig['master']['confidence']
                        dir_s = 'BUY' if sig['master']['direction'] == 1 else 'SELL'
                        log(f"  Autopilot — trying {sym_s} {dir_s} conf={conf_s:.1%}...", "TRADE")
                        try:
                            result = execute_signal(sig)
                            if result:
                                log(f"  Trade opened: {result['sym']} {result['dir']} {result['vol']}lot", "OPEN")
                                opened += 1
                        except Exception as ex:
                            log(f"  {sym_s} CRASHED: {ex}", "ERR")
                    if opened == 0:
                        log(f"  No trades opened this cycle ({len(signals)} tried)", "WAIT")
                    else:
                        log(f"  Opened {opened}/{len(signals)} trades", "OPEN")
                else:
                    save_pending_signals(signals)
                    log(f"  MANUAL MODE: {len(signals)} signal(s) waiting for approval on dashboard", "WAIT")
            else:
                set_state("WAITING")
                save_pending_signals([])  # clear pending
                log(f"No signal. Next scan in {int(P.get('SCAN_INTERVAL', 60))}s...", "WAIT")

            time.sleep(int(P.get("SCAN_INTERVAL", 60)))
            save_daily_state()

        except KeyboardInterrupt:
            log("RALPH STOPPED.", "WARN"); break
        except Exception as e:
            log(f"Crash: {e}", "ERR"); time.sleep(30)

    mt5.shutdown()
    log("Ralph goes home. Bye!")

if __name__ == "__main__":
    main()
