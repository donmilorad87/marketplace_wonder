"""
ML Knowledge Database — SQLite
================================
Stores everything the system learns over time:
- Scan results (what signals were found)
- Trade outcomes (win/loss, P&L)
- Model accuracy per instrument
- Feature vectors at signal time (for pattern matching)
- Algorithm scores per signal
- Market conditions at signal time

Used by v5 to:
- Skip instruments that consistently lose
- Boost confidence when conditions match past winners
- Track which algorithms perform best on which instruments
- Learn optimal trading hours per instrument
"""

import sqlite3
import json
import numpy as np
import os
import time
from datetime import datetime

DB_PATH = r"C:\claude\knowledge.db"

def get_db():
    """Get database connection, create tables if needed"""
    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA journal_mode=WAL")  # faster concurrent access
    _create_tables(db)
    return db

def _create_tables(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT DEFAULT 'M5',
            direction INTEGER,          -- 1=BUY, -1=SELL, 0=WAIT
            confidence REAL,
            master_score REAL,
            passed_safety INTEGER,      -- 1=passed, 0=blocked
            block_reasons TEXT,         -- JSON array of reasons
            -- Individual algorithm scores
            ml_score REAL,
            mean_rev_score REAL,
            momentum_score REAL,
            volume_score REAL,
            trend_score REAL,
            sr_score REAL,
            ichimoku_score REAL,
            divergence_score REAL,
            session_score REAL,
            vwap_score REAL,
            hurst_score REAL,
            ofi_score REAL,
            entropy_score REAL,
            vol_regime_score REAL,
            tf_score REAL,
            -- ML model details
            ml_models TEXT,             -- JSON: {model: {acc, pred, buy, sell}}
            avg_accuracy REAL,
            -- Market conditions at signal time
            rsi REAL,
            stoch REAL,
            bb_pos REAL,
            atr_pct REAL,
            hurst_val REAL,
            entropy_val REAL,
            vol_regime REAL,
            hour INTEGER,
            -- Feature vector (compressed)
            features BLOB              -- numpy array as bytes
        );

        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER,           -- links to scan that triggered this trade
            timestamp_open TEXT,
            timestamp_close TEXT,
            symbol TEXT NOT NULL,
            direction TEXT,            -- 'BUY' or 'SELL'
            volume REAL,
            entry_price REAL,
            exit_price REAL,
            sl_price REAL,
            pnl_eur REAL,
            peak_pnl REAL,
            duration_seconds INTEGER,
            close_reason TEXT,         -- 'TRAIL', 'SL', 'MAX_LOSS', 'MANUAL'
            FOREIGN KEY (scan_id) REFERENCES scans(id)
        );

        CREATE TABLE IF NOT EXISTS model_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            model_name TEXT NOT NULL,   -- 'XGB', 'LGB', 'RF', 'GPU1', 'GPU2'
            accuracy REAL,
            prediction INTEGER,        -- what it predicted
            actual_direction INTEGER,  -- what actually happened (filled after trade closes)
            was_correct INTEGER        -- 1 if prediction matched outcome
        );

        CREATE TABLE IF NOT EXISTS instrument_stats (
            symbol TEXT PRIMARY KEY,
            total_scans INTEGER DEFAULT 0,
            total_signals INTEGER DEFAULT 0,   -- times it produced a signal
            total_trades INTEGER DEFAULT 0,
            winning_trades INTEGER DEFAULT 0,
            losing_trades INTEGER DEFAULT 0,
            total_pnl REAL DEFAULT 0,
            avg_confidence REAL DEFAULT 0,
            avg_accuracy REAL DEFAULT 0,
            best_hour INTEGER,                  -- hour with best signals
            last_scan TEXT,
            last_trade TEXT,
            win_rate REAL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_scans_symbol ON scans(symbol);
        CREATE INDEX IF NOT EXISTS idx_scans_time ON scans(timestamp);
        CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);
        CREATE INDEX IF NOT EXISTS idx_model_perf ON model_performance(symbol, model_name);

        CREATE TABLE IF NOT EXISTS algo_accuracy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            algo_name TEXT NOT NULL,
            predicted_direction INTEGER,
            actual_direction INTEGER,
            was_correct INTEGER,
            price_at_signal REAL,
            price_after REAL
        );
        CREATE INDEX IF NOT EXISTS idx_algo_acc ON algo_accuracy(symbol, algo_name);

        CREATE TABLE IF NOT EXISTS daily_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            balance_start REAL,
            target_eur REAL,
            target_pct REAL,
            trade_symbol TEXT,
            trade_direction TEXT,
            trade_volume REAL,
            predicted_move REAL,
            actual_move REAL,
            hold_hours REAL,
            pnl_eur REAL,
            result TEXT,
            close_reason TEXT,
            timestamp_open TEXT,
            timestamp_close TEXT,
            UNIQUE(date, trade_symbol)
        );
    """)
    db.commit()

    # Migrate: old daily_results had UNIQUE(date), new needs UNIQUE(date, trade_symbol)
    try:
        # Check if old schema (single UNIQUE on date)
        idx = db.execute("PRAGMA index_info('sqlite_autoindex_daily_results_1')").fetchall()
        if idx and len(idx) == 1:  # old: only 'date' column in unique index
            db.execute("ALTER TABLE daily_results RENAME TO daily_results_old")
            db.executescript("""
                CREATE TABLE daily_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT NOT NULL,
                    balance_start REAL, target_eur REAL, target_pct REAL,
                    trade_symbol TEXT, trade_direction TEXT, trade_volume REAL,
                    predicted_move REAL, actual_move REAL, hold_hours REAL,
                    pnl_eur REAL, result TEXT, close_reason TEXT,
                    timestamp_open TEXT, timestamp_close TEXT,
                    UNIQUE(date, trade_symbol)
                );
                INSERT OR IGNORE INTO daily_results SELECT * FROM daily_results_old;
                DROP TABLE daily_results_old;
            """)
            db.commit()
    except:
        pass


# ============================================================
# DAILY RESULTS
# ============================================================
# ALGO ACCURACY TRACKING
# ============================================================

def record_algo_predictions(symbol, algo_scores, ml_results, tf_signals, price_now):
    """Record what each algo predicted at signal time. Called when a signal is generated.
    Returns a prediction_id to match with outcome later."""
    db = get_db()
    ts = datetime.utcnow().isoformat()
    pred_id = ts  # use timestamp as batch ID

    # Record each rule-based algo
    for algo_name, score in algo_scores.items():
        if abs(score) < 0.05: continue
        predicted = 1 if score > 0 else -1
        db.execute("""INSERT INTO algo_accuracy
            (timestamp, symbol, algo_name, predicted_direction, price_at_signal)
            VALUES (?,?,?,?,?)""",
            (pred_id, symbol, algo_name, predicted, price_now))

    # Record each ML model
    for ml_name, ml_data in ml_results.items():
        if ml_data['pred'] == 0: continue
        db.execute("""INSERT INTO algo_accuracy
            (timestamp, symbol, algo_name, predicted_direction, price_at_signal)
            VALUES (?,?,?,?,?)""",
            (pred_id, symbol, f'ML_{ml_name}', ml_data['pred'], price_now))

    # Record each TF
    for tf_name, tf_val in tf_signals.items():
        if tf_val == 0: continue
        db.execute("""INSERT INTO algo_accuracy
            (timestamp, symbol, algo_name, predicted_direction, price_at_signal)
            VALUES (?,?,?,?,?)""",
            (pred_id, symbol, f'TF_{tf_name}', 1 if tf_val > 0 else -1, price_now))

    db.commit()
    db.close()
    return pred_id


def update_algo_outcomes(symbol, lookback_hours=4):
    """Check predictions from the last N hours and mark if they were correct.
    Correct = price moved in predicted direction after signal."""
    db = get_db()
    import MetaTrader5 as mt5

    # Get unresolved predictions
    rows = db.execute("""
        SELECT id, timestamp, algo_name, predicted_direction, price_at_signal
        FROM algo_accuracy
        WHERE symbol = ? AND actual_direction IS NULL
        AND timestamp > datetime('now', ?)
    """, (symbol, f'-{lookback_hours} hours')).fetchall()

    if not rows:
        db.close()
        return

    # Get current price
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        db.close()
        return
    price_now = (tick.bid + tick.ask) / 2

    for row_id, ts, algo_name, predicted, price_at in rows:
        if price_at is None or price_at == 0: continue
        # Did price move in predicted direction?
        actual = 1 if price_now > price_at else (-1 if price_now < price_at else 0)
        correct = 1 if actual == predicted else 0
        db.execute("""UPDATE algo_accuracy
            SET actual_direction = ?, was_correct = ?, price_after = ?
            WHERE id = ?""", (actual, correct, price_now, row_id))

    db.commit()
    db.close()


def get_algo_weights(symbol, min_samples=10):
    """Get dynamic weights for each algo based on recent accuracy.
    Returns dict: {algo_name: weight} where weight 0.0-2.0 (1.0 = neutral).

    Accuracy > 55% → weight UP (max 2.0)
    Accuracy 45-55% → weight 1.0 (neutral, random)
    Accuracy < 45% → weight DOWN (min 0.2)
    Accuracy < 40% → INVERT (weight -1.0)
    """
    db = get_db()
    rows = db.execute("""
        SELECT algo_name,
               COUNT(*) as total,
               SUM(CASE WHEN was_correct = 1 THEN 1 ELSE 0 END) as correct
        FROM algo_accuracy
        WHERE symbol = ? AND was_correct IS NOT NULL
        AND timestamp > datetime('now', '-7 days')
        GROUP BY algo_name
        HAVING total >= ?
    """, (symbol, min_samples)).fetchall()
    db.close()

    weights = {}
    for algo_name, total, correct in rows:
        acc = correct / total if total > 0 else 0.5

        if acc >= 0.60:
            weights[algo_name] = 1.5 + (acc - 0.60) * 5  # 60%→1.5, 70%→2.0
        elif acc >= 0.55:
            weights[algo_name] = 1.0 + (acc - 0.55) * 10  # 55%→1.0, 60%→1.5
        elif acc >= 0.45:
            weights[algo_name] = 1.0  # neutral
        elif acc >= 0.40:
            weights[algo_name] = 0.5  # reduce
        else:
            weights[algo_name] = -0.5  # invert — consistently wrong = flip it

    return weights


def get_algo_stats(symbol):
    """Get accuracy stats per algo for display. Returns list of dicts."""
    db = get_db()
    rows = db.execute("""
        SELECT algo_name,
               COUNT(*) as total,
               SUM(CASE WHEN was_correct = 1 THEN 1 ELSE 0 END) as correct,
               ROUND(AVG(CASE WHEN was_correct = 1 THEN 1.0 ELSE 0.0 END) * 100, 1) as accuracy
        FROM algo_accuracy
        WHERE symbol = ? AND was_correct IS NOT NULL
        AND timestamp > datetime('now', '-7 days')
        GROUP BY algo_name
        ORDER BY accuracy DESC
    """, (symbol,)).fetchall()
    db.close()
    return [{'name': r[0], 'total': r[1], 'correct': r[2], 'accuracy': r[3]} for r in rows]


# ============================================================
# DAILY RESULTS
# ============================================================

def record_daily_result(date_str, balance_start, target_eur, target_pct,
                        symbol=None, direction=None, volume=None,
                        predicted_move=None, actual_move=None, hold_hours=None,
                        pnl_eur=None, result='NO_TRADE', close_reason=None,
                        ts_open=None, ts_close=None):
    db = get_db()
    db.execute("""
        INSERT OR REPLACE INTO daily_results
        (date, balance_start, target_eur, target_pct, trade_symbol, trade_direction,
         trade_volume, predicted_move, actual_move, hold_hours, pnl_eur, result,
         close_reason, timestamp_open, timestamp_close)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (date_str, balance_start, target_eur, target_pct, symbol, direction,
          volume, predicted_move, actual_move, hold_hours, pnl_eur, result,
          close_reason, ts_open, ts_close))
    db.commit()
    db.close()


def get_daily_result(date_str):
    db = get_db()
    row = db.execute("SELECT * FROM daily_results WHERE date = ?", (date_str,)).fetchone()
    db.close()
    if not row: return None
    cols = [d[0] for d in get_db().execute("SELECT * FROM daily_results LIMIT 0").description]
    return dict(zip(cols, row))


def get_daily_history(days=30):
    db = get_db()
    rows = db.execute("SELECT * FROM daily_results ORDER BY date DESC LIMIT ?", (days,)).fetchall()
    cols = [d[0] for d in db.execute("SELECT * FROM daily_results LIMIT 0").description]
    db.close()
    return [dict(zip(cols, r)) for r in rows]


# ============================================================
# WRITE FUNCTIONS
# ============================================================

def record_scan(symbol, master, ml_results, feat_dict, passed, reasons):
    """Record a scan result"""
    db = get_db()

    # Serialize feature vector
    feat_keys = sorted(feat_dict.keys())
    feat_vec = np.array([feat_dict.get(k, 0) for k in feat_keys], dtype=np.float32)
    feat_blob = feat_vec.tobytes()

    db.execute("""
        INSERT INTO scans (
            timestamp, symbol, direction, confidence, master_score, passed_safety, block_reasons,
            ml_score, mean_rev_score, momentum_score, volume_score, trend_score,
            sr_score, ichimoku_score, divergence_score, session_score,
            vwap_score, hurst_score, ofi_score, entropy_score, vol_regime_score, tf_score,
            ml_models, avg_accuracy,
            rsi, stoch, bb_pos, atr_pct, hurst_val, entropy_val, vol_regime, hour,
            features
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        symbol,
        master['direction'],
        master['confidence'],
        master['score'],
        1 if passed else 0,
        json.dumps(reasons),
        master.get('ml', 0),
        master.get('mean_rev', 0),
        master.get('momentum', 0),
        master.get('volume', 0),
        master.get('trend', 0),
        master.get('sr', 0),
        master.get('ichimoku', 0),
        master.get('divergence', 0),
        master.get('session', 0),
        master.get('vwap', 0),
        master.get('hurst', 0),
        master.get('ofi', 0),
        master.get('entropy', 0),
        master.get('vol_regime', 0),
        master.get('tf', 0),
        json.dumps({n: {'acc': r['acc'], 'pred': r['pred'], 'buy': r['buy'], 'sell': r['sell']}
                     for n, r in ml_results.items()}),
        np.mean([r['acc'] for r in ml_results.values()]),
        feat_dict.get('rsi14', 0),
        feat_dict.get('stoch_k', 0),
        feat_dict.get('bb_pos', 0),
        feat_dict.get('atr_pct', 0),
        feat_dict.get('hurst', 0),
        feat_dict.get('perm_entropy', 0),
        feat_dict.get('vol_regime', 0),
        int(feat_dict.get('hour', 0)),
        feat_blob,
    ))

    scan_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

    # Update instrument stats
    db.execute("""
        INSERT INTO instrument_stats (symbol, total_scans, total_signals, last_scan, avg_confidence, avg_accuracy)
        VALUES (?, 1, ?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            total_scans = total_scans + 1,
            total_signals = total_signals + CASE WHEN ? != 0 THEN 1 ELSE 0 END,
            last_scan = ?,
            avg_confidence = (avg_confidence * total_scans + ?) / (total_scans + 1),
            avg_accuracy = (avg_accuracy * total_scans + ?) / (total_scans + 1)
    """, (
        symbol,
        1 if master['direction'] != 0 else 0,
        datetime.utcnow().isoformat(),
        master['confidence'],
        np.mean([r['acc'] for r in ml_results.values()]),
        master['direction'],
        datetime.utcnow().isoformat(),
        master['confidence'],
        np.mean([r['acc'] for r in ml_results.values()]),
    ))

    # Record model performance
    for name, r in ml_results.items():
        db.execute("""
            INSERT INTO model_performance (timestamp, symbol, model_name, accuracy, prediction)
            VALUES (?, ?, ?, ?, ?)
        """, (datetime.utcnow().isoformat(), symbol, name, r['acc'], r['pred']))

    db.commit()
    db.close()
    return scan_id


def record_trade_open(scan_id, symbol, direction, volume, entry_price, sl_price):
    """Record a trade opening"""
    db = get_db()
    db.execute("""
        INSERT INTO trades (scan_id, timestamp_open, symbol, direction, volume, entry_price, sl_price)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (scan_id, datetime.utcnow().isoformat(), symbol, direction, volume, entry_price, sl_price))

    trade_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

    db.execute("""
        UPDATE instrument_stats SET total_trades = total_trades + 1, last_trade = ?
        WHERE symbol = ?
    """, (datetime.utcnow().isoformat(), symbol))

    db.commit()
    db.close()
    return trade_id


def record_trade_close(trade_id, exit_price, pnl, peak_pnl, duration, close_reason):
    """Record a trade closing"""
    db = get_db()
    db.execute("""
        UPDATE trades SET
            timestamp_close = ?, exit_price = ?, pnl_eur = ?,
            peak_pnl = ?, duration_seconds = ?, close_reason = ?
        WHERE id = ?
    """, (datetime.utcnow().isoformat(), exit_price, pnl, peak_pnl, duration, close_reason, trade_id))

    # Update instrument win/loss stats
    trade = db.execute("SELECT symbol FROM trades WHERE id = ?", (trade_id,)).fetchone()
    if trade:
        symbol = trade[0]
        if pnl > 0:
            db.execute("UPDATE instrument_stats SET winning_trades = winning_trades + 1, total_pnl = total_pnl + ? WHERE symbol = ?", (pnl, symbol))
        else:
            db.execute("UPDATE instrument_stats SET losing_trades = losing_trades + 1, total_pnl = total_pnl + ? WHERE symbol = ?", (pnl, symbol))

        # Recalculate win rate
        stats = db.execute("SELECT winning_trades, total_trades FROM instrument_stats WHERE symbol = ?", (symbol,)).fetchone()
        if stats and stats[1] > 0:
            db.execute("UPDATE instrument_stats SET win_rate = ? WHERE symbol = ?", (stats[0] / stats[1], symbol))

    db.commit()
    db.close()


# ============================================================
# READ FUNCTIONS — Used by v5 to make better decisions
# ============================================================

def get_instrument_stats(symbol):
    """Get historical performance for an instrument"""
    db = get_db()
    row = db.execute("SELECT * FROM instrument_stats WHERE symbol = ?", (symbol,)).fetchone()
    db.close()
    if not row:
        return None
    cols = ['symbol', 'total_scans', 'total_signals', 'total_trades',
            'winning_trades', 'losing_trades', 'total_pnl', 'avg_confidence',
            'avg_accuracy', 'best_hour', 'last_scan', 'last_trade', 'win_rate']
    return dict(zip(cols, row))


def get_best_instruments(min_trades=3, min_win_rate=0.5):
    """Get instruments with best historical performance"""
    db = get_db()
    rows = db.execute("""
        SELECT symbol, win_rate, total_pnl, total_trades, avg_accuracy
        FROM instrument_stats
        WHERE total_trades >= ? AND win_rate >= ?
        ORDER BY win_rate DESC, total_pnl DESC
    """, (min_trades, min_win_rate)).fetchall()
    db.close()
    return [{'symbol': r[0], 'win_rate': r[1], 'pnl': r[2], 'trades': r[3], 'acc': r[4]} for r in rows]


def get_worst_instruments(min_trades=3, max_win_rate=0.3):
    """Get instruments to AVOID"""
    db = get_db()
    rows = db.execute("""
        SELECT symbol, win_rate, total_pnl, total_trades
        FROM instrument_stats
        WHERE total_trades >= ? AND win_rate <= ?
        ORDER BY win_rate ASC
    """, (min_trades, max_win_rate)).fetchall()
    db.close()
    return [{'symbol': r[0], 'win_rate': r[1], 'pnl': r[2], 'trades': r[3]} for r in rows]


def get_best_model_for_instrument(symbol):
    """Which ML model is most accurate for this instrument?"""
    db = get_db()
    rows = db.execute("""
        SELECT model_name, AVG(accuracy) as avg_acc, COUNT(*) as n
        FROM model_performance
        WHERE symbol = ?
        GROUP BY model_name
        ORDER BY avg_acc DESC
    """, (symbol,)).fetchall()
    db.close()
    return [{'model': r[0], 'avg_acc': r[1], 'samples': r[2]} for r in rows]


def get_best_trading_hours(symbol=None):
    """What hours produce the most winning trades?"""
    db = get_db()
    if symbol:
        rows = db.execute("""
            SELECT s.hour, COUNT(*) as signals,
                   SUM(CASE WHEN t.pnl_eur > 0 THEN 1 ELSE 0 END) as wins,
                   AVG(t.pnl_eur) as avg_pnl
            FROM scans s
            LEFT JOIN trades t ON t.scan_id = s.id
            WHERE s.symbol = ? AND s.passed_safety = 1
            GROUP BY s.hour
            ORDER BY avg_pnl DESC
        """, (symbol,)).fetchall()
    else:
        rows = db.execute("""
            SELECT s.hour, COUNT(*) as signals,
                   SUM(CASE WHEN t.pnl_eur > 0 THEN 1 ELSE 0 END) as wins,
                   AVG(t.pnl_eur) as avg_pnl
            FROM scans s
            LEFT JOIN trades t ON t.scan_id = s.id
            WHERE s.passed_safety = 1
            GROUP BY s.hour
            ORDER BY avg_pnl DESC
        """).fetchall()
    db.close()
    return [{'hour': r[0], 'signals': r[1], 'wins': r[2], 'avg_pnl': r[3]} for r in rows]


def find_similar_conditions(feat_dict, top_n=5):
    """Find past scans with similar market conditions (vector similarity)"""
    db = get_db()
    rows = db.execute("""
        SELECT id, symbol, direction, confidence, passed_safety, features,
               rsi, stoch, bb_pos, hurst_val
        FROM scans
        WHERE features IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT 500
    """).fetchall()
    db.close()

    if not rows:
        return []

    # Current feature vector
    feat_keys = sorted(feat_dict.keys())
    current = np.array([feat_dict.get(k, 0) for k in feat_keys], dtype=np.float32)

    # Compare with stored vectors
    similarities = []
    for row in rows:
        stored = np.frombuffer(row[5], dtype=np.float32)
        if len(stored) != len(current):
            continue
        # Cosine similarity
        norm = np.linalg.norm(current) * np.linalg.norm(stored)
        if norm == 0:
            continue
        sim = np.dot(current, stored) / norm
        similarities.append({
            'scan_id': row[0], 'symbol': row[1], 'direction': row[2],
            'confidence': row[3], 'passed': row[4], 'similarity': float(sim),
            'rsi': row[6], 'stoch': row[7], 'bb': row[8], 'hurst': row[9],
        })

    similarities.sort(key=lambda x: x['similarity'], reverse=True)
    return similarities[:top_n]


def get_confidence_boost(symbol, feat_dict):
    """
    Calculate a confidence adjustment based on historical knowledge.
    Returns a value between -0.1 and +0.1 to add to the master score.
    """
    boost = 0.0

    # 1. Instrument track record
    stats = get_instrument_stats(symbol)
    if stats and stats['total_trades'] >= 3:
        if stats['win_rate'] >= 0.7:
            boost += 0.05   # historically winning instrument
        elif stats['win_rate'] <= 0.3:
            boost -= 0.05   # historically losing instrument

    # 2. Similar past conditions
    similar = find_similar_conditions(feat_dict, top_n=10)
    if similar:
        # How did similar conditions work out?
        passed_similar = [s for s in similar if s['passed'] and s['similarity'] > 0.9]
        if len(passed_similar) >= 3:
            boost += 0.03  # we've seen this pattern before and traded it

    # 3. Best hour bonus
    hour = int(feat_dict.get('hour', 12))
    best_hours = get_best_trading_hours(symbol)
    if best_hours:
        best_hour_list = [h['hour'] for h in best_hours if h['avg_pnl'] and h['avg_pnl'] > 0]
        if hour in best_hour_list:
            boost += 0.02  # historically good hour for this instrument

    return max(-0.1, min(0.1, boost))


# ============================================================
# MODEL CACHE — Train once, reuse for 30 minutes
# ============================================================
import pickle

MODEL_CACHE_DIR = os.path.join(os.path.dirname(DB_PATH), 'model_cache')
MODEL_CACHE_TTL = 1800  # 30 minutes in seconds

def save_model_cache(symbol, models_dict, accuracy_dict):
    """Save trained models to disk"""
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    cache = {
        'models': models_dict,
        'accuracy': accuracy_dict,
        'timestamp': datetime.utcnow().isoformat(),
        'epoch': time.time(),
    }
    path = os.path.join(MODEL_CACHE_DIR, f"{symbol}.pkl")
    try:
        with open(path, 'wb') as f:
            pickle.dump(cache, f)
    except:
        pass

def load_model_cache(symbol):
    """Load cached models if they exist and are fresh (< 30 min old)"""
    path = os.path.join(MODEL_CACHE_DIR, f"{symbol}.pkl")
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            cache = pickle.load(f)
        age = time.time() - cache.get('epoch', 0)
        if age > MODEL_CACHE_TTL:
            return None  # stale
        return cache
    except:
        return None

def is_model_cached(symbol):
    """Check if a fresh cached model exists"""
    return load_model_cache(symbol) is not None

def clear_model_cache():
    """Clear all cached models"""
    if os.path.exists(MODEL_CACHE_DIR):
        import shutil
        shutil.rmtree(MODEL_CACHE_DIR)


def get_algo_regime_performance(symbol, hurst_val):
    """
    From YouTube: 'None of them work all the time — are there patterns to WHEN they work?'
    Track which algos perform best in which regime (trending vs mean-reverting).
    Returns a dict of algo weight adjustments based on historical performance.
    """
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS algo_regime_perf (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, symbol TEXT,
            regime TEXT, algo_name TEXT, algo_score REAL,
            trade_outcome REAL
        )
    """)

    # Determine current regime
    if hurst_val < 0.45:
        regime = 'mean_reverting'
    elif hurst_val > 0.55:
        regime = 'trending'
    else:
        regime = 'random_walk'

    # Get historical performance of algos in this regime
    rows = db.execute("""
        SELECT algo_name, AVG(algo_score * CASE WHEN trade_outcome > 0 THEN 1 ELSE -1 END) as effectiveness, COUNT(*)
        FROM algo_regime_perf
        WHERE symbol = ? AND regime = ? AND trade_outcome IS NOT NULL
        GROUP BY algo_name
        HAVING COUNT(*) >= 5
    """, (symbol, regime)).fetchall()

    db.close()

    adjustments = {}
    for name, eff, count in rows:
        if eff > 0.1:
            adjustments[name] = 1.3  # this algo works well in this regime, boost 30%
        elif eff < -0.1:
            adjustments[name] = 0.5  # this algo fails in this regime, reduce 50%

    return adjustments, regime


def record_algo_regime(symbol, regime, individual_scores, outcome_pnl=None):
    """Record algo performance per regime for learning"""
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS algo_regime_perf (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, symbol TEXT,
            regime TEXT, algo_name TEXT, algo_score REAL,
            trade_outcome REAL
        )
    """)
    for name, score in individual_scores.items():
        if abs(score) > 0.1:  # only track active signals
            db.execute("""
                INSERT INTO algo_regime_perf (timestamp, symbol, regime, algo_name, algo_score, trade_outcome)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (datetime.utcnow().isoformat(), symbol, regime, name, score, outcome_pnl))
    db.commit()
    db.close()


def get_algo_crossing_features(individual_scores, ml_results, tf_signals):
    """
    Build a feature vector from algo scores + ML predictions + TF alignment.
    This vector is what the neural network learns patterns from.
    """
    features = []

    # Individual algo scores (10 values)
    algo_names = ['MeanRev', 'Momentum', 'Trend', 'S/R', 'Ichimoku', 'VWAP', 'Hurst', 'OFI', 'Divergence', 'VolRegime']
    for name in algo_names:
        features.append(individual_scores.get(name, 0))

    # Algo crossings — do algos agree or disagree? (key patterns)
    trend = individual_scores.get('Trend', 0)
    meanrev = individual_scores.get('MeanRev', 0)
    vwap = individual_scores.get('VWAP', 0)
    ichi = individual_scores.get('Ichimoku', 0)
    mom = individual_scores.get('Momentum', 0)

    # Trend vs MeanRev crossing (most important — are we trending or reverting?)
    features.append(trend * meanrev)  # positive = agree, negative = conflict
    # Trend vs VWAP crossing
    features.append(trend * vwap)
    # Ichimoku vs MeanRev crossing
    features.append(ichi * meanrev)
    # Momentum vs VWAP crossing
    features.append(mom * vwap)
    # Number of algos agreeing BUY
    n_buy = sum(1 for v in individual_scores.values() if v > 0.3)
    n_sell = sum(1 for v in individual_scores.values() if v < -0.3)
    features.append(n_buy)
    features.append(n_sell)
    features.append(n_buy - n_sell)  # net direction

    # ML model agreement
    if ml_results:
        ml_buy = sum(1 for r in ml_results.values() if r.get('pred', 0) == 1)
        ml_sell = sum(1 for r in ml_results.values() if r.get('pred', 0) == -1)
        features.append(ml_buy)
        features.append(ml_sell)
        avg_buy_conf = np.mean([r.get('buy', 0) for r in ml_results.values()])
        avg_sell_conf = np.mean([r.get('sell', 0) for r in ml_results.values()])
        features.append(avg_buy_conf)
        features.append(avg_sell_conf)
    else:
        features.extend([0, 0, 0, 0])

    # TF alignment
    if tf_signals:
        tf_buy = sum(1 for v in tf_signals.values() if v > 0)
        tf_sell = sum(1 for v in tf_signals.values() if v < 0)
        features.append(tf_buy)
        features.append(tf_sell)
        features.append(tf_buy - tf_sell)
    else:
        features.extend([0, 0, 0])

    return np.array(features, dtype=np.float32)


def record_algo_crossing(symbol, crossing_features, direction, outcome_pnl=None):
    """Store algo crossing pattern for neural network training"""
    db = get_db()
    db.execute("CREATE TABLE IF NOT EXISTS algo_crossings ("
               "id INTEGER PRIMARY KEY AUTOINCREMENT,"
               "timestamp TEXT, symbol TEXT,"
               "features BLOB, direction INTEGER,"
               "outcome_pnl REAL)")
    db.execute("INSERT INTO algo_crossings (timestamp, symbol, features, direction, outcome_pnl) VALUES (?,?,?,?,?)",
               (datetime.utcnow().isoformat(), symbol, crossing_features.tobytes(), direction, outcome_pnl))
    db.commit()
    db.close()


def get_crossing_training_data(min_samples=50):
    """Get historical algo crossings for training the neural network"""
    db = get_db()
    try:
        rows = db.execute("SELECT features, direction, outcome_pnl FROM algo_crossings WHERE outcome_pnl IS NOT NULL").fetchall()
    except:
        rows = []
    db.close()

    if len(rows) < min_samples:
        return None, None

    X = np.array([np.frombuffer(r[0], dtype=np.float32) for r in rows])
    # Label: 1 if profitable, 0 if loss
    y = np.array([1 if r[2] and r[2] > 0 else 0 for r in rows])
    return X, y


def print_knowledge_summary():
    """Print a summary of what the system has learned"""
    db = get_db()

    total_scans = db.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    total_trades = db.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    total_pnl = db.execute("SELECT COALESCE(SUM(pnl_eur), 0) FROM trades").fetchone()[0]
    wins = db.execute("SELECT COUNT(*) FROM trades WHERE pnl_eur > 0").fetchone()[0]

    print(f"\n[KB] ========== KNOWLEDGE BASE ==========")
    print(f"[KB] Total scans: {total_scans}")
    print(f"[KB] Total trades: {total_trades}")
    if total_trades > 0:
        print(f"[KB] Win rate: {wins}/{total_trades} ({wins/total_trades:.0%})")
        print(f"[KB] Total P&L: EUR {total_pnl:.2f}")

    # Best instruments
    best = get_best_instruments(min_trades=1, min_win_rate=0.0)
    if best:
        print(f"[KB] Instruments tracked: {len(best)}")
        for b in best[:5]:
            print(f"[KB]   {b['symbol']:8s} WR:{b['win_rate']:.0%} PnL:{b['pnl']:.2f} Trades:{b['trades']}")

    db.close()


# Initialize DB on import
get_db().close()
