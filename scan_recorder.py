"""
Scan Recorder — Store every scan cycle in SQLite
==================================================
Two tables:
1. scan_rounds — one row per scan cycle (timestamp, instruments scanned, best signal)
2. scan_signals — one row per instrument per cycle (all 11 layer scores)

These tables feed the web dashboard and future ML training.
"""

import sqlite3
import json
from datetime import datetime

DB_PATH = r"C:\claude\knowledge.db"


def init_volume_table():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS instrument_volumes (
            symbol TEXT PRIMARY KEY,
            volume REAL NOT NULL,
            tp_target REAL NOT NULL,
            category TEXT DEFAULT 'crypto',
            enabled INTEGER DEFAULT 1,
            updated_at TEXT
        )
    """)
    # Insert defaults if empty
    count = db.execute("SELECT COUNT(*) FROM instrument_volumes").fetchone()[0]
    if count == 0:
        defaults = [
            ('BTCUSD', 0.02, 80, 'crypto'),
            ('ETHUSD', 0.3, 8, 'crypto'),
            ('SOLUSD', 1.9, 0.8, 'crypto'),
            ('XRPUSD', 190, 0.008, 'crypto'),
            ('ADAUSD', 310, 0.005, 'crypto'),
            ('LTCUSD', 1.9, 0.8, 'crypto'),
            ('DOGUSD', 510, 0.003, 'crypto'),
            ('BNBUSD', 0.31, 5, 'crypto'),
            ('DOTUSD', 77, 0.02, 'crypto'),
            ('LNKUSD', 15, 0.1, 'crypto'),
            ('AVXUSD', 15, 0.1, 'crypto'),
            ('UNIUSD', 51, 0.03, 'crypto'),
            ('EURUSD', 0.1, 0.0015, 'forex'),
            ('GBPUSD', 0.1, 0.0015, 'forex'),
            ('USDJPY', 0.1, 0.15, 'forex'),
            ('USDCHF', 0.1, 0.0015, 'forex'),
            ('AUDUSD', 0.1, 0.0015, 'forex'),
            ('NZDUSD', 0.1, 0.0015, 'forex'),
            ('USDCAD', 0.1, 0.0015, 'forex'),
            ('EURGBP', 0.1, 0.0012, 'forex'),
            ('EURJPY', 0.1, 0.15, 'forex'),
            ('GBPJPY', 0.1, 0.15, 'forex'),
            ('XAUUSD', 0.01, 3.0, 'commodities'),
            ('XAGUSD', 0.1, 0.05, 'commodities'),
            ('XTIUSD', 0.1, 0.3, 'commodities'),
            ('XBRUSD', 0.1, 0.3, 'commodities'),
            ('US500', 0.1, 5.0, 'indices'),
            ('US30', 0.1, 30.0, 'indices'),
            ('USTEC', 0.1, 15.0, 'indices'),
            ('DE40', 0.1, 10.0, 'indices'),
        ]
        for sym, vol, tp, cat in defaults:
            db.execute("INSERT OR IGNORE INTO instrument_volumes VALUES (?,?,?,?,1,?)",
                      (sym, vol, tp, cat, datetime.utcnow().isoformat()))
    db.commit()
    db.close()


def get_volume(symbol):
    """Get volume and TP for a symbol from DB"""
    db = sqlite3.connect(DB_PATH)
    row = db.execute("SELECT volume, tp_target FROM instrument_volumes WHERE symbol = ? AND enabled = 1", (symbol,)).fetchone()
    db.close()
    if row: return {'vol': row[0], 'tp': row[1]}
    return None


def set_volume(symbol, volume, tp_target=None):
    """Update volume for a symbol"""
    db = sqlite3.connect(DB_PATH)
    if tp_target is not None:
        db.execute("UPDATE instrument_volumes SET volume = ?, tp_target = ?, updated_at = ? WHERE symbol = ?",
                  (volume, tp_target, datetime.utcnow().isoformat(), symbol))
    else:
        db.execute("UPDATE instrument_volumes SET volume = ?, updated_at = ? WHERE symbol = ?",
                  (volume, datetime.utcnow().isoformat(), symbol))
    db.commit()
    db.close()


def get_all_volumes():
    """Get all instrument volumes"""
    db = sqlite3.connect(DB_PATH)
    rows = db.execute("SELECT symbol, volume, tp_target, category, enabled FROM instrument_volumes ORDER BY category, symbol").fetchall()
    db.close()
    return [{'symbol': r[0], 'volume': r[1], 'tp': r[2], 'category': r[3], 'enabled': r[4]} for r in rows]


# Initialize on import
init_volume_table()


def init_params_table():
    """Store all trading parameters in DB — editable via /settings"""
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS trading_params (
            key TEXT PRIMARY KEY,
            value REAL NOT NULL,
            description TEXT,
            category TEXT DEFAULT 'general'
        )
    """)
    # Insert defaults if empty
    count = db.execute("SELECT COUNT(*) FROM trading_params").fetchone()[0]
    if count == 0:
        defaults = [
            ('MIN_CONFIDENCE', 0.25, 'Minimum confidence to open trade', 'trading'),
            ('MIN_EQUITY', 5.0, 'Stop trading if equity below this (EUR)', 'risk'),
            ('TARGET_EUR', 0.50, 'Trailing stop activation (EUR profit)', 'trailing'),
            ('TRAIL_BUF', 0.25, 'Trailing stop buffer (EUR behind peak)', 'trailing'),
            ('MAX_LOSS_EUR', 3.0, 'Max loss per trade before emergency close (EUR)', 'risk'),
            ('SCAN_INTERVAL', 60, 'Seconds between scans', 'general'),
            ('BG_SCAN_INTERVAL', 60, 'Seconds between background scans during monitoring', 'general'),
            ('MIN_ML_ACCURACY', 0.50, 'Minimum ML model accuracy', 'filters'),
            ('MIN_ML_AGREE', 3, 'Minimum ML models that must agree', 'filters'),
            ('MIN_TF_AGREE', 3, 'Minimum timeframes that must agree', 'filters'),
            ('SL_MULTIPLIER', 1.5, 'Stop loss distance = TP * this multiplier', 'risk'),
            ('LOOKFORWARD', 20, 'Bars to look ahead for labeling', 'ml'),
        ]
        for key, val, desc, cat in defaults:
            db.execute("INSERT OR IGNORE INTO trading_params VALUES (?,?,?,?)", (key, val, desc, cat))
    db.commit()
    db.close()


def get_param(key, default=None):
    """Get a trading parameter from DB"""
    db = sqlite3.connect(DB_PATH)
    row = db.execute("SELECT value FROM trading_params WHERE key = ?", (key,)).fetchone()
    db.close()
    return row[0] if row else default


def set_param(key, value):
    """Set a trading parameter — creates if not exists"""
    db = sqlite3.connect(DB_PATH)
    db.execute("INSERT OR REPLACE INTO trading_params (key, value, description, category) VALUES (?, ?, ?, ?)",
               (key, value, '', 'settings'))
    db.commit()
    db.close()


def get_all_params():
    """Get all trading parameters"""
    db = sqlite3.connect(DB_PATH)
    rows = db.execute("SELECT key, value, description, category FROM trading_params ORDER BY category, key").fetchall()
    db.close()
    return [{'key': r[0], 'value': r[1], 'description': r[2], 'category': r[3]} for r in rows]


# Initialize on import
init_params_table()


def init_tables():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS scan_rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cycle_number INTEGER,
            instruments_scanned INTEGER,
            best_symbol TEXT,
            best_direction TEXT,
            best_confidence REAL,
            best_passed INTEGER,
            scan_duration_ms INTEGER,
            news_headline_count INTEGER,
            news_overall_score REAL
        );

        CREATE TABLE IF NOT EXISTS scan_signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            round_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,

            -- Final decision
            direction TEXT,
            confidence REAL,
            base_confidence REAL,
            passed_safety INTEGER,
            block_reasons TEXT,

            -- ML Models
            xgb_pred TEXT, xgb_acc REAL, xgb_buy REAL, xgb_sell REAL,
            lgb_pred TEXT, lgb_acc REAL, lgb_buy REAL, lgb_sell REAL,
            rf_pred TEXT, rf_acc REAL, rf_buy REAL, rf_sell REAL,
            ml_avg_acc REAL,

            -- Neural Brain
            brain_direction TEXT,
            brain_confidence REAL,
            brain_score REAL,

            -- TCN
            tcn_direction TEXT,
            tcn_score REAL,

            -- Timeframes
            tf_m5 TEXT, tf_h1 TEXT, tf_h4 TEXT, tf_d1 TEXT,
            tf_agree_count INTEGER,

            -- Rule Algos (individual scores)
            algo_mean_rev REAL,
            algo_momentum REAL,
            algo_trend REAL,
            algo_sr REAL,
            algo_ichimoku REAL,
            algo_vwap REAL,
            algo_ofi REAL,
            algo_divergence REAL,
            algo_vol_regime REAL,

            -- Monte Carlo
            mc_buy_tp_prob REAL,
            mc_sell_tp_prob REAL,
            mc_buy_edge REAL,
            mc_sell_edge REAL,
            mc_score REAL,

            -- Smart Money
            smc_phase TEXT,
            smc_score REAL,

            -- News
            news_sentiment TEXT,
            news_score REAL,
            news_article_count INTEGER,

            -- Strategy Selector
            strat_best TEXT,
            strat_confidence REAL,
            strat_score REAL,

            -- BTC specific
            btc_score REAL,
            btc_weekend REAL,
            btc_liquidation REAL,

            -- Price at scan time
            price_bid REAL,
            price_ask REAL,
            price_spread REAL,

            FOREIGN KEY (round_id) REFERENCES scan_rounds(id)
        );

        CREATE INDEX IF NOT EXISTS idx_rounds_time ON scan_rounds(timestamp);
        CREATE INDEX IF NOT EXISTS idx_signals_round ON scan_signals(round_id);
        CREATE INDEX IF NOT EXISTS idx_signals_symbol ON scan_signals(symbol);
    """)
    db.commit()
    db.close()


def record_round(cycle_number, instruments_scanned, best_symbol, best_direction,
                 best_confidence, best_passed, scan_duration_ms,
                 news_count=0, news_score=0):
    """Record a scan round (one row per cycle)"""
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        INSERT INTO scan_rounds (timestamp, cycle_number, instruments_scanned,
            best_symbol, best_direction, best_confidence, best_passed,
            scan_duration_ms, news_headline_count, news_overall_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(), cycle_number, instruments_scanned,
        best_symbol, best_direction, best_confidence, 1 if best_passed else 0,
        scan_duration_ms, news_count, news_score
    ))
    round_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    db.commit()
    db.close()
    return round_id


def record_signal(round_id, symbol, master, ml, tf_sig, individual,
                  brain_details=None, tcn_score=0, mc_details=None,
                  smc_details=None, news_details=None, strat_details=None,
                  btc_details=None, price_bid=0, price_ask=0):
    """Record one instrument's signal for a round"""
    db = sqlite3.connect(DB_PATH)

    # Extract ML model details
    xgb = ml.get('XGB', {}); lgb_m = ml.get('LGB', {}); rf = ml.get('RF', {})
    sig_map = {-1: 'SELL', 0: 'WAIT', 1: 'BUY'}

    # TF directions
    tf_map = lambda v: 'UP' if v > 0 else ('DN' if v < 0 else '--')

    # Individual algos
    ind = individual or {}

    # Brain
    brain = brain_details or {}
    brain_price = brain.get('price', {}) if isinstance(brain, dict) else {}

    # MC
    mc = mc_details or {}

    # SMC
    smc = smc_details or {}

    # News
    news = news_details or {}

    # Strategy
    strat = strat_details or {}

    # BTC
    btc = btc_details or {}

    db.execute("""
        INSERT INTO scan_signals (
            round_id, timestamp, symbol,
            direction, confidence, base_confidence, passed_safety, block_reasons,
            xgb_pred, xgb_acc, xgb_buy, xgb_sell,
            lgb_pred, lgb_acc, lgb_buy, lgb_sell,
            rf_pred, rf_acc, rf_buy, rf_sell,
            ml_avg_acc,
            brain_direction, brain_confidence, brain_score,
            tcn_direction, tcn_score,
            tf_m5, tf_h1, tf_h4, tf_d1, tf_agree_count,
            algo_mean_rev, algo_momentum, algo_trend, algo_sr,
            algo_ichimoku, algo_vwap, algo_ofi, algo_divergence, algo_vol_regime,
            mc_buy_tp_prob, mc_sell_tp_prob, mc_buy_edge, mc_sell_edge, mc_score,
            smc_phase, smc_score,
            news_sentiment, news_score, news_article_count,
            strat_best, strat_confidence, strat_score,
            btc_score, btc_weekend, btc_liquidation,
            price_bid, price_ask, price_spread
        ) VALUES (
            ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?
        )
    """, (
        round_id, datetime.utcnow().isoformat(), symbol,
        sig_map.get(master.get('direction', 0), 'WAIT'),
        master.get('confidence', 0),
        master.get('_base_confidence', master.get('confidence', 0)),
        1 if master.get('_passed', False) else 0,
        json.dumps(master.get('_reasons', [])),

        sig_map.get(xgb.get('pred', 0), '?'), xgb.get('acc', 0), xgb.get('buy', 0), xgb.get('sell', 0),
        sig_map.get(lgb_m.get('pred', 0), '?'), lgb_m.get('acc', 0), lgb_m.get('buy', 0), lgb_m.get('sell', 0),
        sig_map.get(rf.get('pred', 0), '?'), rf.get('acc', 0), rf.get('buy', 0), rf.get('sell', 0),
        sum(r.get('acc', 0) for r in ml.values()) / max(len(ml), 1),

        brain_price.get('direction', '?'), brain_price.get('confidence', 0), brain.get('score', 0) if isinstance(brain, dict) and 'score' not in brain.get('price', {}) else 0,
        'BUY' if tcn_score > 0 else ('SELL' if tcn_score < 0 else 'HOLD'), tcn_score,

        tf_map(tf_sig.get('M5', 0)), tf_map(tf_sig.get('H1', 0)),
        tf_map(tf_sig.get('H4', 0)), tf_map(tf_sig.get('D1', 0)),
        sum(1 for v in tf_sig.values() if v != 0),

        ind.get('MeanRev', 0), ind.get('Momentum', 0), ind.get('Trend', 0), ind.get('S/R', 0),
        ind.get('Ichimoku', 0), ind.get('VWAP', 0), ind.get('OFI', 0),
        ind.get('Divergence', 0), ind.get('VolRegime', 0),

        mc.get('buy_tp_prob', 0), mc.get('sell_tp_prob', 0),
        mc.get('buy_edge', 0), mc.get('sell_edge', 0), mc.get('score', 0),

        smc.get('phase', 'unknown'), smc.get('score', 0) if isinstance(smc, dict) and 'score' in smc else 0,

        'BULLISH' if news.get('normalized', 0) > 0.1 else ('BEARISH' if news.get('normalized', 0) < -0.1 else 'NEUTRAL'),
        news.get('normalized', 0), news.get('count', 0),

        strat.get('best_strategy', 'none'), strat.get('confidence', 0), strat.get('score', 0) if isinstance(strat, dict) and 'score' in strat else 0,

        btc.get('score', 0) if isinstance(btc, dict) and 'score' in btc else (btc if isinstance(btc, (int, float)) else 0),
        btc.get('WeekendDrift', 0) if isinstance(btc, dict) else 0,
        btc.get('Liquidation', 0) if isinstance(btc, dict) else 0,

        price_bid, price_ask, price_ask - price_bid if price_ask and price_bid else 0,
    ))

    db.commit()
    db.close()


# Initialize tables on import
init_tables()
