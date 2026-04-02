"""
Instrument Optimizer — Per-Instrument Parameter Tuning
========================================================
Each instrument gets its OWN optimal parameters based on 1 year of history.

Process:
1. Load historical scan_signals from DB
2. Compare confidence levels with actual price movement after signal
3. Determine optimal MIN_CONFIDENCE per instrument
4. Determine optimal TP and SL per instrument based on volatility
5. Find which algorithms are most predictive per instrument
6. Store per-instrument params in DB

From book "Liquidity, Markets and Trading in Action":
- Spread costs vary per instrument — TP must exceed spread cost
- Market impact varies by liquidity — volume must match liquidity
- Price discovery quality differs — some instruments trend more predictably
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import sqlite3
import MetaTrader5 as mt5
from datetime import datetime
import os, sys, time

sys.path.insert(0, r"C:\claude")

DB_PATH = r"C:\claude\knowledge.db"
MT5_PATH = r"C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe"


def init_instrument_params_table():
    """Per-instrument parameters table — every instrument gets its own trading config"""
    db = sqlite3.connect(DB_PATH)
    # Check if table has new columns, if not, drop and recreate
    try:
        db.execute("SELECT min_ml_agree, expected_daily_move, vol_coefficient FROM instrument_params LIMIT 1")
    except:
        db.execute("DROP TABLE IF EXISTS instrument_params")
    db.execute("""
        CREATE TABLE IF NOT EXISTS instrument_params (
            symbol TEXT PRIMARY KEY,
            min_confidence REAL DEFAULT 0.25,
            min_ml_agree INTEGER DEFAULT 2,
            min_tf_agree INTEGER DEFAULT 2,
            min_ml_accuracy REAL DEFAULT 0.35,
            optimal_tp REAL,
            optimal_sl REAL,
            sl_multiplier REAL DEFAULT 1.5,
            optimal_volume REAL,
            target_eur REAL DEFAULT 0.50,
            trail_buf REAL DEFAULT 0.25,
            max_loss_eur REAL DEFAULT 3.0,
            vol_coefficient REAL DEFAULT 2.0,
            best_algo TEXT,
            worst_algo TEXT,
            avg_spread_pct REAL,
            avg_volatility REAL,
            trend_strength REAL,
            mean_reversion_strength REAL,
            best_hour INTEGER,
            worst_hour INTEGER,
            win_rate_at_25pct REAL,
            win_rate_at_50pct REAL,
            profit_factor REAL,
            total_simulated_trades INTEGER,
            expected_daily_move REAL,
            expected_hold_hours REAL,
            h1_atr REAL,
            last_optimized TEXT
        )
    """)
    db.commit()
    db.close()


def analyze_instrument(symbol, df_m5, df_h1=None):
    """
    Deep analysis of one instrument to find optimal parameters.
    Simulates thousands of trades at different confidence levels.
    """
    print(f"\n{'='*50}")
    print(f"  OPTIMIZING: {symbol}")
    print(f"{'='*50}")

    close = df_m5['close'].values
    high = df_m5['high'].values
    low = df_m5['low'].values
    volume = df_m5['tick_volume'].values
    n = len(close)

    results = {}

    # 1. SPREAD ANALYSIS (from book: spread is real cost)
    print(f"  [1/7] Analyzing spread costs...")
    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)
    if tick and tick.bid > 0:
        spread = tick.ask - tick.bid
        spread_pct = spread / tick.bid * 100
        results['spread'] = spread
        results['spread_pct'] = spread_pct
        print(f"    Spread: {spread:.5f} ({spread_pct:.4f}%)")
    else:
        results['spread_pct'] = 0.01

    # 2. VOLATILITY ANALYSIS
    print(f"  [2/7] Analyzing volatility...")
    returns = np.diff(close) / close[:-1]
    vol_5min = np.std(returns) * 100  # per-bar volatility in %
    vol_hourly = vol_5min * np.sqrt(12)  # ~hourly
    vol_daily = vol_5min * np.sqrt(12 * 24)  # ~daily

    # ATR for optimal TP/SL
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr_series = pd.Series(tr).rolling(14).mean()
    atr_14 = atr_series.iloc[-20:].mean()  # average last 20 bars, not just last 1
    atr_pct = atr_14 / close[-1] * 100

    results['vol_per_bar'] = vol_5min
    results['vol_daily'] = vol_daily
    results['atr'] = atr_14
    results['atr_pct'] = atr_pct
    print(f"    Vol/bar: {vol_5min:.4f}% | Daily: {vol_daily:.2f}% | ATR: {atr_14:.5f} ({atr_pct:.3f}%)")

    # 3. OPTIMAL TP/SL (TP must exceed spread, SL based on ATR)
    print(f"  [3/7] Calculating optimal TP/SL...")
    # TP should be at least 3x the spread cost (from book: trading costs reduce returns)
    min_tp = results.get('spread', 0) * 3
    # Optimal TP = 1.5x ATR (realistic target)
    optimal_tp = max(atr_14 * 1.5, min_tp)
    # SL = 1.5x TP
    optimal_sl = optimal_tp * 1.5

    results['optimal_tp'] = optimal_tp
    results['optimal_sl'] = optimal_sl
    print(f"    Optimal TP: {optimal_tp:.5f} | SL: {optimal_sl:.5f}")

    # 4. TREND vs MEAN REVERSION ANALYSIS
    print(f"  [4/7] Analyzing trend vs mean reversion...")

    # Hurst exponent
    def hurst(series, max_lag=100):
        lags = [2, 4, 8, 16, 32, 64]
        lags = [l for l in lags if l < len(series)]
        if len(lags) < 2: return 0.5
        tau = [np.std(series[l:] - series[:-l]) for l in lags]
        try:
            reg = np.polyfit(np.log(lags), np.log(np.array(tau) + 1e-10), 1)
            return reg[0]
        except:
            return 0.5

    h = hurst(close[-5000:] if len(close) > 5000 else close)
    results['hurst'] = h

    # Autocorrelation of returns (positive = trending, negative = mean reverting)
    if len(returns) > 100:
        autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1]
    else:
        autocorr = 0
    results['autocorr'] = autocorr

    trend_str = "TRENDING" if h > 0.55 else ("MEAN-REVERTING" if h < 0.45 else "RANDOM")
    results['regime'] = trend_str
    print(f"    Hurst: {h:.3f} | Autocorr: {autocorr:.4f} | Regime: {trend_str}")

    # 5. SIMULATE TRADES AT DIFFERENT CONFIDENCE LEVELS
    print(f"  [5/7] Simulating trades at various confidence levels...")

    # We simulate by taking every Nth bar and checking if price hits TP/SL
    # From book: include spread cost in simulation (transaction costs are real enemy)
    lookforward = 30  # bars to look ahead
    spacing = 20  # check every 20 bars
    spread_cost = results.get('spread', 0)
    tp = optimal_tp - spread_cost  # TP reduced by spread (cost of entry)
    sl = optimal_sl + spread_cost  # SL widened by spread (slippage)
    if tp <= 0:
        tp = optimal_tp  # fallback if spread > TP

    # Test BUY and SELL separately
    for direction_name, direction in [("BUY", 1), ("SELL", -1)]:
        wins = 0
        losses = 0
        total_pnl = 0

        for i in range(200, n - lookforward, spacing):
            entry = close[i]

            if direction == 1:  # BUY
                tp_price = entry + tp
                sl_price = entry - sl
            else:  # SELL
                tp_price = entry - tp
                sl_price = entry + sl

            for j in range(i + 1, min(i + lookforward + 1, n)):
                if direction == 1:
                    if low[j] <= sl_price:
                        losses += 1; total_pnl -= sl; break
                    if high[j] >= tp_price:
                        wins += 1; total_pnl += tp; break
                else:
                    if high[j] >= sl_price:
                        losses += 1; total_pnl -= sl; break
                    if low[j] <= tp_price:
                        wins += 1; total_pnl += tp; break

        total = wins + losses
        wr = wins / total if total > 0 else 0
        pf = (wins * tp) / (losses * sl) if losses > 0 else 10
        results[f'{direction_name.lower()}_win_rate'] = wr
        results[f'{direction_name.lower()}_profit_factor'] = pf
        results[f'{direction_name.lower()}_trades'] = total
        print(f"    {direction_name}: WR={wr:.1%} PF={pf:.2f} ({total} trades)")

    # 6. BEST TRADING HOURS
    print(f"  [6/7] Finding best trading hours...")
    if hasattr(df_m5.index, 'hour'):
        hourly_vol = {}
        for hour in range(24):
            mask = df_m5.index.hour == hour
            if mask.sum() > 100:
                hour_close = close[mask]
                hour_returns = np.diff(hour_close) / (hour_close[:-1] + 1e-10)
                hourly_vol[hour] = np.std(hour_returns) if len(hour_returns) > 10 else 0

        if hourly_vol:
            best_hour = max(hourly_vol, key=hourly_vol.get)
            worst_hour = min(hourly_vol, key=hourly_vol.get)
            results['best_hour'] = best_hour
            results['worst_hour'] = worst_hour
            print(f"    Best hour: {best_hour}:00 UTC | Worst: {worst_hour}:00 UTC")

    # 7. CONFIDENCE vs REALITY CHECK
    print(f"  [7/8] Checking confidence vs real price movements...")

    # Get all past scan_signals for this instrument
    db = sqlite3.connect(DB_PATH)
    past_signals = db.execute("""
        SELECT s.timestamp, s.direction, s.confidence, s.price_bid
        FROM scan_signals s
        WHERE s.symbol = ? AND s.confidence > 0 AND s.price_bid > 0
        ORDER BY s.timestamp
    """, (symbol,)).fetchall()
    db.close()

    # For each past signal, check if price moved in the predicted direction
    # by looking at M5 data after that timestamp
    conf_buckets = {}  # {confidence_bucket: [win, lose]}
    if past_signals and len(df_m5) > 100:
        df_times = df_m5.index
        for ts_str, direction, conf, price_at_signal in past_signals:
            try:
                from datetime import datetime as dt2
                sig_time = dt2.fromisoformat(ts_str.replace('+00:00', ''))

                # Find the bar index closest to signal time
                time_diffs = abs(df_times - pd.Timestamp(sig_time))
                if time_diffs.min() > pd.Timedelta(minutes=30):
                    continue  # signal too far from any M5 bar
                idx = time_diffs.argmin()

                if idx + 20 >= len(close):
                    continue  # not enough future data

                # What happened in next 20 bars?
                future_high = high[idx+1:idx+21].max()
                future_low = low[idx+1:idx+21].min()
                entry = close[idx]

                tp_local = optimal_tp
                sl_local = optimal_sl

                if direction == 'BUY':
                    won = (future_high - entry) >= tp_local
                elif direction == 'SELL':
                    won = (entry - future_low) >= tp_local
                else:
                    continue

                # Bucket by confidence level (5% intervals)
                bucket = int(conf * 100 / 5) * 5  # 0, 5, 10, 15, 20, ...
                if bucket not in conf_buckets:
                    conf_buckets[bucket] = [0, 0]
                if won:
                    conf_buckets[bucket][0] += 1
                else:
                    conf_buckets[bucket][1] += 1
            except:
                continue

    if conf_buckets:
        print(f"    Confidence vs Win Rate (from {sum(sum(v) for v in conf_buckets.values())} historical signals):")
        optimal_conf_from_data = 0.20  # default
        for bucket in sorted(conf_buckets.keys()):
            wins, losses = conf_buckets[bucket]
            total = wins + losses
            if total >= 3:
                wr = wins / total
                print(f"      {bucket}%-{bucket+5}%: WR={wr:.0%} ({wins}W/{losses}L)")
                # Find lowest confidence where WR > 55%
                if wr >= 0.55 and optimal_conf_from_data == 0.20:
                    optimal_conf_from_data = bucket / 100
        results['confidence_from_data'] = optimal_conf_from_data
        print(f"    >> Data-driven optimal confidence: {optimal_conf_from_data:.0%}")
    else:
        print(f"    No historical signals to compare (need to run Ralph first)")
        results['confidence_from_data'] = None

    # 8. DETERMINE FINAL OPTIMAL CONFIDENCE
    print(f"  [8/8] Determining final optimal confidence threshold...")
    buy_wr = results.get('buy_win_rate', 0.5)
    sell_wr = results.get('sell_win_rate', 0.5)
    avg_wr = (buy_wr + sell_wr) / 2

    # If instrument is reliably trending or reverting, lower confidence needed
    if h > 0.6 or h < 0.4:
        min_conf = 0.15  # strong regime = more predictable
    elif avg_wr > 0.55:
        min_conf = 0.20  # naturally good win rate
    else:
        min_conf = 0.25  # default

    # Override with data-driven confidence if available (more reliable than theory)
    data_conf = results.get('confidence_from_data')
    if data_conf is not None and data_conf > 0:
        min_conf = data_conf
        print(f"    Using DATA-DRIVEN confidence: {min_conf:.0%} (from historical signal analysis)")
    else:
        print(f"    Using THEORETICAL confidence: {min_conf:.0%} (no historical data yet)")

    results['optimal_confidence'] = min_conf
    print(f"    Final MIN_CONFIDENCE: {min_conf:.0%}")

    # Determine best/worst algo for this instrument
    if h > 0.55:
        results['best_algo'] = 'Trend,Momentum,Ichimoku'
        results['worst_algo'] = 'MeanRev,VWAP'
    elif h < 0.45:
        results['best_algo'] = 'MeanRev,VWAP,VolRegime'
        results['worst_algo'] = 'Trend,Momentum'
    else:
        results['best_algo'] = 'ALL'
        results['worst_algo'] = 'NONE'

    # Set per-instrument filter params based on analysis
    # Trending instruments: need fewer ML models to agree (trend is the signal)
    # Mean-reverting: need more confirmation (reversals are tricky)
    if h > 0.55:
        results['min_ml_agree'] = 2
        results['min_tf_agree'] = 2
        results['min_ml_accuracy'] = 0.35
    elif h < 0.45:
        results['min_ml_agree'] = 2
        results['min_tf_agree'] = 3  # need more TF confirm for reversals
        results['min_ml_accuracy'] = 0.40
    else:
        results['min_ml_agree'] = 2
        results['min_tf_agree'] = 2
        results['min_ml_accuracy'] = 0.35

    # Set trailing params based on volatility
    # More volatile = wider trail, higher target
    if vol_daily > 3:
        results['target_eur'] = 1.0
        results['trail_buf'] = 0.50
        results['max_loss_eur'] = 5.0
    elif vol_daily > 1.5:
        results['target_eur'] = 0.50
        results['trail_buf'] = 0.25
        results['max_loss_eur'] = 3.0
    else:
        results['target_eur'] = 0.30
        results['trail_buf'] = 0.15
        results['max_loss_eur'] = 2.0

    # SL multiplier from win rate
    if avg_wr > 0.55:
        results['sl_multiplier'] = 1.5  # good WR = tighter SL ok
    else:
        results['sl_multiplier'] = 2.0  # poor WR = wider SL to survive

    print(f"    Best algos: {results['best_algo']}")
    print(f"    Filters: ML_agree={results['min_ml_agree']} TF_agree={results['min_tf_agree']} ML_acc={results['min_ml_accuracy']:.0%}")
    print(f"    Trail: target={results['target_eur']} buf={results['trail_buf']} maxloss={results['max_loss_eur']}")

    # 8. EXPECTED DAILY MOVE (for volume calculator)
    print(f"  [8/8] Calculating expected daily move from H1 data...")
    if df_h1 is not None and len(df_h1) > 50:
        h1_close = df_h1['close'].values
        h1_high = df_h1['high'].values
        h1_low = df_h1['low'].values
        h1_tr = np.maximum(h1_high[1:] - h1_low[1:],
                    np.maximum(np.abs(h1_high[1:] - h1_close[:-1]), np.abs(h1_low[1:] - h1_close[:-1])))
        h1_atr = pd.Series(h1_tr).rolling(14).mean().dropna().iloc[-20:].mean()
        if np.isnan(h1_atr) or h1_atr <= 0:
            h1_atr = atr_14 * 12  # fallback: M5 ATR * 12 bars ~= H1 ATR
        # Expected 4-hour move: H1_ATR * sqrt(4) * 0.7 (conservative)
        expected_4h_move = h1_atr * np.sqrt(4) * 0.7
        # Expected hold hours based on volatility
        expected_hold = max(1.0, min(expected_4h_move / h1_atr if h1_atr > 0 else 4.0, 24.0))
        results['expected_daily_move'] = float(expected_4h_move)
        results['expected_hold_hours'] = float(expected_hold)
        results['h1_atr'] = float(h1_atr)
        print(f"    H1 ATR: {h1_atr:.5f} | Expected 4h move: {expected_4h_move:.5f} | Hold: {expected_hold:.1f}h")
    else:
        # Fallback from M5 ATR
        results['expected_daily_move'] = float(atr_14 * np.sqrt(48) * 0.7)  # 48 M5 bars = 4h
        results['expected_hold_hours'] = 4.0
        results['h1_atr'] = 0
        print(f"    No H1 data, estimated from M5: {results['expected_daily_move']:.5f}")

    return results


def save_instrument_params(symbol, results):
    """Save optimized parameters for an instrument"""
    init_instrument_params_table()  # ensure table exists with correct schema
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        INSERT OR REPLACE INTO instrument_params (
            symbol, min_confidence, min_ml_agree, min_tf_agree, min_ml_accuracy,
            optimal_tp, optimal_sl, sl_multiplier,
            target_eur, trail_buf, max_loss_eur,
            avg_spread_pct, avg_volatility, trend_strength, mean_reversion_strength,
            best_hour, worst_hour, best_algo, worst_algo,
            win_rate_at_25pct, profit_factor, total_simulated_trades,
            expected_daily_move, expected_hold_hours, h1_atr, last_optimized
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        symbol,
        results.get('optimal_confidence', 0.25),
        results.get('min_ml_agree', 2),
        results.get('min_tf_agree', 2),
        results.get('min_ml_accuracy', 0.35),
        results.get('optimal_tp', 0),
        results.get('optimal_sl', 0),
        results.get('sl_multiplier', 1.5),
        results.get('target_eur', 0.50),
        results.get('trail_buf', 0.25),
        results.get('max_loss_eur', 3.0),
        results.get('spread_pct', 0),
        results.get('vol_daily', 0),
        results.get('hurst', 0.5),
        1 - results.get('hurst', 0.5),
        results.get('best_hour', 12),
        results.get('worst_hour', 4),
        results.get('best_algo', 'ALL'),
        results.get('worst_algo', 'NONE'),
        (results.get('buy_win_rate', 0) + results.get('sell_win_rate', 0)) / 2,
        (results.get('buy_profit_factor', 1) + results.get('sell_profit_factor', 1)) / 2,
        results.get('buy_trades', 0) + results.get('sell_trades', 0),
        results.get('expected_daily_move', 0),
        results.get('expected_hold_hours', 4.0),
        results.get('h1_atr', 0),
        datetime.utcnow().isoformat(),
    ))

    # Also update the volume settings with optimal TP
    db.execute("""
        UPDATE instrument_volumes SET tp_target = ? WHERE symbol = ?
    """, (results.get('optimal_tp', 0), symbol))

    db.commit()
    db.close()


def get_instrument_params(symbol):
    """Get optimized parameters for an instrument — returns dict or None"""
    db = sqlite3.connect(DB_PATH)
    try:
        row = db.execute("SELECT * FROM instrument_params WHERE symbol = ?", (symbol,)).fetchone()
        if not row:
            db.close(); return None
        # Get column names dynamically so new columns are always included
        cols = [d[0] for d in db.execute("SELECT * FROM instrument_params LIMIT 0").description]
        db.close()
        return dict(zip(cols, row))
    except:
        db.close(); return None


def optimize_all(symbols=None):
    """Optimize parameters for all instruments"""
    init_instrument_params_table()

    from mt5_config import get_account as _get_mt5_acct
    _acct = _get_mt5_acct()
    if not mt5.initialize(path=_acct['mt5_path']):
        print("MT5 init failed"); return
    mt5.login(int(_acct['mt5_login']), password=_acct['mt5_password'], server=_acct['mt5_server'])

    if symbols is None:
        from scan_recorder import get_all_volumes
        volumes = get_all_volumes()
        symbols = [v['symbol'] for v in volumes if v['enabled']]

    print(f"\nOptimizing {len(symbols)} instruments...")

    for idx, sym in enumerate(symbols, 1):
        print(f"\n[{idx}/{len(symbols)}] {sym}")

        # Download M5 data (6 months)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 50000)
        if rates is None or len(rates) < 1000:
            print(f"  SKIP: not enough data"); continue

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        # Analyze
        results = analyze_instrument(sym, df)
        save_instrument_params(sym, results)

        print(f"  SAVED: {sym} | conf={results['optimal_confidence']:.0%} | TP={results['optimal_tp']:.5f}")

    mt5.shutdown()
    print(f"\n{'='*50}")
    print(f"  OPTIMIZATION COMPLETE")
    print(f"{'='*50}")


if __name__ == "__main__":
    syms = None
    if len(sys.argv) > 1:
        syms = [s.strip().upper() for s in sys.argv[1].split(',')]
    optimize_all(syms)
