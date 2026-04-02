"""
Trading Dashboard — Web UI for scan results
=============================================
Two pages:
1. /signals — Scan Signal Details (all 11 layers per instrument)
2. /rankings — Rankings by Round (final scores per cycle)

Runs on http://localhost:8050
Uses Flask (lightweight, no extra deps needed — falls back to built-in http.server)
"""

import sqlite3
import json
import os
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

DB_PATH = r"C:\claude\knowledge.db"
PORT = 8050

HTML_HEADER = """<!DOCTYPE html>
<html><head>
<title>Trading Dashboard</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="30">
<style>
body { font-family: 'Courier New', monospace; background: #1e1e1e; color: #d4d4d4; margin: 20px; }
h1 { color: #4ec9b0; border-bottom: 2px solid #4ec9b0; padding-bottom: 10px; }
h2 { color: #569cd6; }
a { color: #ce9178; text-decoration: none; }
a:hover { text-decoration: underline; color: #dcdcaa; }
nav { background: #252526; padding: 10px 20px; margin: -20px -20px 20px -20px; border-bottom: 1px solid #3c3c3c; }
nav a { margin-right: 20px; font-size: 16px; color: #d4d4d4; }
nav a:hover { color: #4ec9b0; }
.log-line { margin: 0; padding: 3px 8px; font-size: 13px; line-height: 1.6; white-space: pre-wrap; border-left: 3px solid transparent; }
.log-scan { color: #569cd6; border-left-color: #569cd6; }
.log-trade { color: #dcdcaa; border-left-color: #dcdcaa; background: #2a2a1a; }
.log-open { color: #4ec9b0; font-weight: bold; border-left-color: #4ec9b0; background: #1a2a1a; }
.log-close { color: #f44747; border-left-color: #f44747; background: #2a1a1a; }
.log-trail { color: #c586c0; border-left-color: #c586c0; }
.log-wait { color: #6a9955; }
.log-err { color: #f44747; font-weight: bold; border-left-color: #f44747; background: #2d1515; }
.log-warn { color: #ce9178; border-left-color: #ce9178; }
.log-rank { color: #dcdcaa; font-weight: bold; background: #252530; border-left-color: #b5cea8; }
#log-container { background: #1e1e1e; padding: 15px; border: 1px solid #3c3c3c; max-height: 80vh; overflow-y: auto; border-radius: 4px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; }
th, td { border: 1px solid #3c3c3c; padding: 8px 12px; text-align: left; font-size: 13px; }
th { background: #252530; color: #569cd6; }
tr:nth-child(even) { background: #252526; }
tr:hover { background: #2a2d2e; }
.buy { color: #4ec9b0; font-weight: bold; }
.sell { color: #f44747; font-weight: bold; }
.wait { color: #6a9955; }
.blocked { color: #ce9178; }
.passed { color: #4ec9b0; font-weight: bold; }
.score-high { color: #4ec9b0; }
.score-low { color: #f44747; }
.score-mid { color: #dcdcaa; }
.bar { display: inline-block; height: 14px; margin-right: 5px; }
.bar-pos { background: #4ec9b0; }
.bar-neg { background: #f44747; }
</style></head><body>
<nav>
    <a href="/">Home</a>
    <a href="/signals">Signal Details</a>
    <a href="/rankings">Rankings</a>
    <a href="/logs">Live Logs</a>
    <a href="/settings">Settings</a>
    <a href="/training">Training</a>
</nav>
"""

HTML_FOOTER = "</body></html>"


def get_db():
    return sqlite3.connect(DB_PATH)


def score_color(val):
    if val > 0.3: return 'score-high'
    if val < -0.3: return 'score-low'
    return 'score-mid'


def dir_class(d):
    d = str(d or '')
    if d in ('BUY', 'UP', 'B'): return 'buy'
    if d in ('SELL', 'DOWN', 'DN', 'S'): return 'sell'
    return 'wait'

def safe_float(val, default=0.0):
    try: return float(val or default)
    except: return default

def safe_str(val, default='?'):
    try: return str(val or default)
    except: return default

def safe_pct(val):
    return f"{safe_float(val)*100:.1f}%" if safe_float(val) != 0 else "0%"


def score_bar(val, max_val=1.0):
    try:
        val = float(val or 0)
    except:
        val = 0.0
    width = min(abs(val) / max_val * 100, 100)
    cls = 'bar-pos' if val > 0 else 'bar-neg'
    return f'<span class="bar {cls}" style="width:{width}px"></span>{val:+.3f}'


def page_home():
    db = get_db()
    total_rounds = db.execute("SELECT COUNT(*) FROM scan_rounds").fetchone()[0]
    total_signals = db.execute("SELECT COUNT(*) FROM scan_signals").fetchone()[0]
    latest = db.execute("SELECT timestamp, best_symbol, best_direction, best_confidence FROM scan_rounds ORDER BY id DESC LIMIT 1").fetchone()

    # Daily target status
    daily_html = _daily_status_card(db)

    # Daily history table
    daily_history = _daily_history_table(db)

    db.close()

    html = HTML_HEADER + "<h1>Trading Dashboard</h1>"
    html += daily_html
    html += f"<p>Total scan rounds: <b>{total_rounds}</b> | Total signals: <b>{total_signals}</b></p>"
    if latest:
        html += f"<p>Latest scan: {latest[0][:19]} | Best: <span class='{dir_class(latest[2])}'>{latest[2]} {latest[1]}</span> at {latest[3]:.1%}</p>"
    html += daily_history
    html += """
    <h2>Pages</h2>
    <ul>
        <li><a href="/signals">Signal Details</a> — All 11 layers per instrument per scan</li>
        <li><a href="/rankings">Rankings</a> — Final scores per round</li>
        <li><a href="/logs">Live Logs</a> — Real-time Ralph output (CI/CD-style streaming)</li>
        <li><a href="/settings">Settings</a> — Edit volumes, TP targets per instrument</li>
        <li><a href="/training">Training</a> — Train models, view training logs (CI/CD style)</li>
    </ul>
    <p style="color:#666">Auto-refreshes every 30 seconds</p>
    """
    html += HTML_FOOTER
    return html


def _daily_status_card(db):
    """Show today's 1% daily target status"""
    today = datetime.utcnow().strftime('%Y-%m-%d')

    # Try to read today's result from daily_results table
    try:
        row = db.execute(
            "SELECT balance_start, target_eur, target_pct, trade_symbol, trade_direction, "
            "trade_volume, predicted_move, actual_move, pnl_eur, result, close_reason, "
            "hold_hours, timestamp_open, timestamp_close "
            "FROM daily_results WHERE date = ? ORDER BY id DESC LIMIT 1", (today,)
        ).fetchone()
    except:
        row = None

    # Try to read Ralph's daily state file
    daily_state = None
    try:
        state_path = r"C:\claude\ralph_daily_state.json"
        if os.path.exists(state_path):
            with open(state_path, 'r') as f:
                daily_state = json.load(f)
    except:
        pass

    html = '<div style="background:#0a1a0a; border:2px solid #00ff88; padding:20px; margin:15px 0;">'
    html += '<h2 style="color:#00ff88; margin-top:0;">Daily 1% Target</h2>'

    if daily_state and daily_state.get('date') == today:
        st = daily_state
        balance = safe_float(st.get('balance_start', 0))
        target = safe_float(st.get('target_eur', 0))
        target_bal = safe_float(st.get('target_balance', 0))
        pnl = safe_float(st.get('daily_pnl', 0))
        trades = int(st.get('trades_today', 0))
        status = st.get('status', 'SCANNING')

        # Status colors
        if status == 'DONE_WIN':
            stat_color = '#00ff88'
            stat_icon = 'WIN'
        elif status == 'DONE_LOSS':
            stat_color = '#ff4444'
            stat_icon = 'LOSS'
        elif status == 'TRADING':
            stat_color = '#ffaa00'
            stat_icon = 'IN TRADE'
        else:
            stat_color = '#00aaff'
            stat_icon = 'SCANNING'

        pnl_color = '#00ff88' if pnl >= 0 else '#ff4444'
        remaining = target - pnl

        html += f'''
        <div style="display:flex; gap:30px; flex-wrap:wrap;">
            <div>
                <div style="color:#888; font-size:12px;">Status</div>
                <div style="color:{stat_color}; font-size:24px; font-weight:bold;">{stat_icon}</div>
            </div>
            <div>
                <div style="color:#888; font-size:12px;">Balance Start</div>
                <div style="font-size:20px;">EUR {balance:.2f}</div>
            </div>
            <div>
                <div style="color:#888; font-size:12px;">Target (+1%)</div>
                <div style="font-size:20px;">EUR {target:.2f}</div>
            </div>
            <div>
                <div style="color:#888; font-size:12px;">Current P&L</div>
                <div style="color:{pnl_color}; font-size:20px; font-weight:bold;">EUR {pnl:+.2f}</div>
            </div>
            <div>
                <div style="color:#888; font-size:12px;">Remaining</div>
                <div style="font-size:20px;">EUR {remaining:.2f}</div>
            </div>
            <div>
                <div style="color:#888; font-size:12px;">Trades Today</div>
                <div style="font-size:20px;">{trades}</div>
            </div>
        </div>
        '''
        # Progress bar
        if target > 0:
            progress = min(max(pnl / target * 100, -100), 100)
            bar_color = '#00ff88' if progress >= 0 else '#ff4444'
            bar_width = abs(progress)
            html += f'''
            <div style="margin-top:15px; background:#222; border:1px solid #555; height:20px; position:relative;">
                <div style="background:{bar_color}; height:100%; width:{bar_width}%;{'float:right;' if progress < 0 else ''}"></div>
                <div style="position:absolute; top:0; left:50%; transform:translateX(-50%); color:#fff; font-size:11px; line-height:20px;">{progress:+.1f}%</div>
            </div>
            '''
    elif row:
        # Show from DB
        html += f'''
        <div style="display:flex; gap:30px; flex-wrap:wrap;">
            <div><div style="color:#888;">Balance</div><div>EUR {safe_float(row[0]):.2f}</div></div>
            <div><div style="color:#888;">Target</div><div>EUR {safe_float(row[1]):.2f}</div></div>
            <div><div style="color:#888;">Symbol</div><div>{safe_str(row[3])}</div></div>
            <div><div style="color:#888;">Result</div><div style="color:{'#00ff88' if row[9]=='WIN' else '#ff4444'}; font-weight:bold;">{safe_str(row[9])} EUR {safe_float(row[8]):+.2f}</div></div>
        </div>
        '''
    else:
        html += '<p style="color:#888;">No daily data yet. Ralph will set target at 00:00 UTC.</p>'

    html += '</div>'
    return html


def _daily_history_table(db):
    """Show last 30 days of daily results"""
    try:
        rows = db.execute("""
            SELECT date, balance_start, target_eur, trade_symbol, trade_direction,
                   pnl_eur, result, close_reason, hold_hours
            FROM daily_results ORDER BY date DESC LIMIT 30
        """).fetchall()
    except:
        return ''

    if not rows:
        return ''

    html = '<h2>Trade History (recent)</h2>'
    html += '<table><tr><th>Date</th><th>Balance</th><th>Target</th><th>Symbol</th><th>Dir</th><th>P&L</th><th>Result</th><th>Reason</th><th>Hours</th></tr>'

    wins = 0
    losses = 0
    total_pnl = 0

    for r in rows:
        result = safe_str(r[6])
        pnl = safe_float(r[5])
        total_pnl += pnl
        if result == 'WIN': wins += 1
        elif result == 'LOSS': losses += 1
        pnl_color = '#00ff88' if pnl >= 0 else '#ff4444'
        result_color = '#00ff88' if result == 'WIN' else '#ff4444'

        html += f'''<tr>
            <td>{safe_str(r[0])}</td>
            <td>EUR {safe_float(r[1]):.2f}</td>
            <td>EUR {safe_float(r[2]):.2f}</td>
            <td>{safe_str(r[3])}</td>
            <td class="{dir_class(r[4])}">{safe_str(r[4])}</td>
            <td style="color:{pnl_color};">EUR {pnl:+.2f}</td>
            <td style="color:{result_color}; font-weight:bold;">{result}</td>
            <td style="color:#888;">{safe_str(r[7])}</td>
            <td>{safe_float(r[8]):.1f}h</td>
        </tr>'''

    html += '</table>'

    total = wins + losses
    wr = wins / total * 100 if total > 0 else 0
    html += f'<p style="color:#888;">Win rate: {wins}/{total} ({wr:.0f}%) | Total P&L: <span style="color:{"#00ff88" if total_pnl >= 0 else "#ff4444"};">EUR {total_pnl:+.2f}</span></p>'

    return html


def page_signals(symbol=None, limit=50):
    db = get_db()

    where = ""
    params = []
    if symbol:
        where = "WHERE s.symbol = ?"
        params = [symbol]

    rows = db.execute(f"""
        SELECT s.*, r.cycle_number
        FROM scan_signals s
        JOIN scan_rounds r ON s.round_id = r.id
        {where}
        ORDER BY s.id DESC LIMIT ?
    """, params + [limit]).fetchall()

    cols = [d[0] for d in db.execute("SELECT * FROM scan_signals LIMIT 0").description]
    db.close()

    html = HTML_HEADER + "<h1>Signal Details</h1>"

    # Symbol filter
    html += '<p>Filter: <a href="/signals">All</a>'
    for sym in ['BTCUSD', 'ETHUSD', 'XAUUSD', 'EURUSD', 'SOLUSD']:
        html += f' | <a href="/signals?symbol={sym}">{sym}</a>'
    html += '</p>'

    if not rows:
        html += "<p>No signals recorded yet. Run Ralph to start scanning.</p>"
        html += HTML_FOOTER
        return html

    html += f"<p>Showing last {len(rows)} signals</p>"

    for row in rows:
        d = dict(zip(cols, row))
        dir_cls = dir_class(d.get('direction', ''))
        status = 'passed' if d.get('passed_safety') else 'blocked'
        conf = safe_float(d.get('confidence', 0))

        html += f"""
        <div style="border:1px solid #333; margin:10px 0; padding:15px; background:#111;">
            <h3>
                <span class="{dir_cls}">{safe_str(d.get('direction'))}</span>
                {safe_str(d.get('symbol'))} —
                Confidence: <span class="{score_color(conf)}">{conf:.1%}</span>
                [<span class="{status}">{status.upper()}</span>]
                <span style="color:#666; font-size:12px; float:right;">{safe_str(d.get('timestamp',''))[:19]}</span>
            </h3>
            <table>
                <tr><th colspan="2">ML Models</th><th colspan="2">Neural Networks</th><th colspan="2">Timeframes</th></tr>
                <tr>
                    <td>XGB: <span class="{dir_class(d.get('xgb_pred'))}">{safe_str(d.get('xgb_pred'))}</span> {safe_pct(d.get('xgb_acc'))}</td>
                    <td>B:{safe_pct(d.get('xgb_buy'))} S:{safe_pct(d.get('xgb_sell'))}</td>
                    <td>Brain: <span class="{dir_class(d.get('brain_direction'))}">{safe_str(d.get('brain_direction'))}</span> {safe_pct(d.get('brain_confidence'))}</td>
                    <td>score={safe_float(d.get('brain_score')):+.3f}</td>
                    <td>M5:<span class="{dir_class(d.get('tf_m5'))}">{safe_str(d.get('tf_m5','--'))}</span></td>
                    <td>H1:<span class="{dir_class(d.get('tf_h1'))}">{safe_str(d.get('tf_h1','--'))}</span></td>
                </tr>
                <tr>
                    <td>LGB: <span class="{dir_class(d.get('lgb_pred'))}">{safe_str(d.get('lgb_pred'))}</span> {safe_pct(d.get('lgb_acc'))}</td>
                    <td>B:{safe_pct(d.get('lgb_buy'))} S:{safe_pct(d.get('lgb_sell'))}</td>
                    <td>TCN: <span class="{dir_class(d.get('tcn_direction'))}">{safe_str(d.get('tcn_direction'))}</span></td>
                    <td>score={safe_float(d.get('tcn_score')):+.3f}</td>
                    <td>H4:<span class="{dir_class(d.get('tf_h4'))}">{safe_str(d.get('tf_h4','--'))}</span></td>
                    <td>D1:<span class="{dir_class(d.get('tf_d1'))}">{safe_str(d.get('tf_d1','--'))}</span></td>
                </tr>
                <tr>
                    <td>RF: <span class="{dir_class(d.get('rf_pred'))}">{safe_str(d.get('rf_pred'))}</span> {safe_pct(d.get('rf_acc'))}</td>
                    <td>B:{safe_pct(d.get('rf_buy'))} S:{safe_pct(d.get('rf_sell'))}</td>
                    <td>Avg ML Acc:</td>
                    <td>{safe_pct(d.get('ml_avg_acc'))}</td>
                    <td colspan="2">Agree: {safe_str(d.get('tf_agree_count',0))}/4</td>
                </tr>
            </table>
            <table>
                <tr><th>Algorithm</th><th>Score</th><th>Other Layers</th></tr>
                <tr><td>MeanRev</td><td>{score_bar(d.get('algo_mean_rev'))}</td>
                    <td rowspan="5">
                        MC: BUY_TP={safe_pct(d.get('mc_buy_tp_prob'))} SELL_TP={safe_pct(d.get('mc_sell_tp_prob'))}<br>
                        SMC: {safe_str(d.get('smc_phase'))}<br>
                        News: <span class="{dir_class(d.get('news_sentiment'))}">{safe_str(d.get('news_sentiment'))}</span> {safe_float(d.get('news_score')):+.3f}<br>
                        Strategy: {safe_str(d.get('strat_best'))} {safe_pct(d.get('strat_confidence'))}<br>
                        BTC: {safe_float(d.get('btc_score')):+.3f}
                    </td></tr>
                <tr><td>Momentum</td><td>{score_bar(d.get('algo_momentum'))}</td></tr>
                <tr><td>Trend</td><td>{score_bar(d.get('algo_trend'))}</td></tr>
                <tr><td>Ichimoku</td><td>{score_bar(d.get('algo_ichimoku'))}</td></tr>
                <tr><td>VWAP</td><td>{score_bar(d.get('algo_vwap'))}</td></tr>
            </table>
            <p style="color:#666">Price: {safe_float(d.get('price_bid')):.2f} / {safe_float(d.get('price_ask')):.2f} | Spread: {safe_float(d.get('price_spread')):.5f}</p>
        </div>
        """

    html += HTML_FOOTER
    return html


def page_rankings(limit=100):
    db = get_db()

    # Get all signals grouped by round, showing every instrument
    rows = db.execute("""
        SELECT r.id, r.timestamp, s.symbol, s.direction, s.confidence,
               s.passed_safety, s.ml_avg_acc, s.mc_buy_tp_prob, s.mc_sell_tp_prob,
               s.brain_direction, s.news_sentiment, s.strat_best,
               s.price_bid
        FROM scan_signals s
        JOIN scan_rounds r ON s.round_id = r.id
        ORDER BY r.id DESC, s.confidence DESC
        LIMIT ?
    """, (limit * 4,)).fetchall()

    db.close()

    html = HTML_HEADER + "<h1>Rankings by Round</h1>"
    html += f"<p>Showing {len(rows)} signals across recent rounds</p>"

    html += """<table>
    <tr><th>Round</th><th>Time</th><th>Symbol</th><th>Direction</th>
        <th>Confidence</th><th>Status</th><th>ML Acc</th>
        <th>MC Buy</th><th>MC Sell</th><th>Brain</th><th>News</th><th>Strategy</th><th>Price</th></tr>"""

    last_round = None
    for r in rows:
        round_id = r[0]
        dir_cls = dir_class(r[3] or '')
        status = '<span class="passed">TRADE</span>' if r[5] else '<span class="blocked">SKIP</span>'
        conf = safe_float(r[4])
        conf_cls = score_color(conf)

        # Add separator between rounds
        round_cell = ''
        if round_id != last_round:
            if last_round is not None:
                html += '<tr><td colspan="13" style="border:none; height:10px;"></td></tr>'
            round_cell = f'<b>#{round_id}</b>'
            last_round = round_id

        html += f"""<tr>
            <td>{round_cell}</td>
            <td>{safe_str(r[1])[:16]}</td>
            <td><a href="/signals?symbol={r[2]}">{r[2]}</a></td>
            <td class="{dir_cls}">{safe_str(r[3])}</td>
            <td class="{conf_cls}">{conf:.1%}</td>
            <td>{status}</td>
            <td>{safe_pct(r[6])}</td>
            <td>{safe_pct(r[7])}</td>
            <td>{safe_pct(r[8])}</td>
            <td class="{dir_class(r[9])}">{safe_str(r[9])}</td>
            <td class="{dir_class(r[10])}">{safe_str(r[10])}</td>
            <td>{safe_str(r[11])}</td>
            <td>{safe_float(r[12]):.2f}</td>
        </tr>"""

    html += "</table>" + HTML_FOOTER
    return html


RALPH_LOG = r"C:\claude\ralph_log.txt"

import sys

# Import scan_recorder for volumes
try:
    sys.path.insert(0, r"C:\claude")
    from scan_recorder import get_all_volumes, set_volume, init_volume_table
    init_volume_table()
    import process_manager as pm
except Exception as _e:
    print(f"WARNING: Could not import modules: {_e}")
    def get_all_volumes(): return []
    def set_volume(s, v, t=None): pass
    pm = None

def _page_account_settings(message=''):
    """MT5 account settings — login, password, server, path"""
    try:
        from mt5_config import get_account
        acct = get_account()
    except:
        acct = {'mt5_path': '', 'mt5_login': '', 'mt5_password': '', 'mt5_server': ''}

    input_style = 'width:400px; background:#222; color:#fff; border:1px solid #555; padding:8px; font-size:14px; font-family:monospace;'

    html = '<h2>MT5 Account</h2>'
    html += '<form method="POST" action="/settings?tab=account">'
    html += '<table>'
    html += f'''
    <tr>
        <td><b>MT5 Path</b></td>
        <td><input type="text" name="mt5_path" value="{acct['mt5_path']}" style="{input_style}"></td>
        <td style="color:#888;">Path to terminal64.exe</td>
    </tr>
    <tr>
        <td><b>Login</b></td>
        <td><input type="text" name="mt5_login" value="{acct['mt5_login']}" style="{input_style}"></td>
        <td style="color:#888;">MT5 account number</td>
    </tr>
    <tr>
        <td><b>Password</b></td>
        <td><input type="password" name="mt5_password" value="{acct['mt5_password']}" style="{input_style}"></td>
        <td style="color:#888;">MT5 password</td>
    </tr>
    <tr>
        <td><b>Server</b></td>
        <td><input type="text" name="mt5_server" value="{acct['mt5_server']}" style="{input_style}"></td>
        <td style="color:#888;">Broker server name</td>
    </tr>
    '''
    html += '</table><br>'
    html += '<button type="submit" style="background:#00ff88; color:#000; border:none; padding:10px 30px; font-size:16px; cursor:pointer; font-weight:bold;">Save Account</button>'
    html += '</form>'
    html += '<p style="color:#ff6600; margin-top:15px;">After saving, restart Ralph and/or Trainer for changes to take effect.</p>'
    return html


def page_settings(message='', tab='volumes', symbol=None):
    """Settings page with tabs: Volumes, Global Parameters, Instrument Parameters"""
    html = HTML_HEADER.replace('content="30"', 'content="999999"')
    html += "<h1>Settings</h1>"

    if message:
        html += f'<p style="color:#00ff88; background:#1a2a1a; padding:10px; border:1px solid #00ff88;">{message}</p>'

    # Tabs
    def tab_style(t): return 'background:#00aaff; color:#000;' if tab == t else 'background:#333; color:#fff;'
    html += f'''
    <div style="margin:15px 0;">
        <a href="/settings?tab=account" style="{tab_style('account')} padding:10px 25px; text-decoration:none; font-weight:bold; border:1px solid #555;">Account</a>
        <a href="/settings?tab=volumes" style="{tab_style('volumes')} padding:10px 25px; text-decoration:none; font-weight:bold; border:1px solid #555; margin-left:5px;">Volumes</a>
        <a href="/settings?tab=instruments" style="{tab_style('instruments')} padding:10px 25px; text-decoration:none; font-weight:bold; border:1px solid #555; margin-left:5px;">Instrument Params</a>
    </div>
    '''

    if tab == 'account':
        html += _page_account_settings(message)

    elif tab == 'instruments':
        # Per-instrument parameters
        if symbol:
            html += _page_instrument_detail(symbol, message)
        else:
            html += _page_instrument_list()

    else:
        # Instruments tab — confidence per instrument + enabled toggle
        volumes = get_all_volumes()
        # Get per-instrument confidence + vol_coefficient from instrument_params
        try:
            db_conf = get_db()
            conf_rows = db_conf.execute("SELECT symbol, min_confidence, vol_coefficient FROM instrument_params").fetchall()
            db_conf.close()
            conf_map = {r[0]: r[1] for r in conf_rows}
            coeff_map = {r[0]: r[2] for r in conf_rows if r[2] is not None}
        except:
            conf_map = {}
            coeff_map = {}

        html += '<form method="POST" action="/settings?tab=volumes">'
        html += '<p style="color:#6a9955;">Volume = ((balance / instrument_value) * 100) / coefficient. TP = 1% of balance. SL = 5% of balance.</p>'
        html += '<table><tr><th>Symbol</th><th>Category</th><th>Confidence %</th><th>Vol Coefficient</th><th>Enabled</th></tr>'

        for v in volumes:
            checked = 'checked' if v['enabled'] else ''
            conf_val = conf_map.get(v['symbol'], 0.60)
            conf_pct = int(conf_val * 100)
            coeff = coeff_map.get(v['symbol'], 2.0)
            html += f'''<tr>
                <td><b>{v['symbol']}</b></td>
                <td>{v['category']}</td>
                <td><input type="number" name="conf_{v['symbol']}" value="{conf_pct}" min="10" max="100" style="width:80px; background:#2d2d2d; color:#d4d4d4; border:1px solid #3c3c3c; padding:3px;"> %</td>
                <td><input type="number" name="coeff_{v['symbol']}" value="{coeff}" min="0.1" max="100" step="0.1" style="width:80px; background:#2d2d2d; color:#d4d4d4; border:1px solid #3c3c3c; padding:3px;"></td>
                <td><input type="checkbox" name="en_{v['symbol']}" {checked}></td>
            </tr>'''

        html += '''</table><br>
        <button type="submit" style="background:#00ff88; color:#000; border:none; padding:10px 30px; font-size:16px; cursor:pointer; font-weight:bold;">Save Settings</button>
        </form>'''

    html += '<p style="color:#666">Changes take effect on next Ralph/Trainer restart.</p>'
    html += HTML_FOOTER
    return html


def _page_instrument_list():
    """Show all instruments with their optimized parameters summary"""
    db = get_db()
    # Ensure table exists
    db.execute("""CREATE TABLE IF NOT EXISTS instrument_params (
        symbol TEXT PRIMARY KEY, min_confidence REAL, optimal_tp REAL, optimal_sl REAL,
        optimal_volume REAL, best_algo TEXT, worst_algo TEXT, avg_spread_pct REAL,
        avg_volatility REAL, trend_strength REAL, mean_reversion_strength REAL,
        best_hour INTEGER, worst_hour INTEGER, win_rate_at_25pct REAL, win_rate_at_50pct REAL,
        profit_factor REAL, total_simulated_trades INTEGER, last_optimized TEXT
    )""")
    instruments = db.execute("""
        SELECT ip.symbol, iv.category, ip.min_confidence, ip.optimal_tp, ip.optimal_sl,
               ip.trend_strength, ip.mean_reversion_strength, ip.best_algo, ip.worst_algo,
               ip.win_rate_at_25pct, ip.profit_factor, ip.best_hour, ip.last_optimized
        FROM instrument_params ip
        LEFT JOIN instrument_volumes iv ON ip.symbol = iv.symbol
        ORDER BY iv.category, ip.symbol
    """).fetchall()

    # Also get instruments without optimization
    all_vols = db.execute("SELECT symbol, category FROM instrument_volumes WHERE enabled=1 ORDER BY category, symbol").fetchall()
    optimized_syms = {r[0] for r in instruments}
    db.close()

    html = '<h2>Per-Instrument Parameters</h2>'
    html += '<p style="color:#888;">Click an instrument to view/edit its specific parameters and algorithms.</p>'
    html += '<table><tr><th>Symbol</th><th>Category</th><th>Confidence</th><th>TP</th><th>Regime</th><th>Best Algos</th><th>Win Rate</th><th>Optimized</th><th></th></tr>'

    for sym, cat in all_vols:
        # Find optimization data
        opt = None
        for r in instruments:
            if r[0] == sym:
                opt = r
                break

        if opt:
            h = safe_float(opt[5])
            regime = 'TRENDING' if h > 0.55 else ('MEAN-REV' if h < 0.45 else 'RANDOM')
            regime_color = 'buy' if regime == 'TRENDING' else ('sell' if regime == 'MEAN-REV' else 'wait')
            conf = safe_float(opt[2])
            wr = safe_float(opt[9])
            age = ''
            if opt[12]:
                try:
                    from datetime import datetime as dt2
                    d = dt2.fromisoformat(opt[12])
                    days = (datetime.utcnow() - d).days
                    age = f'{days}d ago'
                except:
                    age = '?'

            html += f'''<tr>
                <td><a href="/settings?tab=instruments&symbol={sym}" style="color:#ffaa00; font-weight:bold;">{sym}</a></td>
                <td>{cat}</td>
                <td>{conf:.0%}</td>
                <td>{safe_float(opt[3]):.5f}</td>
                <td class="{regime_color}">{regime}</td>
                <td style="font-size:11px;">{safe_str(opt[7])}</td>
                <td>{wr:.0%}</td>
                <td style="color:#888;">{age}</td>
                <td><a href="/training/optimize?symbol={sym}" style="background:#ffaa00; color:#000; padding:2px 8px; text-decoration:none; font-size:11px;">Optimize</a></td>
            </tr>'''
        else:
            html += f'''<tr>
                <td><a href="/settings?tab=instruments&symbol={sym}" style="color:#888;">{sym}</a></td>
                <td>{cat}</td>
                <td colspan="6" style="color:#666;">Not optimized yet</td>
                <td><a href="/training/optimize?symbol={sym}" style="background:#ffaa00; color:#000; padding:2px 8px; text-decoration:none; font-size:11px;">Optimize</a></td>
            </tr>'''

    html += '</table>'
    return html


def _page_instrument_detail(symbol, message=''):
    """Show detailed parameters for one instrument with edit form"""
    db = get_db()
    row = db.execute("SELECT * FROM instrument_params WHERE symbol = ?", (symbol,)).fetchone()
    db.close()

    html = f'<h2>{symbol} — Instrument Parameters</h2>'
    html += f'<p><a href="/settings?tab=instruments">&larr; Back to instruments</a></p>'

    if not row:
        html += f'<p style="color:#ff6600;">No optimized parameters for {symbol}. <a href="/training/optimize?symbol={symbol}">Run optimization</a> first.</p>'
        return html

    cols = ['symbol', 'min_confidence', 'optimal_tp', 'optimal_sl', 'optimal_volume',
            'best_algo', 'worst_algo', 'avg_spread_pct', 'avg_volatility',
            'trend_strength', 'mean_reversion_strength', 'best_hour', 'worst_hour',
            'win_rate_at_25pct', 'win_rate_at_50pct', 'profit_factor',
            'total_simulated_trades', 'last_optimized']
    data = dict(zip(cols, row))

    h = safe_float(data.get('trend_strength', 0.5))
    regime = 'TRENDING' if h > 0.55 else ('MEAN-REVERTING' if h < 0.45 else 'RANDOM WALK')

    html += f'<form method="POST" action="/settings?tab=instruments&symbol={symbol}">'

    # Summary box
    html += f'''
    <div style="background:#1a1a2a; border:1px solid #00aaff; padding:15px; margin:10px 0;">
        <h3 style="color:#00aaff;">Regime: <span class="{'buy' if h > 0.55 else 'sell' if h < 0.45 else 'wait'}">{regime}</span> (Hurst: {h:.3f})</h3>
        <p>Win Rate: {safe_float(data.get('win_rate_at_25pct',0)):.0%} | Profit Factor: {safe_float(data.get('profit_factor',0)):.2f} | Simulated Trades: {safe_str(data.get('total_simulated_trades',0))}</p>
        <p style="color:#888;">Last optimized: {safe_str(data.get('last_optimized','never'))[:19]}</p>
    </div>
    '''

    # Editable parameters
    html += '<h3 style="color:#ffaa00;">Trading Parameters</h3>'
    html += '<table>'
    fields = [
        ('min_confidence', 'Min Confidence', 'Minimum confidence to open trade (0.60 = 60%)'),
        ('vol_coefficient', 'Volume Coefficient', 'Volume = ((balance/instrument_value)*100) / this. Higher = smaller volume. Default 2.'),
        ('optimal_tp', 'Take Profit', 'TP distance in price units (auto-calculated, for reference)'),
        ('optimal_sl', 'Stop Loss', 'SL distance in price units (auto-calculated, for reference)'),
        ('sl_multiplier', 'SL Multiplier', 'SL = TP * this (1.5 = tighter, 2.0 = wider)'),
    ]
    for key, label, desc in fields:
        val = safe_float(data.get(key, 0))
        html += f'''<tr>
            <td><b>{label}</b></td>
            <td><input type="text" name="ip_{key}" value="{val}" style="width:100px; background:#222; color:#fff; border:1px solid #555; padding:3px;"></td>
            <td style="color:#888;">{desc}</td>
        </tr>'''
    html += '</table>'

    # Safety Filters
    html += '<h3 style="color:#ffaa00;">Safety Filters</h3>'
    html += '<table>'
    fields = [
        ('min_ml_agree', 'Min ML Agree', 'How many ML models must agree on direction (2-5)'),
        ('min_tf_agree', 'Min TF Agree', 'How many timeframes must agree (2-7)'),
        ('min_ml_accuracy', 'Min ML Accuracy', 'Minimum model accuracy to trade (0.35 = 35%)'),
    ]
    for key, label, desc in fields:
        val = safe_float(data.get(key, 0))
        html += f'''<tr>
            <td><b>{label}</b></td>
            <td><input type="text" name="ip_{key}" value="{val}" style="width:100px; background:#222; color:#fff; border:1px solid #555; padding:3px;"></td>
            <td style="color:#888;">{desc}</td>
        </tr>'''
    html += '</table>'

    # Trailing Stop & Risk
    html += '<h3 style="color:#ffaa00;">Trailing Stop & Risk</h3>'
    html += '<table>'
    fields = [
        ('target_eur', 'Trail Activation (EUR)', 'Activate trailing stop after this profit'),
        ('trail_buf', 'Trail Buffer (EUR)', 'How far behind peak to trail'),
        ('max_loss_eur', 'Max Loss (EUR)', 'Emergency close if loss exceeds this'),
        ('min_equity', 'Min Equity (EUR)', 'Don\'t trade this instrument if account equity below this'),
    ]
    for key, label, desc in fields:
        val = safe_float(data.get(key, 0))
        html += f'''<tr>
            <td><b>{label}</b></td>
            <td><input type="text" name="ip_{key}" value="{val}" style="width:100px; background:#222; color:#fff; border:1px solid #555; padding:3px;"></td>
            <td style="color:#888;">{desc}</td>
        </tr>'''
    html += '</table>'

    # Trading Hours
    html += '<h3 style="color:#ffaa00;">Trading Hours</h3>'
    html += '<table>'
    fields = [
        ('best_hour', 'Best Hour (UTC)', 'Hour with highest volatility — best to trade'),
        ('worst_hour', 'Worst Hour (UTC)', 'Hour with lowest volatility — skip this hour'),
    ]
    for key, label, desc in fields:
        val = safe_float(data.get(key, 0))
        html += f'''<tr>
            <td><b>{label}</b></td>
            <td><input type="text" name="ip_{key}" value="{val}" style="width:100px; background:#222; color:#fff; border:1px solid #555; padding:3px;"></td>
            <td style="color:#888;">{desc}</td>
        </tr>'''

    html += '</table>'

    # Algorithm configuration
    html += '<h3 style="color:#ffaa00;">Algorithm Configuration</h3>'
    html += '<table>'
    html += f'''<tr>
        <td><b>Best Algorithms</b></td>
        <td><input type="text" name="ip_best_algo" value="{safe_str(data.get('best_algo','ALL'))}" style="width:300px; background:#222; color:#00ff88; border:1px solid #555; padding:3px;"></td>
        <td style="color:#888;">Comma-separated. These get higher weight.</td>
    </tr>
    <tr>
        <td><b>Worst Algorithms</b></td>
        <td><input type="text" name="ip_worst_algo" value="{safe_str(data.get('worst_algo','NONE'))}" style="width:300px; background:#222; color:#ff4444; border:1px solid #555; padding:3px;"></td>
        <td style="color:#888;">Comma-separated. These get lower weight or disabled.</td>
    </tr>'''
    html += '</table>'

    # Stats (read-only)
    html += '<h3 style="color:#ffaa00;">Statistics (read-only)</h3>'
    html += '<table>'
    stats = [
        ('Avg Spread %', f"{safe_float(data.get('avg_spread_pct',0)):.4f}%"),
        ('Avg Daily Volatility', f"{safe_float(data.get('avg_volatility',0)):.2f}%"),
        ('Trend Strength (Hurst)', f"{h:.3f}"),
        ('Mean Reversion Strength', f"{safe_float(data.get('mean_reversion_strength',0)):.3f}"),
    ]
    for label, val in stats:
        html += f'<tr><td><b>{label}</b></td><td>{val}</td></tr>'
    html += '</table>'

    html += '''<br>
    <button type="submit" style="background:#00ff88; color:#000; border:none; padding:10px 30px; font-size:16px; cursor:pointer; font-weight:bold;">Save Instrument Parameters</button>
    </form>
    <br>
    <a href="/training/optimize?symbol=''' + symbol + '''" style="background:#ffaa00; color:#000; padding:8px 20px; text-decoration:none; font-weight:bold;">Re-Optimize from History</a>
    '''
    return html

def colorize_log_line(line):
    """Add CSS class based on log content"""
    css = ''
    if 'SCANNING' in line or '====' in line or '---' in line: css = 'log-scan'
    elif 'TRADE' in line or '$$' in line or 'RESULT' in line: css = 'log-trade'
    elif 'OPEN' in line and '++' in line: css = 'log-open'
    elif 'CLOSE' in line or '--' in line: css = 'log-close'
    elif 'TRAIL' in line: css = 'log-trail'
    elif 'WAIT' in line: css = 'log-wait'
    elif 'ERR' in line or 'CRASH' in line or 'BLOCKED' in line: css = 'log-err'
    elif 'WARN' in line: css = 'log-warn'
    elif '##' in line or 'RANKING' in line or 'RANK' in line: css = 'log-rank'
    elif 'PASSED' in line: css = 'log-open'
    line = line.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return f'<p class="log-line {css}">{line}</p>'


def page_logs(lines=200):
    """CI/CD-style live log viewer — streams new lines via JS polling"""
    html = HTML_HEADER.replace('content="30"', 'content="999999"')  # disable full refresh
    ralph_running = pm.is_running('ralph') if pm else False
    ralph_status = 'RUNNING' if ralph_running else 'STOPPED'
    ralph_color = '#00ff88' if ralph_running else '#ff4444'

    # Read settings
    try:
        from scan_recorder import get_param as _gp
        autopilot = int(_gp('AUTOPILOT', 1))
        dt_enabled = int(_gp('DAILY_TARGET_ENABLED', 1))
        warmup = int(_gp('WARMUP_ENABLED', 1))
        daily_sl = int(_gp('DAILY_SL_ENABLED', 1))
    except:
        autopilot = 1
        dt_enabled = 1
        warmup = 1
        daily_sl = 1
    ap_color = '#00ff88' if autopilot else '#ff4444'
    ap_text = 'ON' if autopilot else 'OFF'
    sl_color = '#00ff88' if daily_sl else '#ff4444'
    sl_text = 'ON' if daily_sl else 'OFF'
    dt_color = '#00ff88' if dt_enabled else '#ff4444'
    dt_text = 'ON' if dt_enabled else 'OFF'
    wu_color = '#00ff88' if warmup else '#ff4444'
    wu_text = 'ON' if warmup else 'OFF'

    html += '<h1>Live Logs <span id="ralph-status" style="font-size:14px; color:' + ralph_color + ';">' + ralph_status + '</span></h1>'
    html += f'''
    <div style="margin:10px 0;">
        <a href="/ralph/start" style="background:#00ff88; color:#000; padding:8px 20px; text-decoration:none; font-weight:bold;">Start Ralph</a>
        <a href="/ralph/stop" style="background:#ff4444; color:#fff; padding:8px 20px; text-decoration:none; margin-left:10px;">Stop Ralph</a>
        <span style="margin-left:20px; border:2px solid #555; padding:5px 15px; background:#1a1a1a;">
            Autopilot:
            <a id="ap-toggle" href="#" onclick="toggleAutopilot(); return false;"
               style="color:{ap_color}; font-weight:bold; text-decoration:none; font-size:18px; padding:2px 10px;">{ap_text}</a>
        </span>
        <span style="margin-left:10px; border:2px solid #555; padding:5px 15px; background:#1a1a1a;">
            Daily Target:
            <a id="dt-toggle" href="#" onclick="toggleDailyTarget(); return false;"
               style="color:{dt_color}; font-weight:bold; text-decoration:none; font-size:18px; padding:2px 10px;">{dt_text}</a>
        </span>
        <span style="margin-left:10px; border:2px solid #555; padding:5px 15px; background:#1a1a1a;">
            Warmup:
            <a id="wu-toggle" href="#" onclick="toggleWarmup(); return false;"
               style="color:{wu_color}; font-weight:bold; text-decoration:none; font-size:18px; padding:2px 10px;">{wu_text}</a>
        </span>
        <span style="margin-left:10px; border:2px solid #555; padding:5px 15px; background:#1a1a1a;">
            Daily SL:
            <a id="sl-toggle" href="#" onclick="toggleDailySL(); return false;"
               style="color:{sl_color}; font-weight:bold; text-decoration:none; font-size:18px; padding:2px 10px;">{sl_text}</a>
        </span>
        <span style="color:#666; margin-left:20px;">Instruments: <input id="ralph-pairs" value="BTCUSD,ETHUSD,SOLUSD,XRPUSD" style="background:#222; color:#fff; border:1px solid #555; padding:4px; width:300px;">
        <a href="#" onclick="startRalph()" style="background:#ffaa00; color:#000; padding:8px 15px; text-decoration:none; margin-left:5px;">Start Custom</a></span>
    </div>
    <!-- Pending signals panel (visible when autopilot OFF) -->
    <div id="pending-panel" style="display:{'none' if autopilot else 'block'}; background:#1a1a0a; border:2px solid #ffaa00; padding:15px; margin:10px 0;">
        <h3 style="color:#ffaa00; margin-top:0;">Manual Trading — Pending Signals</h3>
        <div id="pending-signals"><p style="color:#888;">Waiting for signals...</p></div>
    </div>
    '''
    html += '''
    <p style="color:#666">
        <span id="line-count">0</span> lines |
        <button onclick="clearLogs()" style="background:#333;color:#fff;border:1px solid #555;padding:3px 10px;cursor:pointer;">Clear</button>
        <button onclick="togglePause()" id="pause-btn" style="background:#333;color:#fff;border:1px solid #555;padding:3px 10px;cursor:pointer;">Pause</button>
        <button onclick="toggleAutoScroll()" id="scroll-btn" style="background:#333;color:#00ff88;border:1px solid #555;padding:3px 10px;cursor:pointer;">Auto-scroll: ON</button>
    </p>
    <div id="log-container"></div>
    '''
    html += """<script>
    var lastOffset=0,paused=false,autoScroll=true,lineCount=0;
    function togglePause(){paused=!paused;document.getElementById("pause-btn").textContent=paused?"Resume":"Pause";}
    function toggleAutoScroll(){autoScroll=!autoScroll;var b=document.getElementById("scroll-btn");b.textContent="Auto-scroll: "+(autoScroll?"ON":"OFF");b.style.color=autoScroll?"#00ff88":"#ff4444";}
    function clearLogs(){document.getElementById("log-container").innerHTML="";lineCount=0;document.getElementById("line-count").textContent="0";}
    function startRalph(){var p=document.getElementById("ralph-pairs").value;window.location.href="/ralph/start?pairs="+encodeURIComponent(p);}
    async function toggleAutopilot(){try{var r=await fetch("/api/toggle_autopilot");var d=await r.json();var el=document.getElementById("ap-toggle");el.textContent=d.enabled?"ON":"OFF";el.style.color=d.enabled?"#00ff88":"#ff4444";document.getElementById("pending-panel").style.display=d.enabled?"none":"block";}catch(e){}}
    async function toggleDailyTarget(){try{var r=await fetch("/api/toggle_daily_target");var d=await r.json();var el=document.getElementById("dt-toggle");el.textContent=d.enabled?"ON":"OFF";el.style.color=d.enabled?"#00ff88":"#ff4444";}catch(e){}}
    async function toggleWarmup(){try{var r=await fetch("/api/toggle_warmup");var d=await r.json();var el=document.getElementById("wu-toggle");el.textContent=d.enabled?"ON":"OFF";el.style.color=d.enabled?"#00ff88":"#ff4444";}catch(e){}}
    async function toggleDailySL(){try{var r=await fetch("/api/toggle_daily_sl");var d=await r.json();var el=document.getElementById("sl-toggle");el.textContent=d.enabled?"ON":"OFF";el.style.color=d.enabled?"#00ff88":"#ff4444";}catch(e){}}
    async function approveTrade(sym){try{var r=await fetch("/api/approve_trade?symbol="+sym);var d=await r.json();if(d.ok){var btn=document.getElementById("btn-"+sym);if(btn){btn.textContent="SENT!";btn.style.background="#00ff88";}}}catch(e){}}
    async function fetchPending(){var panel=document.getElementById("pending-panel");if(!panel||panel.style.display==="none")return;try{var r=await fetch("/api/pending_signals");var d=await r.json();var el=document.getElementById("pending-signals");if(!d||d.length===0){el.innerHTML='<p style="color:#888;">No signals. Waiting for next scan...</p>';return;}var h="<table><tr><th>Symbol</th><th>Dir</th><th>Conf</th><th>Agreement</th><th>ML</th><th>TF</th><th>Algos</th><th>Action</th></tr>";d.forEach(function(s){var dc=s.direction==="BUY"?"#00ff88":"#ff4444";var ml=Object.entries(s.ml||{}).map(function(e){return e[0]+":"+e[1].pred+"("+e[1].acc+"%)"}).join(" ");var tf=Object.entries(s.tf||{}).map(function(e){return e[0]+"="+e[1]}).join(" ");var algos=Object.entries(s.algos||{}).sort(function(a,b){return Math.abs(b[1])-Math.abs(a[1])}).map(function(e){return e[0]+":"+(e[1]>0?"+":"")+e[1]}).join(" ");h+='<tr><td><b>'+s.sym+'</b></td><td style="color:'+dc+';font-weight:bold;">'+s.direction+'</td><td>'+s.confidence+'%</td><td>'+s.agreement+'%</td><td style="font-size:11px;">'+ml+'</td><td style="font-size:11px;">'+tf+'</td><td style="font-size:11px;">'+algos+'</td><td><button id="btn-'+s.sym+'" onclick="approveTrade(\\x27'+s.sym+'\\x27)" style="background:#ffaa00;color:#000;border:none;padding:8px 20px;cursor:pointer;font-weight:bold;font-size:14px;">OPEN '+s.direction+'</button></td></tr>';});h+="</table>";el.innerHTML=h;}catch(e){}}
    setInterval(fetchPending,3000);
    var fetching=false;
    async function fetchLogs(){if(paused||fetching)return;fetching=true;try{var r=await fetch("/api/ralph_logs?offset="+lastOffset);var d=await r.json();var el=document.getElementById("ralph-status");if(el){el.textContent=d.status?d.status.toUpperCase():"?";el.style.color=d.status==="running"?"#00ff88":"#ff4444";}if(d.lines&&d.lines.length>0){var c=document.getElementById("log-container");var html="";d.lines.forEach(function(l){html+=l;lineCount++;});c.insertAdjacentHTML("beforeend",html);lastOffset=d.offset;document.getElementById("line-count").textContent=lineCount;if(lineCount>2000){var nodes=c.children;while(nodes.length>1500)nodes[0].remove();}if(autoScroll)c.scrollTop=c.scrollHeight;}}catch(e){}fetching=false;}
    setInterval(fetchLogs,3000);setTimeout(fetchLogs,500);
    </script>"""
    html += HTML_FOOTER
    return html


def api_logs(offset=0):
    """API endpoint: returns new log lines since offset as JSON"""
    try:
        with open(RALPH_LOG, 'r', encoding='utf-8', errors='ignore') as f:
            f.seek(offset)
            new_data = f.read()
            new_offset = f.tell()
    except:
        return json.dumps({'lines': [], 'offset': offset})

    lines = []
    for line in new_data.split('\n'):
        line = line.rstrip()
        if line:
            lines.append(colorize_log_line(line))

    return json.dumps({'lines': lines, 'offset': new_offset})


def page_training():
    """Training page — shows instruments, training status, train buttons"""
    volumes = get_all_volumes()

    # Get training status for each instrument
    models_dir = r"C:\claude\models"

    html = HTML_HEADER.replace('content="30"', 'content="10"')
    html += "<h1>Model Training</h1>"

    # Check if any training is running
    if pm and pm.is_running('trainer'):
        status = pm.get_process_status('trainer')
        html += f"""
        <div style="background:#1a2a1a; border:1px solid #00ff88; padding:15px; margin:10px 0;">
            <h3 style="color:#00ff88;">Training in progress: {status.get('args','')}</h3>
            <p>PID: {status.get('pid','')} | Started: {status.get('started','')[:19]}</p>
            <a href="/training/logs" style="background:#00aaff; color:#000; padding:8px 20px; text-decoration:none; font-weight:bold;">View Training Logs</a>
            <a href="/training/stop" style="background:#ff4444; color:#fff; padding:8px 20px; text-decoration:none; margin-left:10px;">Stop Training</a>
        </div>
        """

    html += """<table>
    <tr><th>Symbol</th><th>Category</th><th>Model File</th><th>Trained</th><th>Age</th><th>Action</th></tr>"""

    # Check which instruments have optimized params
    try:
        db_t = get_db()
        optimized_syms = set(r[0] for r in db_t.execute("SELECT symbol FROM instrument_params").fetchall())
        db_t.close()
    except:
        optimized_syms = set()

    for v in volumes:
        sym = v['symbol']
        model_path = os.path.join(models_dir, f"{sym}_trained.pkl")
        has_model = os.path.exists(model_path)
        has_params = sym in optimized_syms

        if has_model:
            mtime = os.path.getmtime(model_path)
            age_hours = (time.time() - mtime) / 3600
            age_days = age_hours / 24
            if age_hours < 24:
                age_str = f"{age_hours:.1f}h"
            else:
                age_str = f"{age_days:.1f}d"
            size_kb = os.path.getsize(model_path) / 1024
            trained = f'<span class="passed">ML YES</span> ({size_kb:.0f}KB)'
            age_cell = age_str
            skip_note = ' <span style="color:#888; font-size:10px;">(skip)</span>' if age_days < 30 else ' <span style="color:#ff6600; font-size:10px;">(stale)</span>'
            age_cell += skip_note
        elif has_params:
            trained = '<span style="color:#ff6600;">NEEDS TRAINING</span>'
            age_cell = '<span style="color:#888;">rules only, no ML</span>'
        else:
            trained = '<span class="blocked">NOT READY</span>'
            age_cell = '<span style="color:#ff4444;">no params, no ML</span>'

        html += f"""<tr>
            <td><b>{sym}</b></td>
            <td>{v['category']}</td>
            <td>{sym}_trained.pkl</td>
            <td>{trained}</td>
            <td>{age_cell}</td>
            <td><a href="/training/start?symbol={sym}" style="background:#ffaa00; color:#000; padding:4px 12px; text-decoration:none; font-size:12px;">Train</a></td>
        </tr>"""

    html += "</table>"
    html += """
    <br>
    <a href="/training/start?symbol=ALL" style="background:#00ff88; color:#000; padding:10px 30px; text-decoration:none; font-weight:bold; font-size:16px;">Train ALL Instruments</a>
    <a href="/training/optimize?symbol=ALL" style="background:#ffaa00; color:#000; padding:10px 30px; text-decoration:none; font-weight:bold; font-size:16px; margin-left:10px;">Optimize ALL Parameters</a>
    <p style="color:#666; margin-top:10px;">Train ALL skips instruments trained within 30 days. Click individual Train to force retrain.<br>
    Page auto-refreshes every 10s — instruments appear as trained when each one completes.</p>
    """
    html += HTML_FOOTER
    return html


def page_training_logs():
    """Streaming training logs page — CI/CD style"""
    html = HTML_HEADER.replace('content="30"', 'content="999999"')

    status = pm.get_process_status('trainer') if pm else {'status': 'not_started'}
    is_running = status['status'] == 'running'
    status_color = '#00ff88' if is_running else '#ff4444'
    status_text = 'RUNNING' if is_running else status['status'].upper()

    html += f"""
    <h1>Training Logs <span id="status" style="font-size:14px; color:{status_color};">{status_text}</span></h1>
    <p style="color:#666">
        <span id="line-count">0</span> lines |
        <button onclick="clearLogs()" style="background:#333;color:#fff;border:1px solid #555;padding:3px 10px;cursor:pointer;">Clear</button>
        <a href="/training" style="background:#333;color:#ffaa00;border:1px solid #555;padding:3px 10px;text-decoration:none;">Back to Training</a>
    </p>
    <div id="log-container"></div>
    """
    html += """<script>
    var lastOffset=0,lineCount=0;
    function clearLogs(){document.getElementById("log-container").innerHTML="";lineCount=0;document.getElementById("line-count").textContent="0";}
    async function fetchLogs(){try{var r=await fetch("/api/training_logs?offset="+lastOffset);var d=await r.json();var el=document.getElementById("status");if(el){el.textContent=d.status?d.status.toUpperCase():"?";el.style.color=d.status==="running"?"#00ff88":"#ff4444";}if(d.lines&&d.lines.length>0){var c=document.getElementById("log-container");d.lines.forEach(function(l){var p=document.createElement("p");p.className="log-line";p.textContent=l;if(l.indexOf("ERROR")>=0)p.style.color="#ff4444";else if(l.indexOf("acc=")>=0||l.indexOf("DONE")>=0)p.style.color="#00ff88";else if(l.indexOf("Training")>=0||l.indexOf("===")>=0)p.style.color="#00aaff";else if(l.indexOf("Download")>=0)p.style.color="#ffaa00";c.appendChild(p);lineCount++;});lastOffset=d.offset;document.getElementById("line-count").textContent=lineCount;c.scrollTop=c.scrollHeight;}}catch(e){}}
    setInterval(fetchLogs,2000);fetchLogs();
    </script>"""
    html += HTML_FOOTER
    return html


import time


class DashboardHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        """Handle settings form submission"""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length).decode('utf-8')

        if self.path.startswith('/settings'):
            from urllib.parse import parse_qs, urlparse
            params = parse_qs(post_data)
            parsed_url = urlparse(self.path)
            url_params = parse_qs(parsed_url.query)
            tab = url_params.get('tab', ['volumes'])[0]

            if tab == 'account':
                # Save MT5 account settings
                try:
                    from mt5_config import save_account
                    mt5_path = params.get('mt5_path', [''])[0]
                    mt5_login = params.get('mt5_login', [''])[0]
                    mt5_password = params.get('mt5_password', [''])[0]
                    mt5_server = params.get('mt5_server', [''])[0]
                    save_account(mt5_path, mt5_login, mt5_password, mt5_server)
                    content = page_settings(message=f"Account saved: {mt5_login}@{mt5_server}. Restart Ralph/Trainer to apply.", tab='account')
                except Exception as e:
                    content = page_settings(message=f"Error saving account: {e}", tab='account')

            elif tab == 'instruments' and url_params.get('symbol'):
                # Save per-instrument params
                sym = url_params['symbol'][0]
                updated = 0
                db = get_db()
                for key in ['min_confidence', 'vol_coefficient', 'optimal_tp', 'optimal_sl', 'sl_multiplier',
                            'min_ml_agree', 'min_tf_agree', 'min_ml_accuracy',
                            'target_eur', 'trail_buf', 'max_loss_eur', 'min_equity',
                            'best_hour', 'worst_hour']:
                    val = params.get(f'ip_{key}', [None])[0]
                    if val is not None:
                        try:
                            db.execute(f"UPDATE instrument_params SET {key} = ? WHERE symbol = ?", (float(val), sym))
                            updated += 1
                        except: pass
                for key in ['best_algo', 'worst_algo']:
                    val = params.get(f'ip_{key}', [None])[0]
                    if val is not None:
                        db.execute(f"UPDATE instrument_params SET {key} = ? WHERE symbol = ?", (val, sym))
                        updated += 1
                db.commit()
                db.close()
                content = page_settings(message=f"Saved {updated} params for {sym}.", tab='instruments', symbol=sym)

            else:
                # Save per-instrument confidence + vol_coefficient
                volumes = get_all_volumes()
                updated = 0
                db_s = get_db()
                for v in volumes:
                    sym = v['symbol']
                    new_conf = params.get(f'conf_{sym}', [None])[0]
                    new_coeff = params.get(f'coeff_{sym}', [None])[0]
                    if new_conf or new_coeff:
                        try:
                            conf_val = float(new_conf) / 100.0 if new_conf else 0.60
                            coeff_val = float(new_coeff) if new_coeff else 2.0
                            db_s.execute("""INSERT INTO instrument_params (symbol, min_confidence, vol_coefficient)
                                VALUES (?, ?, ?)
                                ON CONFLICT(symbol) DO UPDATE SET min_confidence = ?, vol_coefficient = ?""",
                                (sym, conf_val, coeff_val, conf_val, coeff_val))
                            updated += 1
                        except: pass
                db_s.commit()
                db_s.close()
                content = page_settings(message=f"Saved {updated} instruments.", tab='volumes')
        else:
            content = page_home()

        self.send_response(200)
        self.send_header('Content-type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(content.encode('utf-8'))

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        try:
            if parsed.path == '/signals':
                symbol = params.get('symbol', [None])[0]
                content = page_signals(symbol=symbol)
                content_type = 'text/html'
            elif parsed.path == '/rankings':
                content = page_rankings()
                content_type = 'text/html'
            elif parsed.path == '/logs':
                content = page_logs()
                content_type = 'text/html'
            elif parsed.path == '/settings':
                tab = params.get('tab', ['volumes'])[0]
                sym = params.get('symbol', [None])[0]
                content = page_settings(tab=tab, symbol=sym)
                content_type = 'text/html'
            elif parsed.path == '/training':
                content = page_training()
                content_type = 'text/html'
            elif parsed.path == '/training/logs':
                content = page_training_logs()
                content_type = 'text/html'
            elif parsed.path == '/training/optimize':
                sym = params.get('symbol', ['ALL'])[0]
                if pm:
                    args = sym if sym != 'ALL' else ''
                    pm.start_process('trainer', 'instrument_optimizer.py', args)
                content = '<html><head><meta http-equiv="refresh" content="1;url=/training/logs"></head><body>Starting optimizer...</body></html>'
                content_type = 'text/html'
            elif parsed.path == '/training/start':
                sym = params.get('symbol', ['ALL'])[0]
                if pm:
                    args = sym if sym != 'ALL' else ''
                    pm.start_process('trainer', 'trainer.py', args)
                content = '<html><head><meta http-equiv="refresh" content="1;url=/training/logs"></head><body>Starting trainer...</body></html>'
                content_type = 'text/html'
            elif parsed.path == '/training/stop':
                if pm: pm.stop_process('trainer')
                content = '<html><head><meta http-equiv="refresh" content="1;url=/training"></head><body>Stopping...</body></html>'
                content_type = 'text/html'
            elif parsed.path == '/ralph/start':
                pairs = params.get('pairs', ['BTCUSD,ETHUSD'])[0]
                if pm:
                    pm.start_process('ralph', 'ralph_wiggum.py', pairs)
                content = '<html><head><meta http-equiv="refresh" content="1;url=/logs"></head><body>Starting Ralph...</body></html>'
                content_type = 'text/html'
            elif parsed.path == '/ralph/stop':
                if pm: pm.stop_process('ralph')
                content = '<html><head><meta http-equiv="refresh" content="1;url=/logs"></head><body>Stopping Ralph...</body></html>'
                content_type = 'text/html'
            elif parsed.path == '/api/logs':
                offset = int(params.get('offset', [0])[0])
                content = api_logs(offset=offset)
                content_type = 'application/json'
            elif parsed.path == '/api/ralph_logs':
                offset = int(params.get('offset', [0])[0])
                lines = []; new_offset = 0; status = 'stopped'
                if pm:
                    lines, new_offset = pm.get_process_logs('ralph', offset)
                    status = 'running' if pm.is_running('ralph') else 'stopped'
                # Fallback: read ralph_log.txt if no in-memory logs
                if not lines and offset == 0:
                    try:
                        with open(r"C:\claude\ralph_log.txt", 'r', encoding='utf-8', errors='ignore') as f:
                            all_lines = [l.rstrip() for l in f.readlines() if l.strip()]
                            lines = all_lines[-50:]  # last 50 lines only on initial load
                            new_offset = len(lines)
                    except:
                        pass
                colored = [colorize_log_line(l) for l in lines]
                content = json.dumps({'lines': colored, 'offset': new_offset, 'status': status})
                content_type = 'application/json'
            elif parsed.path == '/api/training_logs':
                offset = int(params.get('offset', [0])[0])
                lines = []; new_offset = 0; status = 'stopped'
                if pm:
                    lines, new_offset = pm.get_process_logs('trainer', offset)
                    status = 'running' if pm.is_running('trainer') else 'stopped'
                # Fallback: read trainer's own log file if no in-memory logs
                if not lines and offset == 0:
                    try:
                        with open(r"C:\claude\trainer_log.txt", 'r', encoding='utf-8', errors='ignore') as f:
                            all_lines = [l.rstrip() for l in f.readlines() if l.strip()]
                            lines = all_lines[-500:]  # last 500 lines
                            new_offset = len(lines)
                    except:
                        pass
                content = json.dumps({'lines': lines, 'offset': new_offset, 'status': status})
                content_type = 'application/json'
            elif parsed.path == '/api/toggle_autopilot':
                try:
                    from scan_recorder import get_param as _gp3, set_param as _sp3
                    current = int(_gp3('AUTOPILOT', 1))
                    new_val = 0 if current else 1
                    _sp3('AUTOPILOT', new_val)
                    content = json.dumps({'enabled': bool(new_val)})
                except Exception as e:
                    content = json.dumps({'enabled': True, 'error': str(e)})
                content_type = 'application/json'
            elif parsed.path == '/api/toggle_daily_target':
                try:
                    from scan_recorder import get_param as _gp4, set_param as _sp4
                    current = int(_gp4('DAILY_TARGET_ENABLED', 1))
                    new_val = 0 if current else 1
                    _sp4('DAILY_TARGET_ENABLED', new_val)
                    content = json.dumps({'enabled': bool(new_val)})
                except Exception as e:
                    content = json.dumps({'enabled': True, 'error': str(e)})
                content_type = 'application/json'
            elif parsed.path == '/api/toggle_warmup':
                try:
                    from scan_recorder import get_param as _gp5, set_param as _sp5
                    current = int(_gp5('WARMUP_ENABLED', 1))
                    new_val = 0 if current else 1
                    _sp5('WARMUP_ENABLED', new_val)
                    content = json.dumps({'enabled': bool(new_val)})
                except Exception as e:
                    content = json.dumps({'enabled': True, 'error': str(e)})
                content_type = 'application/json'
            elif parsed.path == '/api/toggle_daily_sl':
                try:
                    from scan_recorder import get_param as _gp6, set_param as _sp6
                    current = int(_gp6('DAILY_SL_ENABLED', 1))
                    new_val = 0 if current else 1
                    _sp6('DAILY_SL_ENABLED', new_val)
                    content = json.dumps({'enabled': bool(new_val)})
                except Exception as e:
                    content = json.dumps({'enabled': True, 'error': str(e)})
                content_type = 'application/json'
            elif parsed.path == '/api/pending_signals':
                try:
                    sig_file = r"C:\claude\ralph_pending_signals.json"
                    if os.path.exists(sig_file):
                        with open(sig_file, 'r') as f:
                            content = f.read()
                    else:
                        content = '[]'
                except:
                    content = '[]'
                content_type = 'application/json'
            elif parsed.path == '/api/approve_trade':
                sym = params.get('symbol', [None])[0]
                if sym:
                    try:
                        approve_file = r"C:\claude\ralph_approved_trades.json"
                        existing = []
                        if os.path.exists(approve_file):
                            with open(approve_file, 'r') as f:
                                existing = json.load(f)
                        existing.append({'sym': sym, 'time': datetime.utcnow().isoformat()})
                        with open(approve_file, 'w') as f:
                            json.dump(existing, f)
                        content = json.dumps({'ok': True, 'sym': sym})
                    except Exception as e:
                        content = json.dumps({'ok': False, 'error': str(e)})
                else:
                    content = json.dumps({'ok': False, 'error': 'no symbol'})
                content_type = 'application/json'
            else:
                content = page_home()
                content_type = 'text/html'
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            content = HTML_HEADER + f"<h1>Error</h1><pre style='color:red'>{tb}</pre>" + HTML_FOOTER
            content_type = 'text/html'

        try:
            self.send_response(200)
            self.send_header('Content-type', f'{content_type}; charset=utf-8')
            self.end_headers()
            self.wfile.write(content.encode('utf-8'))
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass  # browser disconnected — harmless

    def log_message(self, format, *args):
        pass


def start_dashboard(port=PORT):
    server = HTTPServer(('0.0.0.0', port), DashboardHandler)
    print(f"Dashboard running at http://localhost:{port}")
    print(f"  /signals  — Scan Signal Details")
    print(f"  /rankings — Rankings by Round")
    server.serve_forever()


if __name__ == "__main__":
    start_dashboard()
