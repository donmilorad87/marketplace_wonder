"""
Decision Table — Bridge between Python algos and Claude Code
==============================================================
Ralph runs v5 scan and writes results to a JSON file.
Claude Code reads this file via /trading command to decide whether to trade.

The table contains ALL scores from ALL 11 analysis layers,
formatted so Claude can make an informed human-like decision.
"""

import json
import os
from datetime import datetime

TABLE_PATH = r"C:\claude\decision_table.json"


def write_decision_table(symbol, master, ml_results, tf_signals, individual_scores,
                         brain_details=None, mc_details=None, tcn_details=None,
                         smc_details=None, news_details=None, bt_details=None,
                         strategy_details=None, btc_details=None, visual_details=None,
                         account_info=None):
    """
    Write the full decision table as JSON for Claude Code to read.
    Contains every score, every algo, every signal — complete transparency.
    """
    table = {
        'timestamp': datetime.utcnow().isoformat(),
        'symbol': symbol,

        # MASTER DECISION
        'master': {
            'direction': {1: 'BUY', -1: 'SELL', 0: 'WAIT'}.get(master.get('direction', 0), 'WAIT'),
            'confidence': round(master.get('confidence', 0) * 100, 1),
            'score': round(master.get('score', 0), 4),
            'passed_safety': master.get('_passed', False),
            'block_reasons': master.get('_reasons', []),
        },

        # ACCOUNT
        'account': account_info or {},

        # ML MODELS (Layer 1)
        'ml_models': {},

        # RULE-BASED ALGOS (Layer 2)
        'algo_scores': {},

        # TIMEFRAME ALIGNMENT (Layer 3)
        'timeframes': {},

        # NEURAL BRAIN (Layer 4)
        'brain': {},

        # MONTE CARLO (Layer 5)
        'monte_carlo': {},

        # TCN (Layer 6)
        'tcn': {},

        # SMC (Layer 7)
        'smc': {},

        # VISUAL PATTERNS (Layer 8)
        'visual': {},

        # NEWS SENTIMENT (Layer 9)
        'news': {},

        # STRATEGY SELECTOR (Layer 10)
        'strategy': {},

        # BACKTEST (Layer 11)
        'backtest': {},

        # BTC SPECIFIC
        'btc': {},
    }

    # Fill ML models
    if ml_results:
        for name, r in ml_results.items():
            table['ml_models'][name] = {
                'prediction': {1: 'BUY', -1: 'SELL', 0: 'WAIT'}.get(r.get('pred', 0), '?'),
                'accuracy': round(r.get('acc', 0) * 100, 1),
                'buy_prob': round(r.get('buy', 0) * 100, 1),
                'sell_prob': round(r.get('sell', 0) * 100, 1),
            }

    # Fill algo scores
    if individual_scores:
        for name, score in individual_scores.items():
            direction = 'BUY' if score > 0.1 else ('SELL' if score < -0.1 else 'NEUTRAL')
            table['algo_scores'][name] = {
                'score': round(score, 3),
                'direction': direction,
                'strength': round(abs(score) * 100, 1),
            }

    # Fill timeframes
    if tf_signals:
        for tf, val in tf_signals.items():
            table['timeframes'][tf] = {
                'direction': 'UP' if val > 0 else ('DOWN' if val < 0 else 'NEUTRAL'),
                'value': val,
            }

    # Fill brain
    if brain_details:
        price = brain_details.get('price', {})
        table['brain'] = {
            'direction': price.get('direction', '?'),
            'confidence': round(price.get('confidence', 0) * 100, 1),
            'up_prob': round(price.get('up', 0) * 100, 1),
            'down_prob': round(price.get('down', 0) * 100, 1),
            'train_accuracy': round(brain_details.get('train_acc', 0) * 100, 1) if brain_details.get('train_acc', -1) >= 0 else 'cached',
            'historical_accuracy': round(brain_details.get('hist_acc', 0) * 100, 1),
        }

    # Fill Monte Carlo
    if mc_details:
        table['monte_carlo'] = {
            'buy_tp_probability': round(mc_details.get('buy_tp_prob', 0) * 100, 1),
            'sell_tp_probability': round(mc_details.get('sell_tp_prob', 0) * 100, 1),
            'buy_edge': round(mc_details.get('buy_edge', 0), 3),
            'sell_edge': round(mc_details.get('sell_edge', 0), 3),
            'expected_move_pct': round(mc_details.get('expected_move_pct', 0), 3),
        }

    # Fill TCN
    if tcn_details:
        table['tcn'] = {
            'signal': tcn_details.get('signal', '?'),
            'buy_prob': round(tcn_details.get('buy', 0) * 100, 1),
            'sell_prob': round(tcn_details.get('sell', 0) * 100, 1),
        }

    # Fill SMC
    if smc_details:
        table['smc'] = {
            'phase': smc_details.get('phase', 'unknown'),
            'sweep': smc_details.get('sweep', 'none'),
            'fvg_count': smc_details.get('fvg_count', 0),
            'ob_count': smc_details.get('ob_count', 0),
        }

    # Fill visual
    if visual_details:
        table['visual'] = {
            'score': round(visual_details.get('visual_score', 0), 3),
            'patterns': {k: v.get('pattern', 'none') for k, v in visual_details.get('patterns', {}).items()},
        }

    # Fill news
    if news_details:
        table['news'] = {
            'score': round(news_details.get('normalized', 0), 3),
            'article_count': news_details.get('count', 0),
            'sentiment': 'BULLISH' if news_details.get('normalized', 0) > 0.1 else ('BEARISH' if news_details.get('normalized', 0) < -0.1 else 'NEUTRAL'),
        }

    # Fill strategy
    if strategy_details:
        table['strategy'] = {
            'best_strategy': strategy_details.get('best_strategy', 'none'),
            'confidence': round(strategy_details.get('confidence', 0) * 100, 1),
            'signal': {1: 'BUY', -1: 'SELL', 0: 'SKIP'}.get(strategy_details.get('signal', 0), '?'),
            'selector_accuracy': round(strategy_details.get('selector_accuracy', 0) * 100, 1),
        }

    # Fill backtest
    if bt_details:
        table['backtest'] = {
            'win_rate': round(bt_details.get('win_rate', 0) * 100, 1),
            'profit_factor': round(bt_details.get('profit_factor', 0), 2),
            'trades_tested': bt_details.get('trades', 0),
            'verdict': 'PROFITABLE' if bt_details.get('win_rate', 0) > 0.5 else ('LOSING' if bt_details.get('win_rate', 0) < 0.35 else 'NEUTRAL'),
        }

    # Fill BTC
    if btc_details:
        active = {k: round(v, 3) for k, v in btc_details.items() if abs(v) > 0.1}
        table['btc'] = active

    # Write to file
    with open(TABLE_PATH, 'w') as f:
        json.dump(table, f, indent=2)

    return table


def read_decision_table():
    """Read the decision table — used by Claude Code /trading command"""
    if not os.path.exists(TABLE_PATH):
        return None
    try:
        with open(TABLE_PATH, 'r') as f:
            return json.load(f)
    except:
        return None


def format_decision_for_claude(table):
    """Format the decision table as a readable string for Claude Code"""
    if not table:
        return "No decision table available. Run Ralph first."

    lines = []
    lines.append(f"=== TRADING DECISION TABLE ===")
    lines.append(f"Symbol: {table['symbol']} | Time: {table['timestamp']}")
    lines.append(f"")

    m = table['master']
    lines.append(f"MASTER: {m['direction']} | Confidence: {m['confidence']}% | Score: {m['score']}")
    if m.get('block_reasons'):
        lines.append(f"  BLOCKED: {', '.join(m['block_reasons'])}")
    lines.append(f"")

    # ML Models
    lines.append(f"ML MODELS:")
    for name, r in table.get('ml_models', {}).items():
        lines.append(f"  {name:6s}: {r['prediction']:5s} acc={r['accuracy']}% B:{r['buy_prob']}% S:{r['sell_prob']}%")

    # Algos
    lines.append(f"\nALGORITHMS:")
    for name, r in sorted(table.get('algo_scores', {}).items(), key=lambda x: -abs(x[1]['score'])):
        if abs(r['score']) > 0.05:
            lines.append(f"  {name:15s}: {r['direction']:8s} score={r['score']:+.3f} strength={r['strength']}%")

    # Timeframes
    tf_str = " | ".join([f"{k}:{v['direction']}" for k, v in table.get('timeframes', {}).items()])
    lines.append(f"\nTIMEFRAMES: {tf_str}")

    # Brain
    b = table.get('brain', {})
    if b:
        lines.append(f"\nNEURAL BRAIN: {b.get('direction', '?')} conf={b.get('confidence', 0)}% up={b.get('up_prob', 0)}% down={b.get('down_prob', 0)}%")

    # Monte Carlo
    mc = table.get('monte_carlo', {})
    if mc:
        lines.append(f"MONTE CARLO: BUY_TP={mc.get('buy_tp_probability', 0)}% SELL_TP={mc.get('sell_tp_probability', 0)}% BuyEdge={mc.get('buy_edge', 0):+.3f}")

    # Strategy
    s = table.get('strategy', {})
    if s and s.get('best_strategy') != 'none':
        lines.append(f"STRATEGY: best={s.get('best_strategy')} {s.get('signal', '?')} conf={s.get('confidence', 0)}%")

    # SMC
    smc = table.get('smc', {})
    if smc and smc.get('phase') != 'unknown':
        lines.append(f"SMC: phase={smc.get('phase')} sweep={smc.get('sweep')}")

    # News
    n = table.get('news', {})
    if n:
        lines.append(f"NEWS: {n.get('sentiment', '?')} ({n.get('article_count', 0)} articles) score={n.get('score', 0):+.3f}")

    # Backtest
    bt = table.get('backtest', {})
    if bt:
        lines.append(f"BACKTEST: {bt.get('verdict', '?')} WR={bt.get('win_rate', 0)}% PF={bt.get('profit_factor', 0)} ({bt.get('trades_tested', 0)} trades)")

    # BTC
    btc = table.get('btc', {})
    if btc:
        btc_str = " ".join([f"{k}:{v:+.3f}" for k, v in btc.items()])
        lines.append(f"BTC ALGOS: {btc_str}")

    lines.append(f"\n=== END DECISION TABLE ===")
    return "\n".join(lines)
