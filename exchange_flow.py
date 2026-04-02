"""
Exchange Order Flow — Heatmap, Absorption, Sweeps, Liquidations
================================================================
Pulls real-time data from Binance, Bybit, Coinbase, OKX.
No API keys needed — all public endpoints.

Provides:
1. Order book heatmap — where are the big walls?
2. Absorption detection — is a wall being eaten?
3. Sweep detection — did price just sweep liquidity?
4. Liquidation cascade — are leveraged traders getting wiped?
5. Buy/Sell volume imbalance from recent trades
"""

import warnings
warnings.filterwarnings('ignore')

import json
import time
import numpy as np
from datetime import datetime
from urllib.request import urlopen, Request
from urllib.error import URLError

# Symbol mapping: MT5 name → exchange pairs
SYMBOL_MAP = {
    'BTCUSD': {'binance': 'BTCUSDT', 'bybit': 'BTCUSDT', 'coinbase': 'BTC-USD', 'okx': 'BTC-USDT'},
    'ETHUSD': {'binance': 'ETHUSDT', 'bybit': 'ETHUSDT', 'coinbase': 'ETH-USD', 'okx': 'ETH-USDT'},
    'SOLUSD': {'binance': 'SOLUSDT', 'bybit': 'SOLUSDT', 'coinbase': 'SOL-USD', 'okx': 'SOL-USDT'},
    'XRPUSD': {'binance': 'XRPUSDT', 'bybit': 'XRPUSDT', 'coinbase': 'XRP-USD', 'okx': 'XRP-USDT'},
    'ADAUSD': {'binance': 'ADAUSDT', 'bybit': 'ADAUSDT', 'coinbase': 'ADA-USD', 'okx': 'ADA-USDT'},
    'DOGUSD': {'binance': 'DOGEUSDT', 'bybit': 'DOGEUSDT', 'coinbase': 'DOGE-USD', 'okx': 'DOGE-USDT'},
    'LTCUSD': {'binance': 'LTCUSDT', 'bybit': 'LTCUSDT', 'coinbase': 'LTC-USD', 'okx': 'LTC-USDT'},
    'BNBUSD': {'binance': 'BNBUSDT', 'bybit': 'BNBUSDT', 'coinbase': None, 'okx': 'BNB-USDT'},
    'XAUUSD': {'binance': None, 'bybit': None, 'coinbase': None, 'okx': None},  # not on crypto exchanges
    'XAGUSD': {'binance': None, 'bybit': None, 'coinbase': None, 'okx': None},
}

_cache = {}  # simple TTL cache
CACHE_TTL = 5  # seconds


def _fetch_json(url, timeout=5):
    """Fetch JSON from URL with caching"""
    now = time.time()
    if url in _cache and now - _cache[url]['time'] < CACHE_TTL:
        return _cache[url]['data']
    try:
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            _cache[url] = {'data': data, 'time': now}
            return data
    except:
        return None


# ============================================================
# BINANCE
# ============================================================

def binance_order_book(symbol, limit=100):
    """Get Binance order book depth"""
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    data = _fetch_json(f'https://api.binance.com/api/v3/depth?symbol={pair}&limit={limit}')
    if not data: return None
    return {
        'bids': [(float(p), float(q)) for p, q in data.get('bids', [])],
        'asks': [(float(p), float(q)) for p, q in data.get('asks', [])],
    }


def binance_recent_trades(symbol, limit=500):
    """Get recent trades from Binance"""
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    data = _fetch_json(f'https://api.binance.com/api/v3/trades?symbol={pair}&limit={limit}')
    if not data: return None
    return [{
        'price': float(t['price']),
        'qty': float(t['qty']),
        'is_buyer': not t['isBuyerMaker'],  # True = market buy
        'time': t['time'],
    } for t in data]


def binance_liquidations(symbol):
    """Get recent forced liquidations from Binance Futures"""
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    data = _fetch_json(f'https://fapi.binance.com/fapi/v1/forceOrders?symbol={pair}&limit=50')
    if not data: return None
    return [{
        'side': l.get('side', ''),
        'price': float(l.get('price', 0)),
        'qty': float(l.get('origQty', 0)),
        'time': l.get('time', 0),
    } for l in data]


# ============================================================
# BYBIT
# ============================================================

def bybit_order_book(symbol, limit=50):
    """Get Bybit order book"""
    pair = SYMBOL_MAP.get(symbol, {}).get('bybit')
    if not pair: return None
    data = _fetch_json(f'https://api.bybit.com/v5/market/orderbook?category=linear&symbol={pair}&limit={limit}')
    if not data or 'result' not in data: return None
    result = data['result']
    return {
        'bids': [(float(p), float(q)) for p, q in result.get('b', [])],
        'asks': [(float(p), float(q)) for p, q in result.get('a', [])],
    }


def bybit_recent_trades(symbol, limit=200):
    """Get recent trades from Bybit"""
    pair = SYMBOL_MAP.get(symbol, {}).get('bybit')
    if not pair: return None
    data = _fetch_json(f'https://api.bybit.com/v5/market/recent-trade?category=linear&symbol={pair}&limit={limit}')
    if not data or 'result' not in data: return None
    return [{
        'price': float(t['price']),
        'qty': float(t['size']),
        'is_buyer': t['side'] == 'Buy',
        'time': int(t['time']),
    } for t in data['result'].get('list', [])]


# ============================================================
# COINBASE
# ============================================================

def coinbase_order_book(symbol, level=2):
    """Get Coinbase order book"""
    pair = SYMBOL_MAP.get(symbol, {}).get('coinbase')
    if not pair: return None
    data = _fetch_json(f'https://api.exchange.coinbase.com/products/{pair}/book?level={level}')
    if not data: return None
    return {
        'bids': [(float(p), float(q)) for p, q, _ in data.get('bids', [])[:50]],
        'asks': [(float(p), float(q)) for p, q, _ in data.get('asks', [])[:50]],
    }


# ============================================================
# OKX
# ============================================================

def okx_liquidations(symbol):
    """Get recent liquidations from OKX"""
    pair = SYMBOL_MAP.get(symbol, {}).get('okx')
    if not pair: return None
    data = _fetch_json(f'https://www.okx.com/api/v5/public/liquidation-orders?instType=SWAP&instId={pair}-SWAP&state=filled&limit=20')
    if not data or 'data' not in data: return None
    liqs = []
    for item in data['data']:
        for d in item.get('details', []):
            liqs.append({
                'side': d.get('side', ''),
                'price': float(d.get('bkPx', 0)),
                'qty': float(d.get('sz', 0)),
            })
    return liqs


# ============================================================
# ANALYSIS FUNCTIONS
# ============================================================

def analyze_order_book_heatmap(symbol):
    """
    Combine order books from multiple exchanges.
    Find big walls (large limit orders) and imbalance.

    Returns: dict with walls, imbalance, pressure score
    """
    result = {
        'bid_walls': [],    # large buy walls [(price, total_qty)]
        'ask_walls': [],    # large sell walls [(price, total_qty)]
        'bid_total': 0,
        'ask_total': 0,
        'imbalance': 0,     # -1 to +1 (positive = more buyers)
        'score': 0,
        'exchanges_used': 0,
    }

    all_bids = {}  # price -> total qty
    all_asks = {}

    # Fetch from all exchanges
    for fetch_func in [binance_order_book, bybit_order_book, coinbase_order_book]:
        try:
            book = fetch_func(symbol)
            if not book: continue
            result['exchanges_used'] += 1
            for price, qty in book['bids']:
                all_bids[round(price, 2)] = all_bids.get(round(price, 2), 0) + qty
            for price, qty in book['asks']:
                all_asks[round(price, 2)] = all_asks.get(round(price, 2), 0) + qty
        except:
            continue

    if not all_bids and not all_asks:
        return result

    # Total volumes
    result['bid_total'] = sum(all_bids.values())
    result['ask_total'] = sum(all_asks.values())

    total = result['bid_total'] + result['ask_total']
    if total > 0:
        result['imbalance'] = (result['bid_total'] - result['ask_total']) / total

    # Find walls (orders > 3x average)
    if all_bids:
        avg_bid = np.mean(list(all_bids.values()))
        result['bid_walls'] = sorted(
            [(p, q) for p, q in all_bids.items() if q > avg_bid * 3],
            key=lambda x: -x[1])[:5]

    if all_asks:
        avg_ask = np.mean(list(all_asks.values()))
        result['ask_walls'] = sorted(
            [(p, q) for p, q in all_asks.items() if q > avg_ask * 3],
            key=lambda x: -x[1])[:5]

    # Score: positive = bullish pressure
    result['score'] = result['imbalance'] * 0.5
    # Big bid walls = support = bullish
    if result['bid_walls']:
        result['score'] += 0.15
    # Big ask walls = resistance = bearish
    if result['ask_walls']:
        result['score'] -= 0.15

    result['score'] = max(-1.0, min(1.0, result['score']))
    return result


def analyze_trade_flow(symbol):
    """
    Analyze recent trades from exchanges.
    Detect buy/sell pressure, large trades (whales), absorption.

    Returns: dict with flow score, whale trades, absorption
    """
    result = {
        'buy_volume': 0,
        'sell_volume': 0,
        'imbalance': 0,
        'whale_trades': [],    # trades > 5x average
        'absorption': None,    # is a wall being absorbed?
        'score': 0,
    }

    all_trades = []

    for fetch_func in [binance_recent_trades, bybit_recent_trades]:
        try:
            trades = fetch_func(symbol)
            if trades:
                all_trades.extend(trades)
        except:
            continue

    if not all_trades:
        return result

    # Calculate buy/sell volumes
    for t in all_trades:
        vol = t['price'] * t['qty']
        if t['is_buyer']:
            result['buy_volume'] += vol
        else:
            result['sell_volume'] += vol

    total = result['buy_volume'] + result['sell_volume']
    if total > 0:
        result['imbalance'] = (result['buy_volume'] - result['sell_volume']) / total

    # Detect whale trades (> 5x average trade size)
    sizes = [t['price'] * t['qty'] for t in all_trades]
    avg_size = np.mean(sizes) if sizes else 0

    for t in all_trades:
        trade_size = t['price'] * t['qty']
        if trade_size > avg_size * 5:
            result['whale_trades'].append({
                'side': 'BUY' if t['is_buyer'] else 'SELL',
                'size_usd': round(trade_size),
                'price': t['price'],
                'ratio': round(trade_size / avg_size, 1),
            })

    # Sort whales by size
    result['whale_trades'] = sorted(result['whale_trades'], key=lambda x: -x['size_usd'])[:5]

    # Absorption detection: are recent trades mostly one-sided but price not moving?
    if len(all_trades) >= 20:
        recent = all_trades[-20:]
        prices = [t['price'] for t in recent]
        price_range = max(prices) - min(prices)
        avg_price = np.mean(prices)
        range_pct = price_range / avg_price * 100 if avg_price > 0 else 0

        recent_buy_vol = sum(t['price'] * t['qty'] for t in recent if t['is_buyer'])
        recent_sell_vol = sum(t['price'] * t['qty'] for t in recent if not t['is_buyer'])
        recent_total = recent_buy_vol + recent_sell_vol

        if recent_total > 0:
            recent_imbalance = abs(recent_buy_vol - recent_sell_vol) / recent_total

            # High imbalance but low price movement = absorption
            if recent_imbalance > 0.3 and range_pct < 0.05:
                dominant = 'BUY' if recent_buy_vol > recent_sell_vol else 'SELL'
                result['absorption'] = {
                    'type': f'{dominant}_ABSORBED',
                    'imbalance': round(recent_imbalance, 2),
                    'price_range_pct': round(range_pct, 4),
                }

    result['score'] = result['imbalance'] * 0.4
    # Whale trades affect score
    for w in result['whale_trades'][:3]:
        if w['side'] == 'BUY':
            result['score'] += 0.05
        else:
            result['score'] -= 0.05

    result['score'] = max(-1.0, min(1.0, result['score']))
    return result


def analyze_liquidations(symbol):
    """
    Get liquidation data from Binance + OKX.
    Liquidation cascades = forced selling/buying = strong directional move.

    Returns: dict with liquidation score, recent liquidations
    """
    result = {
        'long_liqs': 0,       # total long liquidations (USD)
        'short_liqs': 0,      # total short liquidations (USD)
        'cascade_risk': None,  # is there a liquidation cascade happening?
        'recent': [],
        'score': 0,
    }

    all_liqs = []

    for fetch_func in [binance_liquidations, okx_liquidations]:
        try:
            liqs = fetch_func(symbol)
            if liqs:
                all_liqs.extend(liqs)
        except:
            continue

    if not all_liqs:
        return result

    for l in all_liqs:
        vol = l['price'] * l['qty']
        side = l.get('side', '').upper()
        if side in ('SELL', 'SHORT'):
            result['long_liqs'] += vol   # longs getting liquidated = forced sell
        elif side in ('BUY', 'LONG'):
            result['short_liqs'] += vol  # shorts getting liquidated = forced buy

    result['recent'] = all_liqs[:10]

    # If mostly longs getting liquidated = bearish cascade
    # If mostly shorts getting liquidated = bullish cascade
    total_liqs = result['long_liqs'] + result['short_liqs']
    if total_liqs > 0:
        liq_imbalance = (result['short_liqs'] - result['long_liqs']) / total_liqs

        # Large liquidation volume = cascade
        if total_liqs > 1000000:  # > $1M in liquidations
            if liq_imbalance > 0.3:
                result['cascade_risk'] = 'SHORT_SQUEEZE'
            elif liq_imbalance < -0.3:
                result['cascade_risk'] = 'LONG_CASCADE'

        result['score'] = liq_imbalance * 0.3

    result['score'] = max(-1.0, min(1.0, result['score']))
    return result


def detect_sweeps(symbol):
    """
    Detect liquidity sweeps — price quickly moves to take out stops
    then reverses. Classic manipulation pattern.

    Returns: dict with sweep detection
    """
    result = {
        'sweep_detected': False,
        'sweep_type': None,  # 'STOP_HUNT_LOW' or 'STOP_HUNT_HIGH'
        'score': 0,
    }

    trades = binance_recent_trades(symbol, limit=500)
    if not trades or len(trades) < 100:
        return result

    prices = [t['price'] for t in trades]
    n = len(prices)

    # Split into 3 parts: first third, middle, last third
    p1 = prices[:n//3]
    p2 = prices[n//3:2*n//3]
    p3 = prices[2*n//3:]

    avg1 = np.mean(p1)
    min2 = min(p2) if p2 else avg1
    max2 = max(p2) if p2 else avg1
    avg3 = np.mean(p3)

    # Stop hunt low: price was stable, dipped sharply, then recovered
    if min2 < avg1 * 0.998 and avg3 > min2 * 1.001:
        result['sweep_detected'] = True
        result['sweep_type'] = 'STOP_HUNT_LOW'
        result['score'] = 0.3  # bullish — sweep of lows completed, going up

    # Stop hunt high: price was stable, spiked sharply, then dropped
    if max2 > avg1 * 1.002 and avg3 < max2 * 0.999:
        result['sweep_detected'] = True
        result['sweep_type'] = 'STOP_HUNT_HIGH'
        result['score'] = -0.3  # bearish — sweep of highs completed, going down

    return result


# ============================================================
# COMBINED ANALYSIS
# ============================================================

def get_exchange_flow_score(symbol, direction):
    """
    Combine all exchange data into a single score for entry timing.

    Returns: dict with combined score, all component details
    """
    if symbol not in SYMBOL_MAP or not SYMBOL_MAP[symbol].get('binance'):
        return {
            'score': 0,
            'available': False,
            'reason': 'not a crypto instrument',
        }

    heatmap = analyze_order_book_heatmap(symbol)
    flow = analyze_trade_flow(symbol)
    liqs = analyze_liquidations(symbol)
    sweeps = detect_sweeps(symbol)

    # Combine scores: 30% heatmap, 30% flow, 20% liquidations, 20% sweeps
    combined = (
        heatmap['score'] * 0.30 +
        flow['score'] * 0.30 +
        liqs['score'] * 0.20 +
        sweeps['score'] * 0.20
    )

    # Adjust for direction: positive combined + BUY direction = good
    if direction == 1:
        dir_score = combined
    else:
        dir_score = -combined

    dir_score = max(-1.0, min(1.0, dir_score))

    return {
        'score': round(dir_score, 3),
        'available': True,
        'heatmap': {
            'score': round(heatmap['score'], 3),
            'imbalance': round(heatmap['imbalance'], 3),
            'bid_walls': len(heatmap['bid_walls']),
            'ask_walls': len(heatmap['ask_walls']),
            'exchanges': heatmap['exchanges_used'],
        },
        'flow': {
            'score': round(flow['score'], 3),
            'imbalance': round(flow['imbalance'], 3),
            'whale_count': len(flow['whale_trades']),
            'whales': flow['whale_trades'][:3],
            'absorption': flow['absorption'],
        },
        'liquidations': {
            'score': round(liqs['score'], 3),
            'long_liqs_usd': round(liqs['long_liqs']),
            'short_liqs_usd': round(liqs['short_liqs']),
            'cascade': liqs['cascade_risk'],
        },
        'sweeps': {
            'detected': sweeps['sweep_detected'],
            'type': sweeps['sweep_type'],
            'score': round(sweeps['score'], 3),
        },
    }
