"""
Exchange Order Flow — CONTRARIAN Analysis
============================================
Pulls real-time data from Binance, Bybit, Coinbase.
CONTRARIAN LOGIC: heavy buying = price goes DOWN, heavy selling = price goes UP
(retail traders are usually wrong, market makers push price against majority)

Provides:
1. Order book heatmap — where are the big walls?
2. Absorption detection — is a wall being eaten?
3. Sweep detection — did price just sweep liquidity?
4. Liquidation cascade — leveraged traders getting wiped
5. Buy/Sell volume imbalance (CONTRARIAN interpretation)
"""

import json
import time
import numpy as np
from urllib.request import urlopen, Request

SYMBOL_MAP = {
    'BTCUSD': {'binance': 'BTCUSDT', 'bybit': 'BTCUSDT', 'coinbase': 'BTC-USD'},
    'ETHUSD': {'binance': 'ETHUSDT', 'bybit': 'ETHUSDT', 'coinbase': 'ETH-USD'},
    'SOLUSD': {'binance': 'SOLUSDT', 'bybit': 'SOLUSDT', 'coinbase': 'SOL-USD'},
    'XRPUSD': {'binance': 'XRPUSDT', 'bybit': 'XRPUSDT', 'coinbase': 'XRP-USD'},
    'ADAUSD': {'binance': 'ADAUSDT', 'bybit': 'ADAUSDT', 'coinbase': 'ADA-USD'},
    'DOGUSD': {'binance': 'DOGEUSDT', 'bybit': 'DOGEUSDT', 'coinbase': 'DOGE-USD'},
    'BNBUSD': {'binance': 'BNBUSDT', 'bybit': 'BNBUSDT', 'coinbase': None},
}

_cache = {}
CACHE_TTL = 5


def _fetch(url, timeout=5):
    now = time.time()
    if url in _cache and now - _cache[url]['t'] < CACHE_TTL:
        return _cache[url]['d']
    try:
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
            _cache[url] = {'d': data, 't': now}
            return data
    except:
        return None


def binance_book(symbol, limit=100):
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    d = _fetch(f'https://api.binance.com/api/v3/depth?symbol={pair}&limit={limit}')
    if not d: return None
    return {
        'bids': [(float(p), float(q)) for p, q in d.get('bids', [])],
        'asks': [(float(p), float(q)) for p, q in d.get('asks', [])],
    }


def binance_trades(symbol, limit=500):
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    d = _fetch(f'https://api.binance.com/api/v3/trades?symbol={pair}&limit={limit}')
    if not d: return None
    return [{'price': float(t['price']), 'qty': float(t['qty']),
             'is_buyer': not t['isBuyerMaker'], 'time': t['time']} for t in d]


def binance_liquidations(symbol):
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return None
    d = _fetch(f'https://fapi.binance.com/fapi/v1/forceOrders?symbol={pair}&limit=50')
    if not d: return None
    return [{'side': l.get('side',''), 'price': float(l.get('price',0)),
             'qty': float(l.get('origQty',0))} for l in d]


def bybit_book(symbol, limit=50):
    pair = SYMBOL_MAP.get(symbol, {}).get('bybit')
    if not pair: return None
    d = _fetch(f'https://api.bybit.com/v5/market/orderbook?category=linear&symbol={pair}&limit={limit}')
    if not d or 'result' not in d: return None
    r = d['result']
    return {
        'bids': [(float(p), float(q)) for p, q in r.get('b', [])],
        'asks': [(float(p), float(q)) for p, q in r.get('a', [])],
    }


def bybit_trades(symbol, limit=200):
    pair = SYMBOL_MAP.get(symbol, {}).get('bybit')
    if not pair: return None
    d = _fetch(f'https://api.bybit.com/v5/market/recent-trade?category=linear&symbol={pair}&limit={limit}')
    if not d or 'result' not in d: return None
    return [{'price': float(t['price']), 'qty': float(t['size']),
             'is_buyer': t['side'] == 'Buy'} for t in d['result'].get('list', [])]


def coinbase_book(symbol):
    pair = SYMBOL_MAP.get(symbol, {}).get('coinbase')
    if not pair: return None
    d = _fetch(f'https://api.exchange.coinbase.com/products/{pair}/book?level=2')
    if not d: return None
    return {
        'bids': [(float(p), float(q)) for p, q, _ in d.get('bids', [])[:50]],
        'asks': [(float(p), float(q)) for p, q, _ in d.get('asks', [])[:50]],
    }


def get_exchange_flow_score(symbol, direction):
    """
    CONTRARIAN exchange flow analysis.
    Heavy buying = bearish (retail FOMO, MMs will dump)
    Heavy selling = bullish (retail panic, MMs will pump)

    Returns score relative to direction: positive = supports our trade
    """
    if symbol not in SYMBOL_MAP:
        return {'score': 0, 'available': False, 'reason': 'not crypto'}

    all_bids = {}
    all_asks = {}
    all_trades = []
    exchanges = 0

    # Collect order books
    for fn in [binance_book, bybit_book, coinbase_book]:
        try:
            book = fn(symbol)
            if not book: continue
            exchanges += 1
            for p, q in book['bids']:
                all_bids[round(p, 2)] = all_bids.get(round(p, 2), 0) + q
            for p, q in book['asks']:
                all_asks[round(p, 2)] = all_asks.get(round(p, 2), 0) + q
        except:
            continue

    # Collect trades
    for fn in [binance_trades, bybit_trades]:
        try:
            trades = fn(symbol)
            if trades: all_trades.extend(trades)
        except:
            continue

    if not all_bids and not all_asks:
        return {'score': 0, 'available': False, 'reason': 'no data'}

    # Order book analysis
    bid_total = sum(all_bids.values())
    ask_total = sum(all_asks.values())
    total = bid_total + ask_total
    book_imbalance = (bid_total - ask_total) / total if total > 0 else 0

    # Find walls
    bid_walls = ask_walls = 0
    if all_bids:
        avg_bid = np.mean(list(all_bids.values()))
        bid_walls = sum(1 for q in all_bids.values() if q > avg_bid * 3)
    if all_asks:
        avg_ask = np.mean(list(all_asks.values()))
        ask_walls = sum(1 for q in all_asks.values() if q > avg_ask * 3)

    # Trade flow analysis
    buy_vol = sum(t['price'] * t['qty'] for t in all_trades if t['is_buyer'])
    sell_vol = sum(t['price'] * t['qty'] for t in all_trades if not t['is_buyer'])
    trade_total = buy_vol + sell_vol
    trade_imbalance = (buy_vol - sell_vol) / trade_total if trade_total > 0 else 0

    # Whale detection
    whale_count = 0
    if all_trades:
        sizes = [t['price'] * t['qty'] for t in all_trades]
        avg_size = np.mean(sizes) if sizes else 0
        whale_count = sum(1 for s in sizes if s > avg_size * 5)

    # Absorption detection
    absorption = None
    if len(all_trades) >= 20:
        recent = all_trades[-20:]
        prices = [t['price'] for t in recent]
        price_range = (max(prices) - min(prices)) / np.mean(prices) * 100 if prices else 0
        recent_imbalance = abs(trade_imbalance)
        if recent_imbalance > 0.3 and price_range < 0.05:
            dominant = 'BUY' if trade_imbalance > 0 else 'SELL'
            absorption = f'{dominant}_ABSORBED'

    # Sweep detection
    sweep = None
    if all_trades and len(all_trades) >= 100:
        prices = [t['price'] for t in all_trades]
        n = len(prices)
        p1 = np.mean(prices[:n//3])
        p2_min = min(prices[n//3:2*n//3])
        p2_max = max(prices[n//3:2*n//3])
        p3 = np.mean(prices[2*n//3:])
        if p2_min < p1 * 0.998 and p3 > p2_min * 1.001:
            sweep = 'STOP_HUNT_LOW'
        elif p2_max > p1 * 1.002 and p3 < p2_max * 0.999:
            sweep = 'STOP_HUNT_HIGH'

    # Liquidations
    long_liqs = short_liqs = 0
    cascade = None
    try:
        liqs = binance_liquidations(symbol) or []
        for l in liqs:
            vol = l['price'] * l['qty']
            if l['side'].upper() in ('SELL', 'SHORT'):
                long_liqs += vol
            else:
                short_liqs += vol
        total_liqs = long_liqs + short_liqs
        if total_liqs > 1000000:
            liq_ratio = (short_liqs - long_liqs) / total_liqs
            if liq_ratio > 0.3: cascade = 'SHORT_SQUEEZE'
            elif liq_ratio < -0.3: cascade = 'LONG_CASCADE'
    except:
        pass

    # === CONTRARIAN SCORING ===
    # Heavy buying = bearish (retail wrong), heavy selling = bullish
    contrarian_book = -book_imbalance * 0.3  # flip: buying = negative
    contrarian_trade = -trade_imbalance * 0.3  # flip: buying = negative

    # Absorption: if buying is absorbed (price not moving up despite buys) = very bearish
    absorption_score = 0
    if absorption == 'BUY_ABSORBED':
        absorption_score = -0.2  # bearish — buyers can't move price
    elif absorption == 'SELL_ABSORBED':
        absorption_score = 0.2  # bullish — sellers can't move price

    # Sweeps
    sweep_score = 0
    if sweep == 'STOP_HUNT_LOW':
        sweep_score = 0.2  # bullish — lows swept, going up
    elif sweep == 'STOP_HUNT_HIGH':
        sweep_score = -0.2  # bearish — highs swept, going down

    # Liquidation cascade
    liq_score = 0
    if cascade == 'SHORT_SQUEEZE':
        liq_score = 0.15  # bullish
    elif cascade == 'LONG_CASCADE':
        liq_score = -0.15  # bearish

    raw_score = contrarian_book + contrarian_trade + absorption_score + sweep_score + liq_score

    # Adjust for direction: positive = supports our trade
    if direction == 1:
        final_score = raw_score  # bullish raw = good for BUY
    else:
        final_score = -raw_score  # bearish raw = good for SELL

    final_score = max(-1.0, min(1.0, final_score))

    return {
        'score': round(final_score, 3),
        'available': True,
        'heatmap': {
            'imbalance': round(book_imbalance, 3),
            'bid_walls': bid_walls,
            'ask_walls': ask_walls,
            'exchanges': exchanges,
        },
        'flow': {
            'imbalance': round(trade_imbalance, 3),
            'whale_count': whale_count,
            'whales': [],
            'absorption': absorption,
        },
        'liquidations': {
            'long_liqs_usd': round(long_liqs),
            'short_liqs_usd': round(short_liqs),
            'cascade': cascade,
            'score': round(liq_score, 3),
        },
        'sweeps': {
            'detected': sweep is not None,
            'type': sweep,
            'score': round(sweep_score, 3),
        },
    }
