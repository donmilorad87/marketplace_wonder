"""
Bookmap-Style Order Flow Algorithm
=====================================
Replicates Bookmap heatmap analysis using exchange APIs.

Strategy:
1. Find large resting orders (walls) in the order book
2. Detect absorption (heavy selling but price holds = big buyer absorbing)
3. Enter when price breaks above/below absorption zone
4. SL right below/above the resting order (tight, known support/resistance)
5. High probability, favorable risk/reward

Uses: Binance, Bybit, Coinbase order books + recent trades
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


def _fetch(url, timeout=5):
    now = time.time()
    if url in _cache and now - _cache[url]['t'] < 3:
        return _cache[url]['d']
    try:
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
            _cache[url] = {'d': data, 't': now}
            return data
    except:
        return None


def _get_books(symbol):
    """Get combined order book from multiple exchanges"""
    bids = {}  # price -> total qty
    asks = {}
    exchanges = 0

    pair_b = SYMBOL_MAP.get(symbol, {}).get('binance')
    pair_by = SYMBOL_MAP.get(symbol, {}).get('bybit')
    pair_cb = SYMBOL_MAP.get(symbol, {}).get('coinbase')

    # Binance
    if pair_b:
        d = _fetch(f'https://api.binance.com/api/v3/depth?symbol={pair_b}&limit=100')
        if d:
            exchanges += 1
            for p, q in d.get('bids', []):
                pr = round(float(p), 2)
                bids[pr] = bids.get(pr, 0) + float(q)
            for p, q in d.get('asks', []):
                pr = round(float(p), 2)
                asks[pr] = asks.get(pr, 0) + float(q)

    # Bybit
    if pair_by:
        d = _fetch(f'https://api.bybit.com/v5/market/orderbook?category=linear&symbol={pair_by}&limit=50')
        if d and 'result' in d:
            exchanges += 1
            for p, q in d['result'].get('b', []):
                pr = round(float(p), 2)
                bids[pr] = bids.get(pr, 0) + float(q)
            for p, q in d['result'].get('a', []):
                pr = round(float(p), 2)
                asks[pr] = asks.get(pr, 0) + float(q)

    # Coinbase
    if pair_cb:
        d = _fetch(f'https://api.exchange.coinbase.com/products/{pair_cb}/book?level=2')
        if d:
            exchanges += 1
            for p, q, _ in d.get('bids', [])[:50]:
                pr = round(float(p), 2)
                bids[pr] = bids.get(pr, 0) + float(q)
            for p, q, _ in d.get('asks', [])[:50]:
                pr = round(float(p), 2)
                asks[pr] = asks.get(pr, 0) + float(q)

    return bids, asks, exchanges


def _get_trades(symbol, limit=500):
    """Get recent trades from Binance"""
    pair = SYMBOL_MAP.get(symbol, {}).get('binance')
    if not pair: return []
    d = _fetch(f'https://api.binance.com/api/v3/trades?symbol={pair}&limit={limit}')
    if not d: return []
    return [{'price': float(t['price']), 'qty': float(t['qty']),
             'is_buyer': not t['isBuyerMaker'], 'time': t['time']} for t in d]


def find_resting_orders(symbol):
    """
    Find large resting orders (walls) in the order book.
    These are the "red horizontal lines" in Bookmap — big buyers/sellers.

    Returns:
        bid_walls: [(price, qty, strength)] — big buyers (support)
        ask_walls: [(price, qty, strength)] — big sellers (resistance)
        current_price: float
    """
    bids, asks, exchanges = _get_books(symbol)
    if not bids and not asks:
        return [], [], 0, 0

    # Current price = highest bid
    current_price = max(bids.keys()) if bids else 0

    # Find walls: orders > 5x the average level
    bid_walls = []
    if bids:
        avg_bid = np.mean(list(bids.values()))
        for price, qty in sorted(bids.items(), reverse=True):
            if qty > avg_bid * 5:
                strength = qty / avg_bid  # how many x above average
                bid_walls.append({
                    'price': price,
                    'qty': round(qty, 4),
                    'strength': round(strength, 1),
                    'dist_pct': round((current_price - price) / current_price * 100, 3),
                })

    ask_walls = []
    if asks:
        avg_ask = np.mean(list(asks.values()))
        for price, qty in sorted(asks.items()):
            if qty > avg_ask * 5:
                strength = qty / avg_ask
                ask_walls.append({
                    'price': price,
                    'qty': round(qty, 4),
                    'strength': round(strength, 1),
                    'dist_pct': round((price - current_price) / current_price * 100, 3),
                })

    # Sort by strength (biggest first)
    bid_walls.sort(key=lambda w: -w['strength'])
    ask_walls.sort(key=lambda w: -w['strength'])

    return bid_walls[:5], ask_walls[:5], current_price, exchanges


def detect_absorption(symbol):
    """
    Detect absorption: heavy selling volume but price NOT dropping.
    This means a big buyer is sitting at that level, absorbing all sells.

    In Bookmap: "red bubble" = absorption zone.

    Returns:
        absorbed: bool — is absorption happening?
        absorption_type: 'BUY_ABSORPTION' (big buyer holding) or 'SELL_ABSORPTION' (big seller capping)
        absorption_zone: (low_price, high_price) — the zone where absorption is happening
        strength: float 0-1 — how strong the absorption is
    """
    trades = _get_trades(symbol, limit=500)
    if len(trades) < 100:
        return {
            'detected': False,
            'type': None,
            'zone': (0, 0),
            'strength': 0,
            'details': 'not enough trades',
        }

    prices = np.array([t['price'] for t in trades])
    qtys = np.array([t['qty'] for t in trades])
    is_buyer = np.array([t['is_buyer'] for t in trades])

    # Split into recent (last 100) and older (before that)
    recent_prices = prices[-100:]
    recent_qtys = qtys[-100:]
    recent_buyer = is_buyer[-100:]

    # Price range of recent trades
    price_range = np.max(recent_prices) - np.min(recent_prices)
    avg_price = np.mean(recent_prices)
    range_pct = price_range / avg_price * 100

    # Volume analysis
    buy_volume = np.sum(recent_qtys[recent_buyer])
    sell_volume = np.sum(recent_qtys[~recent_buyer])
    total_volume = buy_volume + sell_volume

    if total_volume == 0:
        return {'detected': False, 'type': None, 'zone': (0, 0), 'strength': 0, 'details': 'no volume'}

    buy_pct = buy_volume / total_volume
    sell_pct = sell_volume / total_volume
    imbalance = abs(buy_pct - sell_pct)

    # ABSORPTION DETECTION:
    # High volume imbalance (one side dominates) BUT price barely moves
    # = someone is absorbing the flow
    absorption = {
        'detected': False,
        'type': None,
        'zone': (round(np.min(recent_prices), 2), round(np.max(recent_prices), 2)),
        'strength': 0,
        'details': '',
    }

    if imbalance > 0.25 and range_pct < 0.15:
        # Heavy one-sided flow but price not moving = ABSORPTION
        absorption['detected'] = True
        absorption['strength'] = round(min(imbalance / 0.5, 1.0), 2)

        if sell_pct > buy_pct:
            # Heavy selling but price holds = BIG BUYER absorbing sells
            absorption['type'] = 'BUY_ABSORPTION'
            absorption['details'] = f'Heavy selling ({sell_pct:.0%}) but price holds ({range_pct:.3f}% range) = big buyer absorbing'
        else:
            # Heavy buying but price capped = BIG SELLER absorbing buys
            absorption['type'] = 'SELL_ABSORPTION'
            absorption['details'] = f'Heavy buying ({buy_pct:.0%}) but price capped ({range_pct:.3f}% range) = big seller absorbing'

    elif imbalance > 0.15 and range_pct < 0.1:
        # Milder absorption
        absorption['detected'] = True
        absorption['strength'] = round(min(imbalance / 0.5, 0.5), 2)
        if sell_pct > buy_pct:
            absorption['type'] = 'MILD_BUY_ABSORPTION'
            absorption['details'] = f'Moderate selling ({sell_pct:.0%}), tight range ({range_pct:.3f}%)'
        else:
            absorption['type'] = 'MILD_SELL_ABSORPTION'
            absorption['details'] = f'Moderate buying ({buy_pct:.0%}), tight range ({range_pct:.3f}%)'

    return absorption


def bookmap_signal(symbol):
    """
    Full Bookmap-style analysis:
    1. Find resting orders (walls)
    2. Detect absorption
    3. Generate trade signal with entry, SL, and R:R

    Strategy from the video:
    - Find big buyer (red horizontal line = bid wall)
    - See absorption (red bubble = selling absorbed)
    - GO LONG when price breaks above absorption zone top
    - SL below the resting order (the wall)
    - Favorable R:R because you know where support is

    Returns: dict with signal, entry, sl, walls, absorption, r:r
    """
    result = {
        'signal': 0,        # 1=BUY, -1=SELL, 0=NO_SIGNAL
        'direction': None,
        'confidence': 0,
        'entry_zone': 0,
        'sl_price': 0,
        'sl_distance_pct': 0,
        'rr_ratio': 0,      # reward:risk ratio
        'bid_walls': [],
        'ask_walls': [],
        'absorption': None,
        'current_price': 0,
        'exchanges': 0,
        'reason': '',
    }

    if symbol not in SYMBOL_MAP:
        result['reason'] = 'not a crypto instrument'
        return result

    # Step 1: Find resting orders
    bid_walls, ask_walls, current_price, exchanges = find_resting_orders(symbol)
    result['bid_walls'] = bid_walls
    result['ask_walls'] = ask_walls
    result['current_price'] = current_price
    result['exchanges'] = exchanges

    if not bid_walls and not ask_walls:
        result['reason'] = 'no significant walls found'
        return result

    # Step 2: Detect absorption
    absorption = detect_absorption(symbol)
    result['absorption'] = absorption

    # Step 3: Generate signal based on Bookmap logic

    # === BUY SIGNAL: Big buyer absorbing + price breaking up ===
    if absorption['detected'] and absorption['type'] in ('BUY_ABSORPTION', 'MILD_BUY_ABSORPTION'):
        # Big buyer is absorbing sells — go LONG
        zone_top = absorption['zone'][1]
        zone_bottom = absorption['zone'][0]

        # Check if price is at or breaking above absorption zone
        if current_price >= zone_top * 0.999:  # within 0.1% of zone top
            result['signal'] = 1
            result['direction'] = 'BUY'
            result['entry_zone'] = zone_top

            # SL below the nearest bid wall (the big buyer)
            if bid_walls:
                nearest_wall = bid_walls[0]  # strongest wall
                result['sl_price'] = nearest_wall['price'] * 0.999  # just below the wall
                sl_dist = current_price - result['sl_price']
                result['sl_distance_pct'] = round(sl_dist / current_price * 100, 3)

                # R:R calculation (assume 2x the distance to wall as target)
                tp_dist = sl_dist * 2  # 2:1 reward:risk
                result['rr_ratio'] = 2.0
            else:
                result['sl_price'] = zone_bottom * 0.999
                sl_dist = current_price - result['sl_price']
                result['sl_distance_pct'] = round(sl_dist / current_price * 100, 3)
                result['rr_ratio'] = 2.0

            # Confidence based on absorption strength + wall strength
            conf = absorption['strength'] * 0.6
            if bid_walls:
                conf += min(bid_walls[0]['strength'] / 20, 0.4)  # wall strength
            result['confidence'] = round(min(conf, 1.0), 2)
            result['reason'] = f"BUY: absorption at {zone_bottom:.2f}-{zone_top:.2f}, buyer wall at {bid_walls[0]['price']:.2f} ({bid_walls[0]['strength']}x)" if bid_walls else f"BUY: absorption detected"

    # === SELL SIGNAL: Big seller absorbing + price breaking down ===
    elif absorption['detected'] and absorption['type'] in ('SELL_ABSORPTION', 'MILD_SELL_ABSORPTION'):
        zone_top = absorption['zone'][1]
        zone_bottom = absorption['zone'][0]

        if current_price <= zone_bottom * 1.001:
            result['signal'] = -1
            result['direction'] = 'SELL'
            result['entry_zone'] = zone_bottom

            if ask_walls:
                nearest_wall = ask_walls[0]
                result['sl_price'] = nearest_wall['price'] * 1.001
                sl_dist = result['sl_price'] - current_price
                result['sl_distance_pct'] = round(sl_dist / current_price * 100, 3)
                result['rr_ratio'] = 2.0
            else:
                result['sl_price'] = zone_top * 1.001
                sl_dist = result['sl_price'] - current_price
                result['sl_distance_pct'] = round(sl_dist / current_price * 100, 3)
                result['rr_ratio'] = 2.0

            conf = absorption['strength'] * 0.6
            if ask_walls:
                conf += min(ask_walls[0]['strength'] / 20, 0.4)
            result['confidence'] = round(min(conf, 1.0), 2)
            result['reason'] = f"SELL: absorption at {zone_bottom:.2f}-{zone_top:.2f}, seller wall at {ask_walls[0]['price']:.2f} ({ask_walls[0]['strength']}x)" if ask_walls else f"SELL: absorption detected"

    # === NO ABSORPTION but strong walls = potential setup forming ===
    elif not absorption['detected']:
        if bid_walls and bid_walls[0]['strength'] > 10 and bid_walls[0]['dist_pct'] < 0.5:
            result['reason'] = f"WATCH: big buyer at {bid_walls[0]['price']:.2f} ({bid_walls[0]['strength']}x avg) — waiting for absorption"
        elif ask_walls and ask_walls[0]['strength'] > 10 and ask_walls[0]['dist_pct'] < 0.5:
            result['reason'] = f"WATCH: big seller at {ask_walls[0]['price']:.2f} ({ask_walls[0]['strength']}x avg) — waiting for absorption"
        else:
            result['reason'] = 'no absorption detected, walls too far'

    return result
