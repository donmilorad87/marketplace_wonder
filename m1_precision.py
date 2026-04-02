"""
M1 Precision Timing + Order Book Depth
========================================
Two modules:
1. M1 micro-signals: tick momentum, micro S/R, volume spikes, candle patterns
2. Order book depth: buy/sell pressure, volume imbalance, large orders

Used by Ralph for fine-grained entry timing AFTER direction is decided.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import MetaTrader5 as mt5


# ============================================================
# M1 MICRO SIGNALS
# ============================================================

def get_m1_timing(symbol, direction, n_bars=100):
    """
    Analyze M1 bars for precise entry timing.
    direction: 1=BUY, -1=SELL (already decided by main algos)

    Returns: dict with score (-1 to +1), signals, and recommendation
    Score > 0 = good time to enter in this direction
    Score < 0 = wait, timing is bad
    """
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, n_bars)
    if rates is None or len(rates) < 50:
        return {'score': 0, 'signals': {}, 'recommendation': 'NO_DATA'}

    df = pd.DataFrame(rates)
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    volume = df['tick_volume'].values

    signals = {}
    score = 0

    # 1. MICRO MOMENTUM (last 5 M1 bars direction)
    last5_dir = close[-1] - close[-5] if len(close) >= 5 else 0
    micro_mom = 1 if last5_dir > 0 else (-1 if last5_dir < 0 else 0)
    if micro_mom == direction:
        signals['micro_momentum'] = 'AGREE'
        score += 0.2
    elif micro_mom == -direction:
        signals['micro_momentum'] = 'OPPOSE'
        score -= 0.2
    else:
        signals['micro_momentum'] = 'FLAT'

    # 2. VOLUME SPIKE (current bar vs average — high volume = conviction)
    avg_vol = np.mean(volume[-20:]) if len(volume) >= 20 else 1
    current_vol = volume[-1]
    vol_ratio = current_vol / max(avg_vol, 1)

    if vol_ratio > 2.0:
        # High volume — check if it's in our direction
        bar_dir = 1 if close[-1] > close[-2] else -1
        if bar_dir == direction:
            signals['volume_spike'] = f'STRONG ({vol_ratio:.1f}x)'
            score += 0.25
        else:
            signals['volume_spike'] = f'AGAINST ({vol_ratio:.1f}x)'
            score -= 0.25
    elif vol_ratio > 1.5:
        signals['volume_spike'] = f'MODERATE ({vol_ratio:.1f}x)'
        score += 0.1
    else:
        signals['volume_spike'] = f'LOW ({vol_ratio:.1f}x)'

    # 3. MICRO SUPPORT/RESISTANCE (recent M1 high/low clusters)
    recent_highs = high[-20:]
    recent_lows = low[-20:]
    current_price = close[-1]

    # Find nearest support (recent lows cluster)
    support = np.percentile(recent_lows, 10)
    resistance = np.percentile(recent_highs, 90)

    dist_to_support = (current_price - support) / current_price * 100
    dist_to_resistance = (resistance - current_price) / current_price * 100

    if direction == 1:  # BUY
        if dist_to_support < 0.05:  # very close to support — good entry
            signals['micro_sr'] = f'NEAR_SUPPORT ({dist_to_support:.3f}%)'
            score += 0.2
        elif dist_to_resistance < 0.02:  # near resistance — bad entry for buy
            signals['micro_sr'] = f'NEAR_RESISTANCE ({dist_to_resistance:.3f}%)'
            score -= 0.15
        else:
            signals['micro_sr'] = 'MID_RANGE'
    else:  # SELL
        if dist_to_resistance < 0.05:  # near resistance — good entry for sell
            signals['micro_sr'] = f'NEAR_RESISTANCE ({dist_to_resistance:.3f}%)'
            score += 0.2
        elif dist_to_support < 0.02:  # near support — bad entry for sell
            signals['micro_sr'] = f'NEAR_SUPPORT ({dist_to_support:.3f}%)'
            score -= 0.15
        else:
            signals['micro_sr'] = 'MID_RANGE'

    # 4. CANDLE PATTERN (last 3 M1 candles)
    if len(close) >= 3:
        body1 = close[-3] - df['open'].values[-3]
        body2 = close[-2] - df['open'].values[-2]
        body3 = close[-1] - df['open'].values[-1]

        # Three soldiers / three crows
        if direction == 1 and body1 > 0 and body2 > 0 and body3 > 0:
            signals['candle_pattern'] = 'THREE_SOLDIERS'
            score += 0.15
        elif direction == -1 and body1 < 0 and body2 < 0 and body3 < 0:
            signals['candle_pattern'] = 'THREE_CROWS'
            score += 0.15
        # Reversal pattern against our direction
        elif direction == 1 and body1 < 0 and body2 < 0 and body3 > 0:
            signals['candle_pattern'] = 'BULLISH_REVERSAL'
            score += 0.1
        elif direction == -1 and body1 > 0 and body2 > 0 and body3 < 0:
            signals['candle_pattern'] = 'BEARISH_REVERSAL'
            score += 0.1
        else:
            signals['candle_pattern'] = 'MIXED'

    # 5. RSI MICRO (7-period on M1)
    if len(close) >= 14:
        delta = np.diff(close[-15:])
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-7:])
        avg_loss = np.mean(loss[-7:])
        if avg_loss > 0:
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))
        else:
            rsi = 100

        if direction == 1 and rsi < 30:
            signals['micro_rsi'] = f'OVERSOLD ({rsi:.0f})'
            score += 0.15
        elif direction == -1 and rsi > 70:
            signals['micro_rsi'] = f'OVERBOUGHT ({rsi:.0f})'
            score += 0.15
        elif direction == 1 and rsi > 80:
            signals['micro_rsi'] = f'OVERBOUGHT ({rsi:.0f}) — bad for buy'
            score -= 0.15
        elif direction == -1 and rsi < 20:
            signals['micro_rsi'] = f'OVERSOLD ({rsi:.0f}) — bad for sell'
            score -= 0.15
        else:
            signals['micro_rsi'] = f'NEUTRAL ({rsi:.0f})'

    # 6. TICK ACCELERATION (are ticks speeding up in our direction?)
    if len(close) >= 10:
        moves = np.diff(close[-10:])
        recent_moves = moves[-3:]  # last 3 bars
        older_moves = moves[:3]    # 3 bars before

        recent_avg = np.mean(recent_moves)
        older_avg = np.mean(older_moves)

        if direction == 1 and recent_avg > older_avg and recent_avg > 0:
            signals['tick_accel'] = 'ACCELERATING_UP'
            score += 0.1
        elif direction == -1 and recent_avg < older_avg and recent_avg < 0:
            signals['tick_accel'] = 'ACCELERATING_DOWN'
            score += 0.1
        elif direction == 1 and recent_avg < 0:
            signals['tick_accel'] = 'DECELERATING'
            score -= 0.1
        elif direction == -1 and recent_avg > 0:
            signals['tick_accel'] = 'DECELERATING'
            score -= 0.1
        else:
            signals['tick_accel'] = 'STEADY'

    # 7. BID-ASK SPREAD (wide spread = bad liquidity, bad time to enter)
    tick = mt5.symbol_info_tick(symbol)
    if tick and tick.bid > 0:
        spread = tick.ask - tick.bid
        spread_pct = spread / tick.bid * 100
        avg_price = (tick.bid + tick.ask) / 2

        if spread_pct > 0.05:  # very wide
            signals['spread'] = f'WIDE ({spread_pct:.3f}%)'
            score -= 0.15
        elif spread_pct > 0.02:
            signals['spread'] = f'NORMAL ({spread_pct:.3f}%)'
        else:
            signals['spread'] = f'TIGHT ({spread_pct:.3f}%)'
            score += 0.05

    # 8. EMA CROSSOVER (5/13 EMA on M1)
    if len(close) >= 20:
        ema5 = pd.Series(close).ewm(span=5).mean().values
        ema13 = pd.Series(close).ewm(span=13).mean().values

        cross_now = ema5[-1] - ema13[-1]
        cross_prev = ema5[-2] - ema13[-2]

        if direction == 1 and cross_prev < 0 and cross_now > 0:
            signals['ema_cross'] = 'BULLISH_CROSS'
            score += 0.2
        elif direction == -1 and cross_prev > 0 and cross_now < 0:
            signals['ema_cross'] = 'BEARISH_CROSS'
            score += 0.2
        elif direction == 1 and cross_now > 0:
            signals['ema_cross'] = 'ABOVE (bullish)'
            score += 0.05
        elif direction == -1 and cross_now < 0:
            signals['ema_cross'] = 'BELOW (bearish)'
            score += 0.05
        elif direction == 1 and cross_now < 0:
            signals['ema_cross'] = 'BELOW — wrong side'
            score -= 0.1
        elif direction == -1 and cross_now > 0:
            signals['ema_cross'] = 'ABOVE — wrong side'
            score -= 0.1

    # 9. ENGULFING PATTERN (strong reversal signal)
    if len(close) >= 2:
        open_vals = df['open'].values
        prev_body = close[-2] - open_vals[-2]
        curr_body = close[-1] - open_vals[-1]

        if direction == 1 and prev_body < 0 and curr_body > 0 and abs(curr_body) > abs(prev_body):
            signals['engulfing'] = 'BULLISH_ENGULFING'
            score += 0.2
        elif direction == -1 and prev_body > 0 and curr_body < 0 and abs(curr_body) > abs(prev_body):
            signals['engulfing'] = 'BEARISH_ENGULFING'
            score += 0.2
        else:
            signals['engulfing'] = 'NONE'

    # 10. WICK REJECTION (long wicks = price rejected that level)
    if len(close) >= 1:
        open_val = df['open'].values[-1]
        body = abs(close[-1] - open_val)
        upper_wick = high[-1] - max(close[-1], open_val)
        lower_wick = min(close[-1], open_val) - low[-1]
        total_range = high[-1] - low[-1]

        if total_range > 0:
            if direction == 1 and lower_wick > body * 2:
                signals['wick_reject'] = 'LOWER_WICK (support holding)'
                score += 0.15
            elif direction == -1 and upper_wick > body * 2:
                signals['wick_reject'] = 'UPPER_WICK (resistance holding)'
                score += 0.15
            elif direction == 1 and upper_wick > body * 2:
                signals['wick_reject'] = 'UPPER_WICK — sellers active'
                score -= 0.1
            elif direction == -1 and lower_wick > body * 2:
                signals['wick_reject'] = 'LOWER_WICK — buyers active'
                score -= 0.1

    # 11. CONSECUTIVE BARS (streak in our direction)
    if len(close) >= 10:
        streak = 0
        for i in range(-1, -10, -1):
            bar_dir = 1 if close[i] > close[i-1] else -1
            if bar_dir == direction:
                streak += 1
            else:
                break

        if streak >= 5:
            signals['streak'] = f'{streak} bars — OVEREXTENDED'
            score -= 0.15  # too many in a row, likely to reverse
        elif streak >= 3:
            signals['streak'] = f'{streak} bars — STRONG'
            score += 0.1
        elif streak >= 1:
            signals['streak'] = f'{streak} bars'
        else:
            signals['streak'] = '0 — against us'
            score -= 0.05

    # 12. BOLLINGER SQUEEZE (M1 BB width — low = about to move)
    if len(close) >= 20:
        sma20 = np.mean(close[-20:])
        std20 = np.std(close[-20:])
        bb_width = (std20 * 2) / sma20 * 100 if sma20 > 0 else 0

        if bb_width < 0.05:
            signals['bb_squeeze'] = f'SQUEEZE ({bb_width:.3f}%) — breakout imminent'
            score += 0.1
        elif bb_width > 0.3:
            signals['bb_squeeze'] = f'WIDE ({bb_width:.3f}%) — volatile'
        else:
            signals['bb_squeeze'] = f'NORMAL ({bb_width:.3f}%)'

    # 13. VWAP MICRO (is price above or below M1 VWAP?)
    if len(close) >= 20 and len(volume) >= 20:
        typical = (high[-20:] + low[-20:] + close[-20:]) / 3
        cum_vol = np.cumsum(volume[-20:])
        cum_tp_vol = np.cumsum(typical * volume[-20:])
        vwap = cum_tp_vol[-1] / cum_vol[-1] if cum_vol[-1] > 0 else close[-1]
        vwap_dist = (close[-1] - vwap) / vwap * 100

        if direction == 1 and vwap_dist > 0:
            signals['micro_vwap'] = f'ABOVE_VWAP (+{vwap_dist:.3f}%)'
            score += 0.05
        elif direction == -1 and vwap_dist < 0:
            signals['micro_vwap'] = f'BELOW_VWAP ({vwap_dist:.3f}%)'
            score += 0.05
        elif direction == 1 and vwap_dist < -0.02:
            signals['micro_vwap'] = f'BELOW_VWAP ({vwap_dist:.3f}%) — discount'
            score += 0.1  # buying below VWAP = good entry
        elif direction == -1 and vwap_dist > 0.02:
            signals['micro_vwap'] = f'ABOVE_VWAP (+{vwap_dist:.3f}%) — premium'
            score += 0.1  # selling above VWAP = good entry
        else:
            signals['micro_vwap'] = f'AT_VWAP ({vwap_dist:+.3f}%)'

    # 14. MACD MICRO (3/7/3 on M1 — fast MACD for micro momentum shifts)
    if len(close) >= 15:
        ema3 = pd.Series(close).ewm(span=3).mean().values
        ema7 = pd.Series(close).ewm(span=7).mean().values
        macd_line = ema3 - ema7
        macd_signal = pd.Series(macd_line).ewm(span=3).mean().values
        macd_hist = macd_line[-1] - macd_signal[-1]
        macd_hist_prev = macd_line[-2] - macd_signal[-2]

        if direction == 1 and macd_hist > 0 and macd_hist > macd_hist_prev:
            signals['micro_macd'] = f'BULLISH_RISING ({macd_hist:.4f})'
            score += 0.15
        elif direction == -1 and macd_hist < 0 and macd_hist < macd_hist_prev:
            signals['micro_macd'] = f'BEARISH_FALLING ({macd_hist:.4f})'
            score += 0.15
        elif direction == 1 and macd_hist_prev < 0 and macd_hist > 0:
            signals['micro_macd'] = 'BULLISH_CROSS'
            score += 0.2
        elif direction == -1 and macd_hist_prev > 0 and macd_hist < 0:
            signals['micro_macd'] = 'BEARISH_CROSS'
            score += 0.2
        elif direction == 1 and macd_hist < 0:
            signals['micro_macd'] = f'BEARISH ({macd_hist:.4f}) — wrong side'
            score -= 0.1
        elif direction == -1 and macd_hist > 0:
            signals['micro_macd'] = f'BULLISH ({macd_hist:.4f}) — wrong side'
            score -= 0.1
        else:
            signals['micro_macd'] = f'FLAT ({macd_hist:.4f})'

    # 15. STOCHASTIC MICRO (5/3/3 on M1)
    if len(close) >= 10:
        lowest_low = pd.Series(low).rolling(5).min().values
        highest_high = pd.Series(high).rolling(5).max().values
        if highest_high[-1] != lowest_low[-1]:
            stoch_k = ((close[-1] - lowest_low[-1]) / (highest_high[-1] - lowest_low[-1])) * 100
        else:
            stoch_k = 50

        if direction == 1 and stoch_k < 20:
            signals['micro_stoch'] = f'OVERSOLD ({stoch_k:.0f})'
            score += 0.15
        elif direction == -1 and stoch_k > 80:
            signals['micro_stoch'] = f'OVERBOUGHT ({stoch_k:.0f})'
            score += 0.15
        elif direction == 1 and stoch_k > 85:
            signals['micro_stoch'] = f'OVERBOUGHT ({stoch_k:.0f}) — bad for buy'
            score -= 0.1
        elif direction == -1 and stoch_k < 15:
            signals['micro_stoch'] = f'OVERSOLD ({stoch_k:.0f}) — bad for sell'
            score -= 0.1
        else:
            signals['micro_stoch'] = f'NEUTRAL ({stoch_k:.0f})'

    # 16. PRICE VELOCITY (speed of price change — fast move = strong conviction)
    if len(close) >= 5:
        # Price change per bar over last 5 bars vs last 20 bars
        vel_5 = abs(close[-1] - close[-5]) / 5
        vel_20 = abs(close[-1] - close[-min(20, len(close))]) / min(20, len(close)) if len(close) >= 20 else vel_5

        if vel_20 > 0:
            vel_ratio = vel_5 / vel_20
        else:
            vel_ratio = 1.0

        # Check if velocity is in our direction
        vel_dir = 1 if close[-1] > close[-5] else -1
        if vel_ratio > 2.0 and vel_dir == direction:
            signals['price_velocity'] = f'FAST_IN_DIR ({vel_ratio:.1f}x)'
            score += 0.15
        elif vel_ratio > 2.0 and vel_dir != direction:
            signals['price_velocity'] = f'FAST_AGAINST ({vel_ratio:.1f}x)'
            score -= 0.15
        elif vel_ratio < 0.5:
            signals['price_velocity'] = f'SLOWING ({vel_ratio:.1f}x)'
        else:
            signals['price_velocity'] = f'NORMAL ({vel_ratio:.1f}x)'

    # 17. DELTA VOLUME (buy vs sell volume per bar using open/close direction)
    if len(close) >= 10 and len(volume) >= 10:
        buy_vol = 0
        sell_vol = 0
        open_vals = df['open'].values
        for i in range(-10, 0):
            if close[i] >= open_vals[i]:
                buy_vol += volume[i]
            else:
                sell_vol += volume[i]

        total_delta_vol = buy_vol + sell_vol
        if total_delta_vol > 0:
            delta = (buy_vol - sell_vol) / total_delta_vol
            if direction == 1 and delta > 0.3:
                signals['delta_volume'] = f'BUY_DOMINANT ({delta:+.2f})'
                score += 0.1
            elif direction == -1 and delta < -0.3:
                signals['delta_volume'] = f'SELL_DOMINANT ({delta:+.2f})'
                score += 0.1
            elif direction == 1 and delta < -0.3:
                signals['delta_volume'] = f'SELL_DOMINANT ({delta:+.2f}) — against'
                score -= 0.1
            elif direction == -1 and delta > 0.3:
                signals['delta_volume'] = f'BUY_DOMINANT ({delta:+.2f}) — against'
                score -= 0.1
            else:
                signals['delta_volume'] = f'BALANCED ({delta:+.2f})'

    # 18. PIVOT POINTS (classic floor pivots from M1 data)
    if len(close) >= 60:
        # Use last 60 M1 bars (~1 hour) for pivot calculation
        pivot_high = np.max(high[-60:])
        pivot_low = np.min(low[-60:])
        pivot_close = close[-1]
        pivot = (pivot_high + pivot_low + pivot_close) / 3
        r1 = 2 * pivot - pivot_low
        s1 = 2 * pivot - pivot_high

        dist_to_pivot = (close[-1] - pivot) / pivot * 100

        if direction == 1 and close[-1] > pivot and close[-1] < r1:
            signals['pivot'] = f'ABOVE_PIVOT -> R1 ({dist_to_pivot:+.3f}%)'
            score += 0.05
        elif direction == -1 and close[-1] < pivot and close[-1] > s1:
            signals['pivot'] = f'BELOW_PIVOT -> S1 ({dist_to_pivot:+.3f}%)'
            score += 0.05
        elif direction == 1 and close[-1] < s1:
            signals['pivot'] = f'BELOW_S1 ({dist_to_pivot:+.3f}%) — deep discount'
            score += 0.1
        elif direction == -1 and close[-1] > r1:
            signals['pivot'] = f'ABOVE_R1 ({dist_to_pivot:+.3f}%) — overextended'
            score += 0.1
        else:
            signals['pivot'] = f'AT_PIVOT ({dist_to_pivot:+.3f}%)'

    # Clamp score
    score = max(-1.0, min(1.0, score))

    if score > 0.3:
        rec = 'ENTER_NOW'
    elif score > 0:
        rec = 'OK_TO_ENTER'
    elif score > -0.2:
        rec = 'WAIT'
    else:
        rec = 'DO_NOT_ENTER'

    return {
        'score': round(score, 3),
        'signals': signals,
        'recommendation': rec,
        'vol_ratio': round(vol_ratio, 1),
    }


# ============================================================
# ORDER BOOK DEPTH (Level 2)
# ============================================================

def get_order_book_pressure(symbol):
    """
    Read Level 2 order book and calculate buy/sell pressure.

    Returns: dict with pressure score, bid/ask volumes, imbalance
    Score > 0 = more buying pressure (bullish)
    Score < 0 = more selling pressure (bearish)
    """
    result = {
        'score': 0,
        'bid_volume': 0,
        'ask_volume': 0,
        'imbalance': 0,
        'large_orders': [],
        'available': False,
    }

    try:
        if not mt5.market_book_add(symbol):
            return result

        book = mt5.market_book_get(symbol)
        if not book or len(book) == 0:
            mt5.market_book_release(symbol)
            return result

        result['available'] = True

        bid_vol = 0
        ask_vol = 0
        bid_levels = []
        ask_levels = []

        for entry in book:
            if entry.type == 1:  # bid
                bid_vol += entry.volume
                bid_levels.append({'price': entry.price, 'vol': entry.volume})
            else:  # ask
                ask_vol += entry.volume
                ask_levels.append({'price': entry.price, 'vol': entry.volume})

        result['bid_volume'] = bid_vol
        result['ask_volume'] = ask_vol

        # Imbalance: positive = more bids (buyers), negative = more asks (sellers)
        total = bid_vol + ask_vol
        if total > 0:
            result['imbalance'] = (bid_vol - ask_vol) / total  # -1 to +1

        # Score from imbalance
        result['score'] = result['imbalance'] * 0.5  # scale to -0.5 to +0.5

        # Detect large orders (>3x average level volume)
        all_vols = [e.volume for e in book if e.volume > 0]
        if all_vols:
            avg_vol = np.mean(all_vols)
            for entry in book:
                if entry.volume > avg_vol * 3:
                    side = 'BID' if entry.type == 1 else 'ASK'
                    result['large_orders'].append({
                        'side': side,
                        'price': entry.price,
                        'volume': entry.volume,
                        'ratio': round(entry.volume / avg_vol, 1),
                    })

            # Large orders affect score
            for lo in result['large_orders']:
                if lo['side'] == 'BID':
                    result['score'] += 0.1  # big buyer = bullish
                else:
                    result['score'] -= 0.1  # big seller = bearish

        result['score'] = max(-1.0, min(1.0, result['score']))

        mt5.market_book_release(symbol)

    except Exception as e:
        try:
            mt5.market_book_release(symbol)
        except:
            pass

    return result


def get_combined_micro_score(symbol, direction):
    """
    Combine M1 timing + MT5 order book + exchange flow into a single micro-score.
    Used by Ralph to decide if NOW is a good moment to enter.

    Returns: dict with combined score, all details
    """
    m1 = get_m1_timing(symbol, direction)
    book = get_order_book_pressure(symbol)

    # Get exchange flow data (Binance, Bybit, Coinbase, OKX)
    exchange = {'score': 0, 'available': False}
    try:
        from exchange_flow import get_exchange_flow_score
        exchange = get_exchange_flow_score(symbol, direction)
    except:
        pass

    # Combine: weights depend on what's available
    # M1 timing = always available
    # MT5 order book = sometimes available
    # Exchange flow = available for crypto only
    if exchange['available'] and book['available']:
        # All three: 40% M1, 25% exchange, 20% MT5 book
        book_agrees = (book['score'] > 0 and direction == 1) or (book['score'] < 0 and direction == -1)
        book_comp = abs(book['score']) if book_agrees else -abs(book['score'])
        combined = m1['score'] * 0.40 + exchange['score'] * 0.35 + book_comp * 0.25
    elif exchange['available']:
        # M1 + exchange: 50% M1, 50% exchange
        combined = m1['score'] * 0.50 + exchange['score'] * 0.50
    elif book['available']:
        # M1 + MT5 book: 60% M1, 40% book
        book_agrees = (book['score'] > 0 and direction == 1) or (book['score'] < 0 and direction == -1)
        book_comp = abs(book['score']) if book_agrees else -abs(book['score'])
        combined = m1['score'] * 0.60 + book_comp * 0.40
    else:
        # M1 only
        combined = m1['score']

    combined = max(-1.0, min(1.0, combined))

    if combined > 0.3:
        rec = 'ENTER_NOW'
    elif combined > 0:
        rec = 'OK_TO_ENTER'
    elif combined > -0.2:
        rec = 'WAIT'
    else:
        rec = 'DO_NOT_ENTER'

    return {
        'combined_score': round(combined, 3),
        'recommendation': rec,
        'm1': m1,
        'order_book': book,
        'exchange_flow': exchange,
    }
