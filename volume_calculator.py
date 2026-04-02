"""
Volume Calculator — Dynamic Volume from Predicted Move
========================================================
Given a daily EUR target and a predicted price move for a symbol,
calculates the exact lot volume so the predicted move = target profit.

Core formula: volume = target_eur / (predicted_move_in_ticks * tick_value_eur)

MT5's trade_tick_value gives exact EUR per tick at 1 lot — no manual conversion needed.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import MetaTrader5 as mt5


def calculate_volume(symbol, target_eur, predicted_move_price):
    """
    Calculate exact lot volume so that predicted_move = target_eur profit.

    Args:
        symbol: e.g. 'BTCUSD'
        target_eur: e.g. 5.0 (1% of EUR 500)
        predicted_move_price: e.g. 200.0 ($200 BTC move)

    Returns:
        dict with volume, profit_per_lot, margin_needed, viable, etc.
    """
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)

    if not info or not tick or tick.bid == 0 or predicted_move_price <= 0:
        return {'volume': 0, 'viable': False, 'reason': 'no data'}

    # MT5 gives us exact tick value in account currency (EUR)
    tick_value = info.trade_tick_value   # EUR per 1 tick at 1.0 lot
    tick_size = info.trade_tick_size     # price change = 1 tick

    if tick_value <= 0 or tick_size <= 0:
        return {'volume': 0, 'viable': False, 'reason': 'invalid tick info'}

    # How many ticks in the predicted move
    ticks_in_move = predicted_move_price / tick_size

    # Profit from predicted move at 1.0 lot
    profit_per_lot = ticks_in_move * tick_value  # EUR

    if profit_per_lot <= 0:
        return {'volume': 0, 'viable': False, 'reason': 'zero profit per lot'}

    # Volume needed for target profit
    raw_volume = target_eur / profit_per_lot

    # Clamp to broker limits
    volume = max(info.volume_min, min(raw_volume, info.volume_max))

    # Round to step
    if info.volume_step > 0:
        volume = round(volume / info.volume_step) * info.volume_step

    # Margin check — use max 80% of free margin
    acc = mt5.account_info()
    margin_needed = None
    if acc:
        try:
            margin_needed = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, volume, tick.ask)
            if margin_needed and margin_needed > acc.margin_free * 0.8:
                # Reduce volume to fit margin
                if margin_needed > 0:
                    volume = volume * (acc.margin_free * 0.8 / margin_needed)
                    volume = max(info.volume_min, round(volume / info.volume_step) * info.volume_step)
                    margin_needed = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, volume, tick.ask)
        except:
            pass

    # Spread cost check
    spread = tick.ask - tick.bid
    spread_pct = spread / predicted_move_price if predicted_move_price > 0 else 1.0

    # Actual expected profit at this volume
    actual_profit = volume * profit_per_lot if profit_per_lot > 0 else 0

    viable = (
        volume >= info.volume_min and
        spread_pct < 0.15 and  # spread < 15% of predicted move
        (margin_needed is None or margin_needed < (acc.margin_free * 0.9 if acc else 999999))
    )

    return {
        'volume': round(volume, 8),
        'profit_per_lot': profit_per_lot,
        'predicted_move': predicted_move_price,
        'expected_profit': actual_profit,
        'margin_needed': margin_needed,
        'margin_free': acc.margin_free if acc else 0,
        'spread': spread,
        'spread_pct': spread_pct,
        'viable': viable,
        'reason': 'ok' if viable else (
            'spread too wide' if spread_pct >= 0.15 else
            'volume too small' if volume < info.volume_min else
            'margin insufficient'
        ),
        'broker_min': info.volume_min,
        'broker_max': info.volume_max,
    }


def estimate_predicted_move(symbol, direction, df_h1, df_h4=None):
    """
    Estimate how far price will move in the predicted direction over next 4-8 hours.
    Uses 3 methods, takes conservative (minimum) estimate.

    Args:
        symbol: instrument name
        direction: 1 (BUY) or -1 (SELL)
        df_h1: H1 DataFrame with OHLCV
        df_h4: H4 DataFrame (optional, for longer-term context)

    Returns:
        (predicted_move_price, expected_hold_hours)
    """
    if df_h1 is None or len(df_h1) < 50:
        return 0, 0

    close = df_h1['close'].values
    high = df_h1['high'].values
    low = df_h1['low'].values

    # Method 1: ATR-based (statistical)
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    h1_atr = pd.Series(tr).rolling(14).mean().dropna().iloc[-20:].mean()

    if np.isnan(h1_atr) or h1_atr <= 0:
        return 0, 0

    # Expected move in next 4 hours = H1_ATR * sqrt(4) * 0.7 (conservative)
    atr_move = h1_atr * np.sqrt(4) * 0.7

    # Method 2: Recent directional momentum
    # Look at last 20 H1 bars and measure average move in the predicted direction
    moves = []
    for i in range(-20, 0):
        if i >= len(close): continue
        if direction == 1 and close[i] > close[i-1]:
            moves.append(high[i] - close[i-1])  # upward move
        elif direction == -1 and close[i] < close[i-1]:
            moves.append(close[i-1] - low[i])  # downward move

    if moves:
        # Average directional move over ~3 bars (conservative)
        momentum_move = np.mean(moves) * 3
    else:
        momentum_move = atr_move

    # Method 3: H4 trend context (if available)
    h4_move = atr_move
    if df_h4 is not None and len(df_h4) > 20:
        h4_close = df_h4['close'].values
        h4_high = df_h4['high'].values
        h4_low = df_h4['low'].values
        h4_tr = np.maximum(h4_high[1:] - h4_low[1:],
                          np.maximum(abs(h4_high[1:] - h4_close[:-1]), abs(h4_low[1:] - h4_close[:-1])))
        h4_atr = pd.Series(h4_tr).rolling(14).mean().dropna().iloc[-10:].mean()
        if not np.isnan(h4_atr) and h4_atr > 0:
            h4_move = h4_atr * 0.6  # one H4 bar move, conservative

    # Take CONSERVATIVE estimate (minimum)
    predicted_move = min(atr_move, momentum_move, h4_move)

    # Ensure positive
    predicted_move = max(predicted_move, h1_atr * 0.3)  # at minimum, 30% of H1 ATR

    # Estimate hold time
    if h1_atr > 0:
        expected_hold_hours = predicted_move / h1_atr
        expected_hold_hours = max(1.0, min(expected_hold_hours, 24.0))
    else:
        expected_hold_hours = 4.0

    return float(predicted_move), float(expected_hold_hours)


def calculate_daily_trade(symbol, direction, target_eur, df_h1, df_h4=None):
    """
    All-in-one: estimate move, calculate volume, return complete trade plan.

    Returns:
        dict with: volume, predicted_move, hold_hours, sl_distance, viable, etc.
    """
    predicted_move, hold_hours = estimate_predicted_move(symbol, direction, df_h1, df_h4)

    if predicted_move <= 0:
        return {'viable': False, 'reason': 'cannot predict move'}

    vol_result = calculate_volume(symbol, target_eur, predicted_move)

    # SL at same distance as predicted move (1:1 risk/reward)
    sl_distance = predicted_move

    vol_result['predicted_move'] = predicted_move
    vol_result['hold_hours'] = hold_hours
    vol_result['sl_distance'] = sl_distance
    vol_result['target_eur'] = target_eur
    vol_result['direction'] = 'BUY' if direction == 1 else 'SELL'

    return vol_result
