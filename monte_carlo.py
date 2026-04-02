"""
Monte Carlo Price Simulation
==============================
From: YouTube short on Monte Carlo for stock forecasting

Simulates thousands of possible future price paths using
Geometric Brownian Motion (GBM) with historical volatility.

Returns:
- Probability that price goes UP by TP amount
- Probability that price goes DOWN by TP amount
- Expected price range
- Risk/reward probability ratio

This gives us a STATISTICAL edge — not just indicator-based,
but mathematically modeled probability of hitting our TP vs SL.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd


def compute_historical_volatility(close_prices, window=20):
    """Calculate annualized historical volatility from close prices"""
    returns = np.diff(np.log(close_prices))
    if len(returns) < window:
        return np.std(returns) * np.sqrt(252) if len(returns) > 1 else 0.3
    vol = np.std(returns[-window:]) * np.sqrt(252)  # annualized
    return vol


def monte_carlo_simulation(current_price, volatility, drift=0, n_simulations=5000,
                           n_steps=20, dt=1/252/24):
    """
    Run Monte Carlo simulation using Geometric Brownian Motion.

    Args:
        current_price: Current market price
        volatility: Annualized volatility
        drift: Expected return (mu), usually close to 0 for short-term
        n_simulations: Number of simulated paths (more = more accurate)
        n_steps: Number of future steps to simulate (bars ahead)
        dt: Time step (1/252/24 = 1 hour in trading days)

    Returns:
        simulated_paths: array of shape (n_simulations, n_steps)
    """
    # Generate random paths using GBM
    # dS = S * (mu*dt + sigma*sqrt(dt)*Z) where Z ~ N(0,1)
    paths = np.zeros((n_simulations, n_steps))
    paths[:, 0] = current_price

    for t in range(1, n_steps):
        z = np.random.standard_normal(n_simulations)
        paths[:, t] = paths[:, t-1] * np.exp(
            (drift - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * z
        )

    return paths


def analyze_mc_results(paths, current_price, tp_distance, sl_distance):
    """
    Analyze Monte Carlo results to get trading probabilities.

    Returns dict with:
        prob_tp_hit: probability of hitting take profit
        prob_sl_hit: probability of hitting stop loss
        prob_up: probability price ends higher
        prob_down: probability price ends lower
        expected_move: average expected price change
        risk_reward_prob: TP probability / SL probability
        percentiles: price distribution at end
    """
    n_sims = paths.shape[0]
    final_prices = paths[:, -1]

    # TP and SL levels
    tp_up = current_price + tp_distance
    tp_down = current_price - tp_distance
    sl_up = current_price + sl_distance
    sl_down = current_price - sl_distance

    # Check if TP or SL was hit during the path (not just at end)
    max_prices = paths.max(axis=1)   # highest price reached per path
    min_prices = paths.min(axis=1)   # lowest price reached per path

    # For a BUY trade
    buy_tp_hit = (max_prices >= tp_up).sum() / n_sims
    buy_sl_hit = (min_prices <= sl_down).sum() / n_sims

    # For a SELL trade
    sell_tp_hit = (min_prices <= tp_down).sum() / n_sims
    sell_sl_hit = (max_prices >= sl_up).sum() / n_sims

    # General direction probability
    prob_up = (final_prices > current_price).sum() / n_sims
    prob_down = (final_prices < current_price).sum() / n_sims

    # Expected move
    expected_move = (final_prices.mean() - current_price) / current_price * 100

    # Percentiles
    p5 = np.percentile(final_prices, 5)
    p25 = np.percentile(final_prices, 25)
    p50 = np.percentile(final_prices, 50)
    p75 = np.percentile(final_prices, 75)
    p95 = np.percentile(final_prices, 95)

    return {
        'buy_tp_prob': buy_tp_hit,
        'buy_sl_prob': buy_sl_hit,
        'sell_tp_prob': sell_tp_hit,
        'sell_sl_prob': sell_sl_hit,
        'prob_up': prob_up,
        'prob_down': prob_down,
        'expected_move_pct': expected_move,
        'buy_edge': buy_tp_hit - buy_sl_hit,      # positive = BUY has edge
        'sell_edge': sell_tp_hit - sell_sl_hit,    # positive = SELL has edge
        'percentiles': {'p5': p5, 'p25': p25, 'p50': p50, 'p75': p75, 'p95': p95},
        'max_price': max_prices.mean(),
        'min_price': min_prices.mean(),
    }


def get_mc_signal(df, tp_distance, sl_distance=None, n_sims=5000, n_steps=20):
    """
    Full Monte Carlo analysis for a trading signal.

    Args:
        df: DataFrame with 'close' column
        tp_distance: Take profit distance in price units
        sl_distance: Stop loss distance (default: 1.5x TP)
        n_sims: Number of simulations
        n_steps: Bars to simulate ahead

    Returns:
        score: -1 to +1 (negative = SELL, positive = BUY)
        details: full analysis dict
    """
    if len(df) < 50:
        return 0, {}

    close = df['close'].values
    current_price = close[-1]

    if sl_distance is None:
        sl_distance = tp_distance * 1.5

    # Calculate per-bar volatility (not annualized — simpler and more accurate for M5)
    returns = np.diff(np.log(close[-100:]))
    vol_per_bar = np.std(returns) if len(returns) > 10 else 0.001
    drift_per_bar = np.mean(returns) if len(returns) > 10 else 0

    # Use per-bar values directly (dt=1, vol and drift already per-bar)
    vol = vol_per_bar
    drift = drift_per_bar
    dt = 1.0  # each step = 1 bar

    # Run simulation
    paths = monte_carlo_simulation(current_price, vol, drift, n_sims, n_steps, dt)

    # Analyze
    results = analyze_mc_results(paths, current_price, tp_distance, sl_distance)

    # Score: which direction has better probability?
    buy_edge = results['buy_edge']
    sell_edge = results['sell_edge']

    if buy_edge > sell_edge and buy_edge > 0.05:
        score = min(buy_edge * 2, 1.0)  # positive = BUY
    elif sell_edge > buy_edge and sell_edge > 0.05:
        score = -min(sell_edge * 2, 1.0)  # negative = SELL
    else:
        score = 0  # no clear edge

    results['score'] = score
    results['volatility'] = vol
    results['drift'] = drift

    return score, results
