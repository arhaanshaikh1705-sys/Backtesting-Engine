"""Vectorized trading-signal generators. Every function here returns a
target-position series - a fraction of capital to hold, indexed like the
price data - so `engine.py` never needs to know which strategy produced
it. `engine.py` imports nothing from this module; that is the concrete,
checkable proof the backtester is strategy-agnostic.
"""

import pandas as pd


def moving_average_crossover_signal(prices, fast_window=20, slow_window=50):
    """Long/flat regime signal: 1 while the fast SMA is above the slow
    SMA, 0 otherwise.

    Pure rolling-mean and boolean comparison - no day-by-day loop, and
    therefore no code path where per-day mutable state could accidentally
    leak tomorrow's information into today's decision (the classic way a
    loop-based implementation invites lookahead bugs).

    Parameters
    ----------
    prices : pd.Series
        Daily close prices, ascending date index.
    fast_window, slow_window : int

    Returns
    -------
    pd.Series
        Values in {0, 1}, same index as `prices`. The first
        `slow_window - 1` bars are NaN from the rolling mean and are
        explicitly set to 0 (flat) rather than left as NaN, so downstream
        code never needs a separate NaN case.
    """
    fast_ma = prices.rolling(fast_window, min_periods=fast_window).mean()
    slow_ma = prices.rolling(slow_window, min_periods=slow_window).mean()
    signal = (fast_ma > slow_ma).astype(int)
    signal[slow_ma.isna()] = 0  # explicit, not relied on via NaN comparisons
    signal.name = f"ma_cross_{fast_window}_{slow_window}"
    return signal


def buy_and_hold_signal(prices):
    """Always-1 signal - the benchmark expressed as an ordinary signal
    function, not a special case. Feeding this into
    `engine.run_backtest` with the exact same call as any other strategy
    is itself the proof that the engine is genuinely reusable.

    Parameters
    ----------
    prices : pd.Series

    Returns
    -------
    pd.Series
        1.0 for the entire index.
    """
    return pd.Series(1.0, index=prices.index, name="buy_and_hold")
