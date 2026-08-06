import numpy as np
import pandas as pd

from src import signals


def _series(values, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def test_crossover_signal_is_strictly_binary():
    prices = _series(np.linspace(100, 200, 120) + np.sin(np.arange(120)) * 5)
    signal = signals.moving_average_crossover_signal(prices, fast_window=5, slow_window=20)
    assert set(signal.unique()).issubset({0, 1})


def test_crossover_warmup_bars_are_exactly_zero():
    prices = _series(np.linspace(100, 110, 60))
    signal = signals.moving_average_crossover_signal(prices, fast_window=5, slow_window=20)
    assert (signal.iloc[:19] == 0).all()


def test_crossover_flips_at_known_index():
    # Flat, then a sustained step up - the fast MA (short window) should
    # cross above the slow MA at a predictable, computable index.
    flat = [100.0] * 30
    step = [130.0] * 30
    prices = _series(flat + step)
    signal = signals.moving_average_crossover_signal(prices, fast_window=3, slow_window=10)

    fast_ma = prices.rolling(3, min_periods=3).mean()
    slow_ma = prices.rolling(10, min_periods=10).mean()
    expected = (fast_ma > slow_ma).astype(int)
    expected[slow_ma.isna()] = 0

    pd.testing.assert_series_equal(signal, expected, check_names=False)
    assert signal.sum() > 0  # sanity: the strategy did go long at some point


def test_buy_and_hold_signal_is_always_one():
    prices = _series(np.arange(50) + 100.0)
    signal = signals.buy_and_hold_signal(prices)
    assert (signal == 1.0).all()
    assert len(signal) == len(prices)
    assert signal.index.equals(prices.index)
