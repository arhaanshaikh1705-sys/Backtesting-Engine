import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from src import engine, signals


def _flat_then_jump_prices(flat_days=60, jump_pct=0.5, tail_days=20, base=100.0):
    """A synthetic price series flat at `base` for `flat_days`, then a
    single sharp jump of `jump_pct`, then flat for `tail_days`.
    """
    idx = pd.bdate_range("2020-01-01", periods=flat_days + 1 + tail_days)
    values = [base] * flat_days + [base * (1 + jump_pct)] * (1 + tail_days)
    return pd.Series(values, index=idx, dtype=float)


# --- shift_signal -----------------------------------------------------

def test_shift_signal_lags_by_exactly_one_day():
    idx = pd.bdate_range("2020-01-01", periods=5)
    signal = pd.Series([0, 0, 1, 1, 0], index=idx, dtype=float)
    expected = pd.Series([0, 0, 0, 1, 1], index=idx, dtype=float)
    pd.testing.assert_series_equal(engine.shift_signal(signal, lag=1), expected)


def test_shift_signal_rejects_lag_below_one():
    idx = pd.bdate_range("2020-01-01", periods=3)
    signal = pd.Series([1, 1, 1], index=idx, dtype=float)
    with pytest.raises(ValueError):
        engine.shift_signal(signal, lag=0)


# --- the lookahead-bias regression test (the most important test here) -

def test_lookahead_bias_regression():
    prices = _flat_then_jump_prices(flat_days=60, jump_pct=0.5, tail_days=20)
    signal = signals.moving_average_crossover_signal(prices, fast_window=5, slow_window=10)
    jump_date = prices.index[60]
    prev_date = prices.index[59]

    # Sanity check on the fixture itself: the raw (unshifted) crossover
    # signal must flip to 1 exactly on the jump day, not before and not
    # after - otherwise this test isn't exercising the scenario it claims to.
    assert signal.loc[prev_date] == 0
    assert signal.loc[jump_date] == 1

    correct = engine.run_backtest(prices, signal, lag=1, cost_bps=0.0, slippage_bps=0.0)
    assert correct.loc[jump_date, "position"] == 0.0
    assert correct.loc[jump_date, "gross_return"] == 0.0
    assert correct.loc[jump_date, "equity"] == correct.loc[prev_date, "equity"]

    # Reproduce the bug a naive (unshifted) implementation would have:
    # applying today's signal directly to today's own return, which is
    # impossible in live trading because today's close is what produced
    # today's signal in the first place. `shift_signal` itself refuses
    # lag=0 (see test_shift_signal_rejects_lag_below_one) precisely to
    # keep this code path out of the engine; here it's reconstructed by
    # hand purely to prove the bug is detectable.
    buggy_position = signal.astype(float)
    buggy_gross_return = buggy_position * engine._market_returns(prices)

    assert abs(buggy_gross_return.loc[jump_date] - 0.5) < 1e-9
    assert abs(buggy_gross_return.loc[jump_date] - correct.loc[jump_date, "gross_return"]) > 0.49


# --- transaction costs -------------------------------------------------

def test_transaction_costs_charged_only_on_trade_days():
    idx = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=idx)
    raw_signal = pd.Series([0, 1, 1, 0, 0], index=idx, dtype=float)

    result = engine.run_backtest(prices, raw_signal, cost_bps=5.0, slippage_bps=5.0)

    expected_cost = 10.0 / 10_000.0  # combined 10 bps on a full 0<->1 flip
    trade_days = idx[[2, 4]]
    flat_days = idx[[0, 1, 3]]

    assert np.allclose(result.loc[trade_days, "trade_cost"], expected_cost)
    assert np.allclose(result.loc[flat_days, "trade_cost"], 0.0)


# --- position sizing / equity mechanics --------------------------------

def test_zero_signal_produces_flat_equity_curve():
    idx = pd.bdate_range("2020-01-01", periods=30)
    prices = pd.Series(100 + np.cumsum(np.random.RandomState(0).normal(0, 1, 30)), index=idx)
    signal = pd.Series(0.0, index=idx)

    result = engine.run_backtest(prices, signal, initial_capital=100_000.0)
    assert (result["equity"] == 100_000.0).all()


def test_buy_and_hold_matches_price_return_net_of_zero_cost():
    idx = pd.bdate_range("2020-01-01", periods=40)
    prices = pd.Series(100 * (1.01 ** np.arange(40)), index=idx)
    signal = signals.buy_and_hold_signal(prices)

    result = engine.run_backtest(prices, signal, initial_capital=100_000.0, cost_bps=0.0, slippage_bps=0.0)

    expected_ratio = prices.iloc[-1] / prices.iloc[0]
    actual_ratio = result["equity"].iloc[-1] / result["equity"].iloc[0]
    assert abs(actual_ratio - expected_ratio) < 1e-9


def test_engine_output_contract_columns():
    idx = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.Series(np.linspace(100, 110, 10), index=idx)
    signal = pd.Series(1.0, index=idx)

    result = engine.run_backtest(prices, signal)
    assert set(result.columns) == {
        "position", "market_return", "gross_return", "trade_cost", "net_return", "equity",
    }


# --- architecture guard: engine.py must not import signals.py ----------

def test_engine_module_has_no_signals_import():
    tree = ast.parse(inspect.getsource(engine))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
            imported.update(alias.name for alias in node.names)
    assert "signals" not in imported


# --- sweep_parameters ----------------------------------------------------

def test_sweep_parameters_runs_one_backtest_per_combo():
    idx = pd.bdate_range("2020-01-01", periods=80)
    prices = pd.Series(100 + np.cumsum(np.random.RandomState(1).normal(0, 1, 80)), index=idx)
    param_grid = [{"fast_window": 5, "slow_window": 20}, {"fast_window": 10, "slow_window": 30}]

    results = engine.sweep_parameters(prices, signals.moving_average_crossover_signal, param_grid)

    assert len(results) == 2
    for key, df in results.items():
        assert isinstance(key, tuple)
        assert "equity" in df.columns
