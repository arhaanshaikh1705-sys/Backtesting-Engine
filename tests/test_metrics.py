import numpy as np
import pandas as pd
import pytest

from src import engine, metrics, signals


def _idx(n, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


# --- sharpe_ratio --------------------------------------------------------

def test_sharpe_ratio_matches_hand_computed_value():
    idx = _idx(252)
    daily_return = 0.001
    returns = pd.Series(daily_return, index=idx)
    # constant returns have zero std -> sharpe_ratio guards against divide
    # by zero, so perturb slightly to get a well-defined, hand-checkable value
    values = np.array([0.001, 0.002] * 126)
    returns = pd.Series(values, index=idx)

    expected = (returns.mean() / returns.std(ddof=1)) * np.sqrt(252)
    assert metrics.sharpe_ratio(returns, risk_free_rate=0.0) == pytest.approx(expected)


def test_higher_risk_free_rate_strictly_lowers_sharpe():
    idx = _idx(252)
    values = np.array([0.001, 0.002] * 126)
    returns = pd.Series(values, index=idx)

    low_rf = metrics.sharpe_ratio(returns, risk_free_rate=0.0)
    high_rf = metrics.sharpe_ratio(returns, risk_free_rate=0.05)
    assert high_rf < low_rf


def test_sharpe_ratio_zero_std_returns_zero():
    idx = _idx(10)
    returns = pd.Series(0.001, index=idx)
    assert metrics.sharpe_ratio(returns) == 0.0


# --- max_drawdown ----------------------------------------------------------

def test_max_drawdown_on_engineered_path():
    idx = _idx(4)
    equity = pd.Series([100.0, 120.0, 90.0, 110.0], index=idx)
    dd, peak_date, trough_date = metrics.max_drawdown(equity)
    assert dd == pytest.approx(-0.25)
    assert peak_date == idx[1]
    assert trough_date == idx[2]


# --- hit_rate ----------------------------------------------------------

def test_hit_rate_excludes_flat_days():
    idx = _idx(5)
    net_return = pd.Series([0.01, -0.01, 0.0, 0.02, -0.005], index=idx)
    position = pd.Series([1, 1, 0, 1, 1], index=idx)
    # in-market days: 0.01 (win), -0.01 (loss), 0.02 (win), -0.005 (loss) -> 2/4
    assert metrics.hit_rate(net_return, position) == pytest.approx(0.5)


def test_hit_rate_three_wins_two_losses_among_five_in_market_days():
    idx = _idx(7)
    net_return = pd.Series([0.01, 0.02, -0.01, 0.03, -0.02, 0.0, 0.0], index=idx)
    position = pd.Series([1, 1, 1, 1, 1, 0, 0], index=idx)
    assert metrics.hit_rate(net_return, position) == pytest.approx(3 / 5)


# --- annualized_return ----------------------------------------------------

def test_annualized_return_doubling_over_two_years():
    idx = _idx(2 * 252 + 1)
    equity = pd.Series(np.linspace(100_000, 200_000, len(idx)), index=idx)
    # geometric CAGR from a doubling over exactly 2 years (504 trading days)
    expected = 2 ** (252 / (len(idx) - 1)) - 1
    assert metrics.annualized_return(equity, periods_per_year=252) == pytest.approx(expected)


def test_total_return():
    idx = _idx(3)
    equity = pd.Series([100.0, 110.0, 121.0], index=idx)
    assert metrics.total_return(equity) == pytest.approx(0.21)


# --- performance_summary ----------------------------------------------------

def test_performance_summary_has_both_columns_and_all_rows():
    idx = _idx(120)
    prices = pd.Series(100 * (1.001 ** np.arange(120)), index=idx)
    signal = signals.moving_average_crossover_signal(prices, fast_window=5, slow_window=20)

    strategy_bt = engine.run_backtest(prices, signal)
    benchmark_bt = metrics.buy_and_hold_equity(prices)

    summary = metrics.performance_summary(strategy_bt, benchmark_bt)

    assert list(summary.columns) == ["Strategy", "Buy & Hold"]
    expected_rows = {
        "Total Return", "Annualized Return", "Annualized Volatility",
        "Sharpe Ratio", "Max Drawdown", "Hit Rate",
    }
    assert set(summary.index) == expected_rows
