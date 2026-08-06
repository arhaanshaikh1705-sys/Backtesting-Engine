"""The vectorized backtester. Takes any target-position signal (see
`signals.py` for the pluggable contract - this module imports nothing
from there, which is the concrete proof it is strategy-agnostic) and
turns it into a daily equity curve, net of transaction costs and
slippage.

The single most important thing this module gets right is timing: a
signal computed from day T's close reflects information only knowable at
T's close, so it cannot be traded at T's own close - the earliest
possible execution is T+1. `shift_signal` is the one mechanism that
enforces this, isolated on its own so it can be unit-tested directly
(see tests/test_engine.py::test_lookahead_bias_regression, the most
important test in this project).
"""

import pandas as pd

DEFAULT_COST_BPS = 5.0        # one-way commission, bps of notional traded
DEFAULT_SLIPPAGE_BPS = 5.0    # one-way slippage, bps of notional traded
TRADING_DAYS_PER_YEAR = 252


def shift_signal(signal, lag=1):
    """Lag a target-position signal by `lag` trading days.

    A signal value at date T is computed using price data available
    through T's close. It cannot be acted on at T's own close - that
    would require knowing the close before it happens. The earliest it
    can be executed is the next trading day. `lag=1` encodes exactly
    that: the position applied to the T -> T+1 return is the signal as
    of T's close.

    Parameters
    ----------
    signal : pd.Series
    lag : int, optional
        Must be >= 1. There is no default or code path anywhere in this
        project that uses lag=0 outside of the deliberate regression
        test proving the bug is detectable. Default 1.

    Returns
    -------
    pd.Series
        `signal` shifted forward by `lag` bars; the resulting leading
        NaNs are filled with 0 (flat - no position until a signal value
        actually exists to act on).
    """
    if lag < 1:
        raise ValueError("lag must be >= 1 to avoid lookahead bias")
    return signal.shift(lag).fillna(0.0)


def _market_returns(prices):
    return prices.pct_change().fillna(0.0)


def _trade_costs(position, cost_bps, slippage_bps):
    position_change = position.diff()
    position_change.iloc[0] = position.iloc[0]  # entering the initial position is a trade too
    return position_change.abs() * (cost_bps + slippage_bps) / 10_000.0


def _equity_curve(net_return, initial_capital):
    equity = initial_capital * (1 + net_return).cumprod()
    equity.name = "equity"
    return equity


def run_backtest(prices, signal, initial_capital=100_000.0,
                  cost_bps=DEFAULT_COST_BPS, slippage_bps=DEFAULT_SLIPPAGE_BPS,
                  lag=1):
    """Run a vectorized backtest of `signal` against `prices`.

    Parameters
    ----------
    prices : pd.Series
        Daily close, ascending date index.
    signal : pd.Series
        Target position, same index as `prices`. Interpreted as a
        fraction of capital: 0 = flat, 1 = fully long. Not restricted to
        {0, 1} - a continuous [0, 1] value works unchanged.
    initial_capital : float, optional
    cost_bps, slippage_bps : float, optional
        Combined (cost_bps + slippage_bps) / 10,000 is charged against
        notional traded on every day the position changes - a full
        0->1 or 1->0 flip pays the full combined rate; a partial resize
        pays proportionally to the size of the change.
    lag : int, optional
        Passed through to `shift_signal`. Default 1.

    Returns
    -------
    pd.DataFrame
        Indexed like `prices`, columns:
        - position: executed position (post-shift)
        - market_return: prices.pct_change()
        - gross_return: position * market_return
        - trade_cost: charged on position-change days
        - net_return: gross_return - trade_cost
        - equity: initial_capital * (1 + net_return).cumprod()
        This is the sole contract `metrics.py` consumes.
    """
    position = shift_signal(signal, lag=lag).reindex(prices.index).fillna(0.0)
    market_return = _market_returns(prices)
    gross_return = position * market_return
    trade_cost = _trade_costs(position, cost_bps, slippage_bps)
    net_return = gross_return - trade_cost
    equity = _equity_curve(net_return, initial_capital)

    return pd.DataFrame(
        {
            "position": position,
            "market_return": market_return,
            "gross_return": gross_return,
            "trade_cost": trade_cost,
            "net_return": net_return,
            "equity": equity,
        }
    )


def sweep_parameters(prices, signal_fn, param_grid, **backtest_kwargs):
    """Run `run_backtest` once per parameter combination.

    Generic over any pluggable signal function - this is what makes a
    parameter sweep a caller-side loop rather than new engine code.

    Parameters
    ----------
    prices : pd.Series
    signal_fn : Callable[..., pd.Series]
        Called as `signal_fn(prices, **params)` for each `params` dict
        in `param_grid`.
    param_grid : list[dict]
    **backtest_kwargs
        Passed through to every `run_backtest` call.

    Returns
    -------
    dict[tuple, pd.DataFrame]
        Keyed by `tuple(sorted(params.items()))`, valued by the
        corresponding `run_backtest` output.
    """
    results = {}
    for params in param_grid:
        signal = signal_fn(prices, **params)
        key = tuple(sorted(params.items()))
        results[key] = run_backtest(prices, signal, **backtest_kwargs)
    return results
