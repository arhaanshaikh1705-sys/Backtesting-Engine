"""Performance metrics computed from an `engine.run_backtest()` output.
Every metric here is meant to be reported next to the same metric for
`signals.buy_and_hold_signal` over the identical date range - a Sharpe of
0.8 means nothing without knowing what buy-and-hold delivered over the
same window. That comparison is what `performance_summary` builds.
"""

import numpy as np
import pandas as pd

from src import engine, signals

TRADING_DAYS_PER_YEAR = 252

# The risk-free rate varied from ~0% (ZIRP, 2010s) to ~5% (2023-24
# tightening) across this project's ~20-year sample. A single live-pulled
# snapshot (as the sibling options-pricer project does for one options
# chain at one point in time) would be arbitrary if applied retroactively
# across two decades. A transparent rf=0 default is more honest than a
# spuriously precise wrong number; pass a custom rate explicitly for a
# non-zero comparison.
DEFAULT_RISK_FREE_RATE = 0.0


def total_return(equity):
    """Fractional return from the first to the last equity value."""
    return equity.iloc[-1] / equity.iloc[0] - 1.0


def annualized_return(equity, periods_per_year=TRADING_DAYS_PER_YEAR):
    """CAGR: (equity[-1]/equity[0]) ** (periods_per_year / n_periods) - 1."""
    n_periods = len(equity) - 1
    if n_periods <= 0:
        return 0.0
    growth = equity.iloc[-1] / equity.iloc[0]
    return growth ** (periods_per_year / n_periods) - 1.0


def annualized_volatility(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Sample std of periodic returns, annualized by sqrt(periods_per_year)."""
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(returns, risk_free_rate=DEFAULT_RISK_FREE_RATE, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Annualized Sharpe ratio.

    daily_excess = returns - risk_free_rate / periods_per_year
    Sharpe = mean(daily_excess) / std(daily_excess, ddof=1) * sqrt(periods_per_year)

    This mean/std ratio and the sqrt(252) scaling assume iid daily
    returns. MA-crossover-filtered returns are autocorrelated by
    construction (trending regimes), which biases this estimate - a
    standard, documented simplification, not corrected here. See README
    Limitations.
    """
    daily_excess = returns - risk_free_rate / periods_per_year
    std = daily_excess.std(ddof=1)
    if std < 1e-12:  # effectively-constant returns; avoid dividing by float noise
        return 0.0
    return daily_excess.mean() / std * np.sqrt(periods_per_year)


def max_drawdown(equity):
    """Largest peak-to-trough decline in `equity`.

    Returns
    -------
    tuple[float, pd.Timestamp, pd.Timestamp]
        (max_drawdown_fraction, peak_date, trough_date). The drawdown
        fraction is negative or zero (e.g. -0.25 for a 25% decline).
    """
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    trough_date = drawdown.idxmin()
    peak_date = equity.loc[:trough_date].idxmax()
    return drawdown.min(), peak_date, trough_date


def hit_rate(net_return, position):
    """Fraction of in-market days with a positive net return.

    Flat (position == 0) days are excluded entirely - "no trade" is
    neither a win nor a loss, so counting it as a loss would understate
    the strategy's edge on the days it actually had a position on.
    """
    in_market = net_return[position != 0]
    if len(in_market) == 0:
        return float("nan")
    return (in_market > 0).mean()


def buy_and_hold_equity(prices, initial_capital=100_000.0, **backtest_kwargs):
    """The benchmark, computed by literally running the same engine with
    `signals.buy_and_hold_signal` - not a separate code path.

    Returns
    -------
    pd.DataFrame
        Full `engine.run_backtest` output for the buy-and-hold signal.
    """
    signal = signals.buy_and_hold_signal(prices)
    return engine.run_backtest(prices, signal, initial_capital=initial_capital, **backtest_kwargs)


def performance_summary(strategy_bt, benchmark_bt, risk_free_rate=DEFAULT_RISK_FREE_RATE,
                         periods_per_year=TRADING_DAYS_PER_YEAR):
    """Build the strategy-vs-benchmark comparison table.

    Parameters
    ----------
    strategy_bt, benchmark_bt : pd.DataFrame
        `engine.run_backtest` outputs, same date range.
    risk_free_rate, periods_per_year : passed to `sharpe_ratio` / `annualized_return`.

    Returns
    -------
    pd.DataFrame
        Rows: Total Return, Annualized Return, Annualized Volatility,
        Sharpe Ratio, Max Drawdown, Hit Rate.
        Columns: Strategy, Buy & Hold.
    """
    def _row(bt):
        dd, _, _ = max_drawdown(bt["equity"])
        return {
            "Total Return": total_return(bt["equity"]),
            "Annualized Return": annualized_return(bt["equity"], periods_per_year),
            "Annualized Volatility": annualized_volatility(bt["net_return"], periods_per_year),
            "Sharpe Ratio": sharpe_ratio(bt["net_return"], risk_free_rate, periods_per_year),
            "Max Drawdown": dd,
            "Hit Rate": hit_rate(bt["net_return"], bt["position"]),
        }

    return pd.DataFrame({"Strategy": _row(strategy_bt), "Buy & Hold": _row(benchmark_bt)})
