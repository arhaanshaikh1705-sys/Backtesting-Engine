# Backtesting Engine

![SPY: 20/50 MA Crossover vs. Buy & Hold](plots/equity_curve.png)

A vectorized backtesting engine, built to take any set of buy/sell signals and turn them into a daily equity curve, transaction-cost-aware and free of lookahead bias - then validated with a genuine strategy (a 20/50-day moving-average crossover) across five liquid large-caps, with a real in-sample/out-of-sample split that was decided before any tuning happened and never touched until it was time to report the result.

The chart above is the whole story in one picture: the strategy (blue) trades in and out of SPY on a moving-average crossover; buy-and-hold (orange) just sits in it. Over 2005-2026, buy-and-hold wins on raw return - a strong, mostly-uninterrupted bull market rewards simply staying invested. That's reported as-is, in-sample and out-of-sample, rather than tuned away.

## Overview

**The engine** (`src/engine.py`) takes a price series and a target-position signal - any signal, from any strategy, as long as it's a `pandas.Series` of values in `[0, 1]` - and produces a daily equity curve net of transaction costs and slippage. It has zero import of the strategy code that produces signals (`src/signals.py`); that's the concrete, checkable proof it's strategy-agnostic rather than hard-coded to one strategy.

**The strategy used to validate it** is a moving-average crossover: go long while the fast (20-day) SMA is above the slow (50-day) SMA, flat otherwise. It's the cleanest possible strategy to reason about and audit for bugs, which is exactly why it's the one this project leans on to prove the engine works.

**The universe**: SPY (the core benchmark) plus four large, liquid, long-lived names - AAPL, MSFT, JNJ, KO - chosen deliberately to be boring rather than to have "worked" in hindsight (see Limitations on survivorship bias, which is real here even with boring tickers).

**Buy-and-hold isn't a special case.** It's produced by feeding `signals.buy_and_hold_signal` (a constant 1.0 series) into the exact same `engine.run_backtest` call as the crossover strategy. That's the benchmark mechanism, not a separate code path.

## How I Avoided Lookahead Bias

This is the single most important design decision in the project, and the bug it prevents is the most common one in amateur backtests: using today's close to compute a signal, then pretending you could have traded at today's close. In reality, a signal computed from day T's close reflects only information available at T's close - it cannot be acted on until the next trading day.

`engine.shift_signal(signal, lag=1)` enforces this: every signal is lagged by one trading day before it is ever multiplied against a return, and the function raises `ValueError` for any `lag < 1`. There is no code path anywhere in this project - outside of one deliberate regression test - that skips this shift.

To make the bug concrete rather than theoretical, `tests/test_engine.py::test_lookahead_bias_regression` (and `notebooks/03_backtest_engine_validation.ipynb`) builds a synthetic price series that's flat for 60 days and then jumps 50% on a single day, with fast/slow windows chosen so the crossover signal flips exactly on the jump day:

| | Correct engine (`lag=1`) | Naive, unshifted |
|---|---|---|
| Gross return on the jump day | **0.0000** | **0.5000** |

The naive version "captures" half the jump on the exact day it happens - which is impossible in live trading, since the signal that triggered the trade only exists *because* that day's close already happened. The correct engine shows zero: the crossover signal computed from day 60's close can't be traded until day 61, so nothing about day 60's move is captured that day. This is an exact-value, deterministic assertion - it fails loudly the moment someone removes the shift, changes the default lag, or introduces an off-by-one that lets a signal see its own day's close.

## Methodology

- **Execution timing**: signals shift by exactly one trading day (`lag=1`); a signal from day T's close executes against day T+1's return. Not configurable to `lag=0` anywhere in the engine.
- **Position sizing**: binary full-capital in/out only - no leverage, no shorting, no volatility targeting. This isolates the crossover signal's raw timing value from a separate risk-budgeting layer (a common way backtests inflate Sharpe independent of signal quality).
- **Transaction costs**: 5 bps commission + 5 bps slippage (10 bps combined, one-way-equivalent) charged proportional to `|position change|` on every day the position changes. Costs compound - see the sensitivity check below.
- **In-sample / out-of-sample split**, decided in Phase 1 and never revisited before Phase 5:
  - In-sample: **2005-01-01 to 2018-12-31** (used to build and tune the strategy)
  - Out-of-sample: **2019-01-01 to 2026-08-05** (held out, untouched until validation)
  - This isn't just a convention - `src/data.py` enforces it. `load_out_of_sample()` and `load_full_history()` raise `RuntimeError` until `unlock_out_of_sample()` is called explicitly, which happens exactly once, only in the Phase 5 notebook, after strategy parameters are already frozen.
- **Risk-free rate**: 0%, by default and stated explicitly. The true rate varied from ~0% (2010s ZIRP) to ~5% (2023-24) across this 20-year sample; a single live-pulled snapshot applied retroactively across two decades would be arbitrary precision, not real precision.
- **Multi-ticker approach**: five independent single-asset backtests (five separate $100k accounts), not a rebalanced portfolio. Keeps the engine's contract clean; true portfolio backtesting (cross-sectional allocation, rebalancing) is a different, larger problem than what's built here.

**Cost sensitivity** (SPY, in-sample, 20/50 crossover, 74 trades over the period):

| Round-trip cost | Total return |
|---|---|
| 0 bps | 82.61% |
| 10 bps (default) | 69.59% |
| 20 bps | 57.49% |

Same signal, same period - a 20 bps assumption alone costs 25 percentage points of total return relative to zero cost. Costs compound; they are not a rounding error.

## Validation

Every number below is backed by a passing test in `tests/`, or is the direct output of a notebook in `notebooks/`.

**In-sample vs. out-of-sample, SPY, 20/50 crossover:**

| Metric | In-Sample Strategy | In-Sample Buy & Hold | Out-of-Sample Strategy | Out-of-Sample Buy & Hold |
|---|---|---|---|---|
| Total Return | 69.59% | 175.14% | 82.04% | 244.64% |
| Annualized Return | 3.85% | 7.51% | 8.24% | 17.77% |
| Annualized Volatility | 11.31% | 18.68% | 12.38% | 19.39% |
| Sharpe Ratio | 0.39 | 0.48 | 0.70 | 0.94 |
| Max Drawdown | -28.96% | -55.19% | -29.60% | -33.72% |
| Hit Rate | 54.71% | 54.83% | 55.60% | 55.69% |

The strategy's Sharpe doesn't collapse out-of-sample (it's actually higher out-of-sample, in absolute terms) - but buy-and-hold wins outright in both periods, on both return and Sharpe, in a stretch dominated by a long, mostly-uninterrupted bull market. The strategy's real advantage is a much shallower in-sample max drawdown (-29% vs. -55%); that advantage narrows out-of-sample (-30% vs. -34%), because being out of the market during 2020's V-shaped recovery cost more than the whipsaw protection was worth. Reported as-is - this is the expected, honest result for a simple two-parameter timing strategy over a bull-dominated sample, not a failure of the project.

**Same split, all five tickers, strategy only** (`notebooks/05_out_of_sample_validation.ipynb`):

| Ticker | IS Ann. Return | IS Sharpe | IS Max DD | OOS Ann. Return | OOS Sharpe | OOS Max DD |
|---|---|---|---|---|---|---|
| SPY | 3.85% | 0.39 | -28.96% | 8.24% | 0.70 | -29.60% |
| AAPL | 18.24% | 0.83 | -41.46% | 16.55% | 0.82 | -29.80% |
| MSFT | 7.59% | 0.50 | -29.38% | 7.06% | 0.43 | -44.07% |
| JNJ | 1.89% | 0.23 | -23.62% | 4.90% | 0.42 | -20.74% |
| KO | 1.79% | 0.21 | -32.12% | 2.71% | 0.25 | -29.51% |

Sharpe holds up reasonably consistently across the universe out-of-sample - no ticker shows the kind of Sharpe collapse that would flag gross overfitting to the in-sample window.

**Parameter sensitivity** (`notebooks/06_parameter_sensitivity.ipynb`, SPY, Sharpe ratio across fast/slow window pairs):

![In-sample sensitivity heatmap](plots/sensitivity_is.png)
![Out-of-sample sensitivity heatmap](plots/sensitivity_oos.png)

Slower window pairs (e.g. 20/200, 50/200) are consistently strong both in- and out-of-sample. Three combinations - (10,30), (10,50), and (50,100) - show the largest in-sample-to-out-of-sample rank swings (a rank change of 6 out of 10 combinations tested), with no single clean pattern (e.g. "fast windows are worse") explaining all three; that lack of a tidy story is itself worth reporting rather than smoothing over. The 20/50 pair used throughout the rest of this project sits in the middle of the pack on rank stability, not at either extreme.

## Limitations

1. **Survivorship bias by construction.** SPY/AAPL/MSFT/JNJ/KO were chosen because they're known 2026 survivors - optimistic bias relative to a genuine point-in-time large-cap universe from 2005. Not fixable without real point-in-time index-constituent data (out of scope).
2. **Total return vs. price return.** Prices are pulled with `auto_adjust=True`, folding dividends/splits into Close - this approximates total return, not price return. Material for JNJ/KO specifically, where a price-only backtest would understate real performance.
3. **MA warmup handling.** The first `slow_window - 1` bars of any signal are set to flat (0), not left as NaN. The frozen strategy is computed over the continuous full-history price series (not IS and OOS separately) specifically to avoid a second, artificial cold-start exactly at the 2019-01-01 boundary.
4. **Sharpe's iid-return assumption.** The `sqrt(252)` annualization and mean/std ratio assume iid daily returns; MA-crossover-filtered returns are autocorrelated by construction (trending regimes hold positions across many days). A standard, documented simplification, not corrected here.
5. **Execution price is next-day close, not next-day open.** A fixed, stated simplification - not a configurable engine option.
6. **No shorting, no leverage, no volatility-targeted sizing.** Binary full-capital in/out is the only supported position-sizing mode.
7. **Five independent single-asset backtests, not a rebalanced portfolio.** Universe-level results are five separate $100k accounts; true cross-sectional portfolio construction is out of scope.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```python
from src import data, signals, engine, metrics, plotting

# In-sample only - no unlock needed
prices = data.load_in_sample("SPY")["Close"]
signal = signals.moving_average_crossover_signal(prices, fast_window=20, slow_window=50)

strategy_bt = engine.run_backtest(prices, signal)
benchmark_bt = metrics.buy_and_hold_equity(prices)

summary = metrics.performance_summary(strategy_bt, benchmark_bt)
plotting.plot_equity_curve(strategy_bt["equity"], benchmark_bt["equity"])

# Out-of-sample - only after strategy parameters are frozen
data.unlock_out_of_sample()
full_prices = data.load_full_history("SPY")["Close"]
```

See `notebooks/` for a walkthrough of each phase, in order.

## Project Structure

```
backtesting-engine/
├── src/
│   ├── data.py       # yfinance pull, CSV cache, IS/OOS split + enforced OOS lock
│   ├── signals.py    # pluggable signal functions (MA crossover, buy-and-hold)
│   ├── engine.py      # vectorized backtester: signal shift, costs, slippage, equity curve
│   ├── metrics.py     # Sharpe, drawdown, hit rate, IS/OOS + benchmark comparison tables
│   └── plotting.py    # equity curve, drawdown, IS/OOS comparison, sensitivity heatmap
├── notebooks/          # one notebook per phase, in order
├── plots/               # generated PNGs (committed, embedded in this README)
├── data/raw/            # committed OHLCV cache (reruns without network access)
├── tests/               # pytest suite, one file per src module
└── requirements.txt
```

## Testing

```bash
pytest
```

## License

MIT
