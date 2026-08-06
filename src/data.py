"""Pulls daily OHLCV for the backtest universe via yfinance, caches it to
disk, and enforces a hard separation between in-sample and out-of-sample
data: out-of-sample prices are inaccessible until `unlock_out_of_sample()`
is called explicitly, which should only ever happen after in-sample
strategy parameters have been frozen (Phase 5 onward). This turns the
in-sample/out-of-sample discipline into something the code enforces, not
just a convention a notebook could accidentally violate.
"""

import os
import warnings

import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "AAPL", "MSFT", "JNJ", "KO"]

FULL_HISTORY_START = "2005-01-01"
IN_SAMPLE_START = "2005-01-01"
IN_SAMPLE_END = "2018-12-31"
OUT_OF_SAMPLE_START = "2019-01-01"
# Pinned, not "today" - keeps every committed CSV, notebook output, and
# README number mutually reproducible even if this is rerun years later.
# Bump deliberately (and re-pull) to extend the out-of-sample window.
OUT_OF_SAMPLE_END = "2026-08-05"

# Anchored to the project root (one level above src/), not the caller's
# cwd - otherwise running a notebook from notebooks/ would create (and
# populate) a second, divergent cache directory instead of reusing this one.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(_PROJECT_ROOT, "data", "raw")

_OOS_UNLOCKED = False  # module-level guard; resets on every fresh process/kernel


def _cache_path(ticker, cache_dir=CACHE_DIR):
    return os.path.join(cache_dir, f"{ticker}.csv")


def download_ticker(ticker, start=FULL_HISTORY_START, end=OUT_OF_SAMPLE_END,
                     cache_dir=CACHE_DIR, force_refresh=False):
    """Download or load-from-cache one ticker's daily OHLCV.

    Uses `auto_adjust=True`, so Close already folds in splits and
    dividends - this approximates total return rather than price return,
    which matters a lot for dividend-heavy names (e.g. JNJ, KO) where a
    price-only backtest would understate real returns.

    Parameters
    ----------
    ticker : str
    start, end : str
        "YYYY-MM-DD" date strings.
    cache_dir : str
    force_refresh : bool, optional
        If True, re-download even if a cache file exists. Default False.

    Returns
    -------
    pd.DataFrame
        Indexed by date, columns include at least "Close". Rows in
        [start, end].
    """
    path = _cache_path(ticker, cache_dir)

    if os.path.exists(path) and not force_refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            raise ValueError(f"no data returned for ticker {ticker!r}")
        os.makedirs(cache_dir, exist_ok=True)
        df.to_csv(path)

    df.index.name = "Date"
    return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


def download_universe(tickers=TICKERS, **kwargs):
    """`download_ticker` for every ticker in the universe.

    Returns
    -------
    dict[str, pd.DataFrame]
    """
    return {ticker: download_ticker(ticker, **kwargs) for ticker in tickers}


def load_in_sample(ticker, cache_dir=CACHE_DIR):
    """Load ticker OHLCV restricted to [IN_SAMPLE_START, IN_SAMPLE_END].

    No lock - this is the only loader that should be used while building
    or tuning a strategy (Phases 1-4, and the in-sample half of Phase 6).

    Returns
    -------
    pd.DataFrame
    """
    df = download_ticker(ticker, start=FULL_HISTORY_START, end=OUT_OF_SAMPLE_END, cache_dir=cache_dir)
    return df.loc[(df.index >= pd.Timestamp(IN_SAMPLE_START)) & (df.index <= pd.Timestamp(IN_SAMPLE_END))]


def unlock_out_of_sample():
    """Explicit opt-in required before any out-of-sample-dated prices can
    be loaded. Call this exactly once, only after in-sample strategy
    parameters have been finalized (Phase 5+). Emits a warning as a
    paper trail that out-of-sample data has been touched.
    """
    global _OOS_UNLOCKED
    _OOS_UNLOCKED = True
    warnings.warn(
        "Out-of-sample data unlocked - do not re-tune strategy parameters "
        "after this point.",
        stacklevel=2,
    )


def _require_unlocked():
    if not _OOS_UNLOCKED:
        raise RuntimeError(
            "Out-of-sample data is locked. Call unlock_out_of_sample() "
            "only after finalizing in-sample strategy parameters (Phase 5)."
        )


def load_out_of_sample(ticker, cache_dir=CACHE_DIR):
    """Load ticker OHLCV restricted to [OUT_OF_SAMPLE_START, OUT_OF_SAMPLE_END].

    Raises
    ------
    RuntimeError
        If `unlock_out_of_sample()` has not been called in this process.
    """
    _require_unlocked()
    df = download_ticker(ticker, start=FULL_HISTORY_START, end=OUT_OF_SAMPLE_END, cache_dir=cache_dir)
    return df.loc[(df.index >= pd.Timestamp(OUT_OF_SAMPLE_START)) & (df.index <= pd.Timestamp(OUT_OF_SAMPLE_END))]


def load_full_history(ticker, cache_dir=CACHE_DIR):
    """Load the continuous [FULL_HISTORY_START, OUT_OF_SAMPLE_END] series.

    Also gated behind the out-of-sample lock, since it contains
    out-of-sample-dated prices. Exists specifically so Phase 5 can compute
    the moving-average indicator on an unbroken price history and avoid an
    artificial NaN warmup cold-start exactly at the 2019-01-01 boundary -
    a live trader on that date would already have a primed 50-day MA from
    December 2018, not a blank slate.

    Raises
    ------
    RuntimeError
        If `unlock_out_of_sample()` has not been called in this process.
    """
    _require_unlocked()
    return download_ticker(ticker, start=FULL_HISTORY_START, end=OUT_OF_SAMPLE_END, cache_dir=cache_dir)
