# Data cache

Daily OHLCV CSVs for the backtest universe (SPY, AAPL, MSFT, JNJ, KO), pulled via `yfinance` with `auto_adjust=True` (Close folds in splits/dividends).

Committed rather than gitignored so the whole project reruns byte-for-byte without network access, and so the numbers in the README stay pinned to the exact pull below.

- Pulled: 2026-08-05
- Range: 2005-01-01 to 2026-08-05
- yfinance version: see `requirements.txt`
