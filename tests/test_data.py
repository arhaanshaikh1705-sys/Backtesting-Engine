import pandas as pd
import pytest

from src import data


@pytest.fixture(autouse=True)
def reset_oos_lock():
    """Module-level lock state needs explicit isolation between tests."""
    data._OOS_UNLOCKED = False
    yield
    data._OOS_UNLOCKED = False


def _synthetic_ohlcv(start="2004-06-01", end="2026-08-05"):
    idx = pd.bdate_range(start, end)
    return pd.DataFrame(
        {
            "Close": range(len(idx)),
            "High": range(len(idx)),
            "Low": range(len(idx)),
            "Open": range(len(idx)),
            "Volume": 1000,
        },
        index=idx,
    )


def test_download_ticker_caches_to_disk_and_round_trips(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_download(ticker, start, end, auto_adjust, progress):
        calls["n"] += 1
        return _synthetic_ohlcv(start, end)

    monkeypatch.setattr(data.yf, "download", fake_download)

    df1 = data.download_ticker("FAKE", start="2020-01-01", end="2020-06-01", cache_dir=str(tmp_path))
    assert calls["n"] == 1
    assert (tmp_path / "FAKE.csv").exists()

    df2 = data.download_ticker("FAKE", start="2020-01-01", end="2020-06-01", cache_dir=str(tmp_path))
    assert calls["n"] == 1  # second call hit the cache, not yfinance again
    assert (df1["Close"].astype(float).values == df2["Close"].astype(float).values).all()


def test_download_ticker_force_refresh_bypasses_cache(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_download(ticker, start, end, auto_adjust, progress):
        calls["n"] += 1
        return _synthetic_ohlcv(start, end)

    monkeypatch.setattr(data.yf, "download", fake_download)

    data.download_ticker("FAKE", start="2020-01-01", end="2020-06-01", cache_dir=str(tmp_path))
    data.download_ticker("FAKE", start="2020-01-01", end="2020-06-01", cache_dir=str(tmp_path), force_refresh=True)
    assert calls["n"] == 2


def test_load_in_sample_slices_exact_window(tmp_path, monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda ticker, start, end, auto_adjust, progress: _synthetic_ohlcv(start, end))

    df = data.load_in_sample("FAKE", cache_dir=str(tmp_path))
    assert df.index.min() >= pd.Timestamp(data.IN_SAMPLE_START)
    assert df.index.max() <= pd.Timestamp(data.IN_SAMPLE_END)
    assert df.index.max().year == 2018


def test_out_of_sample_locked_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda ticker, start, end, auto_adjust, progress: _synthetic_ohlcv(start, end))

    with pytest.raises(RuntimeError):
        data.load_out_of_sample("FAKE", cache_dir=str(tmp_path))

    with pytest.raises(RuntimeError):
        data.load_full_history("FAKE", cache_dir=str(tmp_path))


def test_unlock_out_of_sample_allows_access_and_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda ticker, start, end, auto_adjust, progress: _synthetic_ohlcv(start, end))

    with pytest.warns(UserWarning):
        data.unlock_out_of_sample()

    df = data.load_out_of_sample("FAKE", cache_dir=str(tmp_path))
    assert df.index.min() >= pd.Timestamp(data.OUT_OF_SAMPLE_START)
    assert df.index.max() <= pd.Timestamp(data.OUT_OF_SAMPLE_END)

    full = data.load_full_history("FAKE", cache_dir=str(tmp_path))
    assert full.index.min().year == pd.Timestamp(data.IN_SAMPLE_START).year
    assert full.index.max() >= pd.Timestamp(data.OUT_OF_SAMPLE_START)


def test_load_in_sample_never_requires_unlock(tmp_path, monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda ticker, start, end, auto_adjust, progress: _synthetic_ohlcv(start, end))
    assert data._OOS_UNLOCKED is False
    data.load_in_sample("FAKE", cache_dir=str(tmp_path))  # must not raise
