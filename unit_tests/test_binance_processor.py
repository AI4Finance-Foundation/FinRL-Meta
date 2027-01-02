from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from meta.data_processors.binance import Binance


def _make_klines(start_ms: int, count: int, step_ms: int = 60_000):
    return [
        [
            start_ms + i * step_ms,
            str(100.0 + i * 0.1),
            str(101.0 + i * 0.1),
            str(99.0 + i * 0.1),
            str(100.5 + i * 0.1),
            str(1000.0 + i),
            start_ms + (i + 1) * step_ms - 1,
            "100000.0",
            50,
            "500.0",
            "50000.0",
            "0",
        ]
        for i in range(count)
    ]


def test_single_row_kline_response_and_empty_response_no_crash():
    b = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    b.start_time = str(1609459200000)
    b.end_time = str(1609459200000 + 5 * 60_000)
    b.interval = "1m"
    b.limit = 1000

    # Single-row first page followed by empty second page (previously raised KeyError: 1)
    calls = [0]

    def fake_get(url, params=None):
        calls[0] += 1
        resp = MagicMock()
        resp.json.return_value = _make_klines(1609459200000, 1) if calls[0] == 1 else []
        return resp

    with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
        df_single = b.dataframe_with_limit("BTCUSDT")
    assert len(df_single) == 1
    assert list(df_single.columns) == [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjusted_close",
    ]
    assert b.time_diff == dt.timedelta(minutes=1)

    # Completely empty response (previously raised KeyError: 'datetime')
    resp_empty = MagicMock()
    resp_empty.json.return_value = []
    with patch("meta.data_processors.binance.requests.get", return_value=resp_empty):
        df_empty = b.dataframe_with_limit("BTCUSDT")
    assert df_empty.empty
    assert list(df_empty.columns) == [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjusted_close",
    ]


def test_unsorted_duplicate_klines_and_pagination_deduplication():
    b = Binance("binance", "2021-01-01", "2021-01-01", "1m")
    start_ms = 1609459200000
    b.start_time = str(start_ms)
    b.end_time = str(start_ms + 5 * 60_000)
    b.interval = "1m"
    b.limit = 4

    # Page 1 has out-of-order timestamps; Page 2 overlaps timestamp 2 & 3 and stops at 5
    page1 = [
        _make_klines(start_ms + 2 * 60_000, 1)[0],
        _make_klines(start_ms, 1)[0],
        _make_klines(start_ms + 1 * 60_000, 1)[0],
    ]
    page2 = _make_klines(start_ms + 2 * 60_000, 3)

    def fake_get(url, params=None):
        resp = MagicMock()
        st = int(params["startTime"])
        resp.json.return_value = page1 if st == start_ms else page2
        return resp

    with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
        df = b.dataframe_with_limit("BTCUSDT")

    assert len(df) == 5
    assert df["time"].is_monotonic_increasing
    assert df["time"].is_unique


def test_get_newest_bars_pandas2_and_short_limit():
    b = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    # First ticker returns fewer rows than limit (3 < 1000), second returns empty
    resp1 = MagicMock()
    resp1.json.return_value = _make_klines(1609459200000, 3)
    resp2 = MagicMock()
    resp2.json.return_value = []

    with patch("meta.data_processors.binance.requests.get", side_effect=[resp1, resp2]):
        merged = b.get_newest_bars(["BTCUSDT", "EMPTYUSDT"], "1m", limit=1000)

    assert merged is not None
    assert len(merged) == 3
    assert (merged["tic"] == "BTCUSDT").all()
    assert "time" in merged.columns


def test_download_clean_and_add_technical_indicator_offline(tmp_path):
    b = Binance("binance", "2021-01-01", "2021-01-01", "1m")
    start_ms = int(b.stringify_dates(dt.datetime(2021, 1, 1)))

    def fake_get(url, params=None):
        resp = MagicMock()
        sym = params["symbol"]
        st = int(params["startTime"])
        if st == start_ms:
            rows = _make_klines(start_ms, 60, 60_000)
            if sym == "ETHUSDT":
                # Inject an overlapping duplicate bar and an out-of-order bar
                rows = list(reversed(rows))
                rows.append(rows[10])
        else:
            rows = []
        resp.json.return_value = rows
        return resp

    save_csv = str(tmp_path / "out.csv")
    with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
        b.download_data(["BTCUSDT", "ETHUSDT"], save_path=save_csv)

    df = b.dataframe
    assert list(df.columns) == [
        "tic",
        "time",
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
    ]
    # BTC: 60 -> 59 after iloc[:-1]; ETH: reversed 60 + 1 duplicate at tail -> 60 after iloc[:-1] & dedup
    assert len(df) == 59 + 60
    assert not df.duplicated(subset=["time", "tic"]).any()

    # Vectorized technical indicators without cross-ticker contamination
    df_ind = b.add_technical_indicator(["rsi_6", "macd"], select_stockstats_talib=0)
    assert "rsi_6" in df_ind.columns
    assert "macd" in df_ind.columns
    assert df_ind["rsi_6"].notna().all()


def test_clean_data_handles_empty_nonfinite_and_dedup():
    b = Binance("binance", "2021-01-01", "2021-01-02", "1d")
    # Empty dataframe should not crash
    cleaned_empty = b.clean_data(pd.DataFrame())
    assert cleaned_empty.empty
    assert list(cleaned_empty.columns) == [
        "tic",
        "time",
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
    ]

    raw = pd.DataFrame(
        {
            "datetime": [
                "2021-01-01 00:01:00",
                "2021-01-01 00:00:00",
                "2021-01-01 00:01:00",
            ],
            "tic": ["BTCUSDT", "BTCUSDT", "BTCUSDT"],
            "open": [100.0, 99.0, 101.0],
            "high": [102.0, 100.0, 103.0],
            "low": [98.0, 97.0, 99.0],
            "close": [101.0, 99.5, 102.5],
            "volume": [np.inf, 50.0, 75.0],  # first 00:01 row dropped due to inf volume
        }
    )
    cleaned = b.clean_data(raw)
    assert len(cleaned) == 2
    assert cleaned["time"].tolist() == ["2021-01-01 00:00:00", "2021-01-01 00:01:00"]
    assert cleaned["close"].tolist() == [99.5, 102.5]
    assert cleaned["adjusted_close"].tolist() == [99.5, 102.5]


def test_combine_raw_pandas2_vectorized_1s_grid_and_ffill(tmp_path):
    # Construct T-1 warm-up day CSV + Day T CSV (starting at 00:00:02 with duplicate second)
    day0_ms = int(pd.Timestamp("2021-01-01 00:00:00").value // 1_000_000)
    day1_ms = int(pd.Timestamp("2021-01-02 00:00:00").value // 1_000_000)

    # T-1 warm-up day: ticks at 00:00:00 and 23:59:59.400 (sub-second!)
    csv0 = tmp_path / "btc_day0.csv"
    pd.DataFrame(
        {
            "id": [1, 2],
            "Price": [29000.0, 29500.0],
            "volume": [1.0, 2.0],
            "f": [1, 2],
            "l": [1, 2],
            "time": [day0_ms, day0_ms + 86_399_400],
            "m": [False, False],
            "b": [True, True],
        }
    ).to_csv(csv0, header=False, index=False)

    # Day T: ticks at 00:00:02 (two ticks in same second) and 00:00:05
    csv1 = tmp_path / "btc_day1.csv"
    pd.DataFrame(
        {
            "id": [3, 4, 5],
            "Price": [29600.0, 29800.0, 29750.0],
            "volume": [0.5, 1.5, 0.25],
            "f": [3, 4, 5],
            "l": [3, 4, 5],
            "time": [
                day1_ms + 2_000,
                day1_ms + 2_500,
                day1_ms + 5_000,
            ],
            "m": [False, False, False],
            "b": [True, True, True],
        }
    ).to_csv(csv1, header=False, index=False)

    # ETH has an empty CSV (must be skipped gracefully)
    csv_empty = tmp_path / "eth_empty.csv"
    csv_empty.write_text("", encoding="utf-8")

    b = Binance("binance", "2021-01-02", "2021-01-02", "1s")
    combined = b.combine_raw(
        {"BTCUSDT": [str(csv0), str(csv1)], "ETHUSDT": [str(csv_empty)]}
    )

    assert len(combined) == 86_400
    assert list(combined.columns) == ["open", "high", "low", "close", "volume", "tic"]
    assert (combined["tic"] == "BTCUSDT").all()
    # 00:00:00 and 00:00:01 carry forward T-1 23:59:59 close (29500.0) with 0.0 volume
    assert combined.iloc[0]["close"] == pytest.approx(29500.0)
    assert combined.iloc[0]["volume"] == pytest.approx(0.0)
    assert combined.iloc[1]["close"] == pytest.approx(29500.0)
    assert combined.iloc[1]["volume"] == pytest.approx(0.0)
    # 00:00:02 aggregates both ticks in that second
    assert combined.iloc[2]["open"] == pytest.approx(29600.0)
    assert combined.iloc[2]["high"] == pytest.approx(29800.0)
    assert combined.iloc[2]["low"] == pytest.approx(29600.0)
    assert combined.iloc[2]["close"] == pytest.approx(29800.0)
    assert combined.iloc[2]["volume"] == pytest.approx(2.0)
    # 00:00:03 and 00:00:04 forward-fill OHLC from 00:00:02 with 0.0 volume
    assert combined.iloc[3]["close"] == pytest.approx(29800.0)
    assert combined.iloc[3]["volume"] == pytest.approx(0.0)
    assert combined.iloc[4]["close"] == pytest.approx(29800.0)
    assert combined.iloc[4]["volume"] == pytest.approx(0.0)
    # 00:00:05 updates close
    assert combined.iloc[5]["close"] == pytest.approx(29750.0)
    assert combined.iloc[-1]["close"] == pytest.approx(29750.0)

    # Also verify clean_data works on 1s combine_raw output
    cleaned_1s = b.clean_data(combined)
    assert len(cleaned_1s) == 86_400
    assert "time" in cleaned_1s.columns
    assert "adjusted_close" in cleaned_1s.columns


def test_clean_data_handles_pandas_nullable_float64_and_int64_with_pd_na():
    b = Binance("binance", "2021-01-01", "2021-01-02", "1d")
    raw = pd.DataFrame(
        {
            "date": ["2021-01-01", "2021-01-02", "2021-01-03"],
            "tic": ["BTCUSDT", "BTCUSDT", "BTCUSDT"],
            "open": pd.array([100, pd.NA, 105], dtype="Int64"),
            "high": pd.array([102.0, 103.0, 108.0], dtype="Float64"),
            "low": pd.array([99.0, 98.0, 104.0], dtype="Float64"),
            "close": pd.array([101.0, 102.0, 107.0], dtype="Float64"),
            "volume": pd.array([1000, 2000, pd.NA], dtype="Int64"),
        }
    )
    cleaned = b.clean_data(raw)
    # Rows 1 (pd.NA open) and 2 (pd.NA volume) must be dropped without TypeError
    assert len(cleaned) == 1
    assert cleaned["time"].iloc[0] == "2021-01-01"
    assert cleaned["close"].iloc[0] == pytest.approx(101.0)
    assert cleaned["adjusted_close"].iloc[0] == pytest.approx(101.0)


def test_combine_raw_unsorted_ticks_and_download_without_content_length(
    tmp_path, monkeypatch
):
    import io
    import zipfile

    day0_ms = int(pd.Timestamp("2021-01-01 00:00:00").value // 1_000_000)
    day1_ms = int(pd.Timestamp("2021-01-02 00:00:00").value // 1_000_000)

    # Unsorted ticks on Day T (00:00:05 appears before 00:00:02)
    csv0 = tmp_path / "btc_day0.csv"
    pd.DataFrame(
        {
            "id": [1],
            "Price": [100.0],
            "volume": [1.0],
            "f": [1],
            "l": [1],
            "time": [day0_ms + 86_399_000],
            "m": [False],
            "b": [True],
        }
    ).to_csv(csv0, header=False, index=False)

    csv1 = tmp_path / "btc_day1.csv"
    pd.DataFrame(
        {
            "id": [2, 3],
            "Price": [105.0, 102.0],
            "volume": [0.4, 0.6],
            "f": [2, 3],
            "l": [2, 3],
            "time": [day1_ms + 5_000, day1_ms + 2_000],
            "m": [False, False],
            "b": [True, True],
        }
    ).to_csv(csv1, header=False, index=False)

    b = Binance("binance", "2021-01-02", "2021-01-02", "1s")
    combined = b.combine_raw({"BTCUSDT": [str(csv0), str(csv1)]})
    assert combined.iloc[0]["close"] == pytest.approx(100.0)
    assert combined.iloc[2]["close"] == pytest.approx(102.0)
    assert combined.iloc[5]["close"] == pytest.approx(105.0)

    # download_n_unzip_file when server omits Content-Length header
    monkeypatch.chdir(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sample.csv", "1,100.0,1.0,1,1,1609459200000,false,true\n")
    payload = buf.getvalue()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def getheader(self, name):
            return None

    with patch(
        "meta.data_processors.binance.urllib.request.urlopen",
        return_value=_FakeResp(payload),
    ):
        paths = b.download_n_unzip_file("data/", "sample.zip")
    assert len(paths) == 1
    assert paths[0].endswith("sample.csv")
