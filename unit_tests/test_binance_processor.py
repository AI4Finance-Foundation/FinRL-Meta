from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from meta.data_processors.binance import Binance
from meta.data_processors.binance import _local_datetimes_to_utc_ns
from meta.data_processors.binance import _utc_ns_to_local_datetime_index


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
    # BTC: 60 -> 59 after iloc[:-1]; ETH: single-page reversed 60 + dup -> sorted first,
    # then iloc[:-1] drops chronologically latest bar (59) -> 59 + 59 == 118 unique rows
    assert len(df) == 59 + 59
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


def test_utc_ns_to_local_datetime_index_dst_spanning_range(monkeypatch):
    import os
    import time

    # Endpoints are both winter (Jan 1 and Dec 31 -> same standard offset),
    # while July 1 is summer DST (+1h in America/New_York and Europe/London).
    ts_ns = np.array(
        [
            pd.Timestamp("2021-01-01 12:00:00", tz="UTC").value,
            pd.Timestamp("2021-07-01 12:00:00", tz="UTC").value,
            pd.Timestamp("2021-12-31 12:00:00", tz="UTC").value,
        ],
        dtype=np.int64,
    )

    for tz_name, expected_hours in (
        ("America/New_York", [7, 8, 7]),
        ("Europe/London", [12, 13, 12]),
        ("UTC", [12, 12, 12]),
    ):
        di = _utc_ns_to_local_datetime_index(ts_ns, tz=tz_name)
        assert [ts.hour for ts in di] == expected_hours

    # Verify via TZ env var (America/New_York) for both UTC->local and local->UTC roundtrip
    old_tz = os.environ.get("TZ")
    try:
        monkeypatch.setenv("TZ", "America/New_York")
        if hasattr(time, "tzset"):
            time.tzset()
        di_ny = _utc_ns_to_local_datetime_index(ts_ns)
        assert [ts.hour for ts in di_ny] == [7, 8, 7]
        rt_ns = _local_datetimes_to_utc_ns(di_ny)
        np.testing.assert_array_equal(rt_ns, ts_ns)
    finally:
        if old_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", old_tz)
        if hasattr(time, "tzset"):
            time.tzset()


def test_download_data_deduplicates_already_sorted_duplicate_rows(tmp_path):
    b = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    start_ms = int(b.stringify_dates(dt.datetime.strptime("2021-01-01", "%Y-%m-%d")))
    # Already sorted timestamps with an adjacent duplicate at t0 (different close: 100.5 vs 105.0)
    rows = _make_klines(start_ms, 4, 60_000)
    dup_row = list(rows[0])
    dup_row[4] = "105.0"
    rows_with_dup = [rows[0], dup_row, rows[1], rows[2], rows[3]]

    def fake_get(url, params=None):
        resp = MagicMock()
        resp.json.return_value = (
            rows_with_dup if int(params["startTime"]) == start_ms else []
        )
        return resp

    save_csv = str(tmp_path / "sorted_dup.csv")
    with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
        b.download_data(["BTCUSDT"], save_path=save_csv)

    # 5 rows -> iloc[:-1] leaves 4 rows (t0, t0, t1, t2) -> dedup keeping last leaves 3 unique bars (t0@105.0, t1, t2)
    assert len(b.dataframe) == 3
    assert not b.dataframe.duplicated(subset=["time", "tic"]).any()
    assert b.dataframe["close"].iloc[0] == pytest.approx(105.0)


def test_single_page_unsorted_duplicate_klines_sorted_and_deduped():
    b = Binance("binance", "2021-01-01", "2021-01-01", "1m")
    start_ms = 1609459200000
    b.start_time = str(start_ms)
    b.end_time = str(start_ms + 4 * 60_000)
    b.interval = "1m"
    b.limit = 1000

    # Single page returned unsorted with a duplicate timestamp
    k0 = _make_klines(start_ms, 1)[0]
    k1 = _make_klines(start_ms + 60_000, 1)[0]
    k1_dup = _make_klines(start_ms + 60_000, 1)[0]
    k1_dup[4] = "222.0"
    k2 = _make_klines(start_ms + 2 * 60_000, 1)[0]
    single_page = [k2, k0, k1, k1_dup]

    resp = MagicMock()
    resp.json.return_value = single_page
    with patch("meta.data_processors.binance.requests.get", return_value=resp):
        ts_ns, vals = b._fetch_symbol_arrays_utc("BTCUSDT", deduplicate=True)
        df = b.dataframe_with_limit("BTCUSDT")

    assert len(df) == 3
    assert df["time"].is_monotonic_increasing
    assert df["time"].is_unique
    assert vals[1, 3] == pytest.approx(222.0)
    # Last bar chronologically must be k2 (start + 2m), not arbitrary raw last row
    assert ts_ns[-1] == (start_ms + 2 * 60_000) * 1_000_000


def test_klines_to_arrays_invalid_timestamps_filter_ohlcv_synchronously():
    valid_ms = 1609459200000
    mixed = [
        [valid_ms, "100.0", "101.0", "99.0", "100.5", "10.0"],
        ["bad_ts", "200.0", "201.0", "199.0", "200.5", "20.0"],
        [valid_ms + 60_000, "110.0", "111.0", "109.0", "110.5", "30.0"],
    ]
    parsed = Binance._klines_to_arrays(mixed)
    assert parsed is not None
    ts_ns, vals = parsed
    assert ts_ns.shape == (2,)
    assert vals.shape == (2, 6)
    np.testing.assert_allclose(vals[:, 3], [100.5, 110.5])
    np.testing.assert_allclose(vals[:, 5], [10.0, 30.0])

    all_bad = [["bad_ts", "100.0", "101.0", "99.0", "100.5", "10.0"]]
    assert Binance._klines_to_arrays(all_bad) is None


def test_get_binance_bars_local_time_and_override_pagination_no_double_offset(
    monkeypatch, tmp_path
):
    import os
    import time

    start_ms = 1609459200000  # 2021-01-01 00:00:00 UTC

    def fake_get(url, params=None):
        resp = MagicMock()
        st = int(params["startTime"])
        count = 3 if st == start_ms else 2
        resp.json.return_value = _make_klines(st, count, 60_000)
        return resp

    class OverriddenBinance(Binance):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.bars_calls = 0

        def get_binance_bars(self, last_datetime, symbol):
            self.bars_calls += 1
            return super().get_binance_bars(last_datetime, symbol)

    old_tz = os.environ.get("TZ")
    try:
        monkeypatch.setenv("TZ", "America/New_York")
        if hasattr(time, "tzset"):
            time.tzset()
        b = OverriddenBinance("binance", "2021-01-01", "2021-01-02", "1m")
        b.start_time = str(start_ms)
        b.end_time = str(start_ms + 4 * 60_000)
        b.interval = "1m"
        b.limit = 3
        with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
            bars = b.get_binance_bars(str(start_ms), "BTCUSDT")
            assert bars is not None
            # 2021-01-01 00:00:00 UTC in America/New_York (EST) is 2020-12-31 19:00:00
            assert bars["datetime"].iloc[0] == pd.Timestamp("2020-12-31 19:00:00")
            assert b.bars_calls == 1

            # Override fallback path in _fetch_symbol_arrays_utc (must paginate across 2 pages)
            ts_ns, _ = b._fetch_symbol_arrays_utc("BTCUSDT", deduplicate=True)
            assert b.bars_calls == 3
            np.testing.assert_array_equal(
                ts_ns,
                np.array([start_ms + i * 60_000 for i in range(5)], dtype=np.int64)
                * 1_000_000,
            )

            # download_data via overridden get_binance_bars paginates & drops final bar without double-offset
            b_for_dl = OverriddenBinance("binance", "2021-01-01", "2021-01-02", "6h")
            dl_start_ms = int(b_for_dl.stringify_dates(dt.datetime(2021, 1, 1)))
            step_6h_ms = 6 * 3600 * 1000

            def fake_get_6h(url, params=None):
                resp = MagicMock()
                st = int(params["startTime"])
                count = 2 if st <= dl_start_ms + 2 * step_6h_ms else 1
                resp.json.return_value = _make_klines(st, count, step_6h_ms)
                return resp

            out_csv = str(tmp_path / "override.csv")
            with patch(
                "meta.data_processors.binance.requests.get", side_effect=fake_get_6h
            ):
                b_for_dl.download_data(["BTCUSDT"], save_path=out_csv)
            assert b_for_dl.bars_calls == 3
            assert len(b_for_dl.dataframe) == 4
            expected_local = (
                pd.DatetimeIndex(
                    np.array(
                        [dl_start_ms + i * step_6h_ms for i in range(4)], dtype=np.int64
                    )
                    * 1_000_000,
                    tz="UTC",
                )
                .tz_convert("America/New_York")
                .tz_localize(None)
                .strftime("%Y-%m-%d %H:%M:%S")
                .tolist()
            )
            assert b_for_dl.dataframe["time"].tolist() == expected_local
    finally:
        if old_tz is None:
            monkeypatch.delenv("TZ", raising=False)
        else:
            monkeypatch.setenv("TZ", old_tz)
        if hasattr(time, "tzset"):
            time.tzset()


def test_combine_raw_empty_tminus1_preserves_day1(tmp_path):
    day1_ms = int(pd.Timestamp("2021-01-02 00:00:00").value // 1_000_000)
    csv_empty_tminus1 = tmp_path / "day0_empty.csv"
    csv_empty_tminus1.write_text("", encoding="utf-8")

    csv_day1 = tmp_path / "day1.csv"
    pd.DataFrame(
        {
            "id": [1, 2],
            "Price": [30000.0, 30100.0],
            "volume": [1.0, 2.0],
            "f": [1, 2],
            "l": [1, 2],
            "time": [day1_ms + 1_000, day1_ms + 3_000],
            "m": [False, False],
            "b": [True, True],
        }
    ).to_csv(csv_day1, header=False, index=False)

    b = Binance("binance", "2021-01-02", "2021-01-02", "1s")
    combined = b.combine_raw({"BTCUSDT": [str(csv_empty_tminus1), str(csv_day1)]})
    assert len(combined) == 86_400
    assert combined.iloc[0]["volume"] == pytest.approx(0.0)
    assert combined.iloc[1]["open"] == pytest.approx(30000.0)
    assert combined.iloc[3]["close"] == pytest.approx(30100.0)
    assert combined.iloc[-1]["close"] == pytest.approx(30100.0)


def test_add_technical_indicator_none_guard_and_unsorted_input_parity():
    b_none = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    b_none.dataframe = None
    assert b_none.add_technical_indicator(["rsi_6"]) is None

    # Unsorted input vs pre-sorted input must produce identical technical indicators
    ts_list = [f"2021-01-01 00:{i:02d}:00" for i in range(30)]
    closes = [100.0 + (i % 7) * 1.5 - (i % 3) * 0.8 for i in range(30)]
    df_sorted = pd.DataFrame(
        {
            "tic": ["BTCUSDT"] * 30,
            "time": ts_list,
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "adjusted_close": closes,
            "volume": [100.0 + i for i in range(30)],
        }
    )
    df_unsorted = df_sorted.iloc[::-1].reset_index(drop=True)

    b_sorted = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    b_sorted.dataframe = df_sorted.copy()
    res_sorted = b_sorted.add_technical_indicator(["rsi_6", "macd"])

    b_unsorted = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    b_unsorted.dataframe = df_unsorted.copy()
    res_unsorted = b_unsorted.add_technical_indicator(["rsi_6", "macd"])

    pd.testing.assert_frame_equal(res_unsorted, res_sorted)


def test_clean_data_without_tic_column_no_key_error():
    b = Binance("binance", "2021-01-01", "2021-01-02", "1m")
    df_no_tic = pd.DataFrame(
        {
            "time": ["2021-01-01 00:01:00", "2021-01-01 00:00:00"],
            "open": [101.0, 99.0],
            "high": [102.0, 100.0],
            "low": [100.0, 98.0],
            "close": [101.5, 99.5],
            "volume": [10.0, 20.0],
        }
    )
    cleaned = b.clean_data(df_no_tic)
    assert len(cleaned) == 2
    assert "tic" not in cleaned.columns
    assert cleaned["time"].tolist() == ["2021-01-01 00:00:00", "2021-01-01 00:01:00"]
    assert cleaned["close"].tolist() == [99.5, 101.5]


def test_ticks_to_1s_ohlcva_arrays_sorts_intra_second_millisecond_order(tmp_path):
    day1_ms = int(pd.Timestamp("2021-01-02 00:00:00").value // 1_000_000)
    csv_path = tmp_path / "intra_sec.csv"
    # Chronologically: +2_200ms @ 101.0, +2_500ms @ 105.0, +2_800ms @ 103.0,
    # but written out of order inside the same second.
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "Price": [103.0, 101.0, 105.0],
            "volume": [1.0, 2.0, 3.0],
            "f": [1, 2, 3],
            "l": [1, 2, 3],
            "time": [day1_ms + 2_800, day1_ms + 2_200, day1_ms + 2_500],
            "m": [False, False, False],
            "b": [True, True, True],
        }
    ).to_csv(csv_path, header=False, index=False)

    sec_arr, ohlcva = Binance._ticks_to_1s_ohlcva_arrays(str(csv_path))
    assert sec_arr.tolist() == [day1_ms // 1000 + 2]
    assert ohlcva[0, 0] == pytest.approx(101.0)  # open = earliest ms
    assert ohlcva[0, 1] == pytest.approx(105.0)  # high
    assert ohlcva[0, 2] == pytest.approx(101.0)  # low
    assert ohlcva[0, 3] == pytest.approx(103.0)  # close = latest ms
    assert ohlcva[0, 4] == pytest.approx(6.0)


def test_local_datetimes_to_utc_ns_normalizes_us_and_handles_dst_fallback(monkeypatch):
    import datetime as dt
    import os
    import time

    from meta.data_processors.binance import (
        _local_datetimes_to_utc_ns,
        _utc_ns_to_local_datetime_index,
    )

    # 1) Non-nanosecond datetime64[us] must normalize to nanoseconds (not microseconds)
    dt_us = pd.date_range("2021-01-01", periods=2, freq="1min", unit="us")
    ns_from_us = _local_datetimes_to_utc_ns(dt_us, tz=dt.timezone.utc)
    expected_ns = np.array(
        [1609459200_000_000_000, 1609459260_000_000_000], dtype=np.int64
    )
    np.testing.assert_array_equal(ns_from_us, expected_ns)

    # 2) DST fall-back round-trip (America/New_York 2021-11-07 04:00Z..07:00Z)
    dst_utc_ns = np.array(
        [
            int(pd.Timestamp("2021-11-07 04:00:00", tz="UTC").value),
            int(pd.Timestamp("2021-11-07 05:00:00", tz="UTC").value),
            int(pd.Timestamp("2021-11-07 06:00:00", tz="UTC").value),
            int(pd.Timestamp("2021-11-07 07:00:00", tz="UTC").value),
        ],
        dtype=np.int64,
    )
    ny_tz = _resolve_local_tz_for_test("America/New_York")
    local_idx = _utc_ns_to_local_datetime_index(dst_utc_ns, tz=ny_tz)
    roundtrip_ns = _local_datetimes_to_utc_ns(local_idx, tz=ny_tz)
    np.testing.assert_array_equal(roundtrip_ns, dst_utc_ns)

    # Isolated ambiguous timestamp falls back cleanly to ambiguous=True
    isolated_ambig = pd.DatetimeIndex([pd.Timestamp("2021-11-07 01:30:00")])
    fallback_ns = _local_datetimes_to_utc_ns(isolated_ambig, tz=ny_tz)
    assert fallback_ns.shape == (1,)
    assert fallback_ns[0] == int(pd.Timestamp("2021-11-07 05:30:00", tz="UTC").value)

    # 3) Fixed-offset _utc_ns_to_local_datetime_index preserves NaT without underflow
    inat = np.iinfo(np.int64).min
    ts_with_nat = np.array([1609459200_000_000_000, inat], dtype=np.int64)
    est_fixed = dt.timezone(dt.timedelta(hours=-5))
    idx_fixed = _utc_ns_to_local_datetime_index(ts_with_nat, tz=est_fixed)
    assert idx_fixed[0] == pd.Timestamp("2020-12-31 19:00:00")
    assert pd.isna(idx_fixed[1])

    # 4) Override fallback in _fetch_symbol_arrays_utc filters out NaT without iNaT overflow
    b_sub = Binance("binance", "2021-01-01", "2021-01-01", "1m")
    start_ms = 1609459200000
    b_sub.start_time = str(start_ms)
    b_sub.end_time = str(start_ms + 2 * 60_000)
    b_sub.interval = "1m"
    b_sub.limit = 10

    def _fake_override_bars(last_dt, symbol):
        return pd.DataFrame(
            {
                "datetime": pd.DatetimeIndex(
                    [
                        pd.Timestamp("2021-01-01 00:00:00"),
                        pd.NaT,
                        pd.Timestamp("2021-01-01 00:01:00"),
                    ]
                ),
                "open": [100.0, 999.0, 101.0],
                "high": [100.0, 999.0, 101.0],
                "low": [100.0, 999.0, 101.0],
                "close": [100.0, 999.0, 101.0],
                "adjusted_close": [100.0, 999.0, 101.0],
                "volume": [1.0, 999.0, 2.0],
            }
        )

    b_sub.get_binance_bars = _fake_override_bars
    ts_ns, vals = b_sub._fetch_symbol_arrays_utc("BTCUSDT", deduplicate=True)
    assert ts_ns.shape == (2,)
    assert np.all(ts_ns != inat)
    np.testing.assert_allclose(vals[:, 3], [100.0, 101.0])


def _resolve_local_tz_for_test(tz_name: str):
    from meta.data_processors.binance import _dateutil_tz, pytz

    if pytz is not None:
        return pytz.timezone(tz_name)
    if _dateutil_tz is not None:
        return _dateutil_tz.gettz(tz_name)
    raise RuntimeError("No timezone backend available")


def test_download_data_fast_path_deduplicates_before_iloc_minus_one(tmp_path):
    b = Binance("binance", "2021-01-01", "2021-01-01", "1m")
    start_ms = 1609459200000
    b.start_time = str(start_ms)
    b.end_time = str(start_ms + 10 * 60_000)
    b.interval = "1m"
    b.limit = 1000

    # Case 1: duplicate final timestamp [t0, t1, t2, t2] -> dedup to 3 bars, drop t2 -> 2 rows
    k0 = _make_klines(start_ms, 1)[0]
    k0[4] = "100.0"
    k1 = _make_klines(start_ms + 60_000, 1)[0]
    k1[4] = "101.0"
    k2a = _make_klines(start_ms + 2 * 60_000, 1)[0]
    k2a[4] = "102.0"
    k2b = _make_klines(start_ms + 2 * 60_000, 1)[0]
    k2b[4] = "222.0"

    # Case 2: single unique duplicated timestamp [t0, t0] -> dedup to 1 bar, iloc[:-1] -> 0 rows
    s0a = _make_klines(start_ms + 5 * 60_000, 1)[0]
    s0b = _make_klines(start_ms + 5 * 60_000, 1)[0]

    def fake_get(url, params=None):
        resp = MagicMock()
        resp.json.return_value = (
            [k0, k1, k2a, k2b] if params["symbol"] == "BTCUSDT" else [s0a, s0b]
        )
        return resp

    with patch("meta.data_processors.binance.requests.get", side_effect=fake_get):
        b.download_data(["BTCUSDT", "SINGLEUSDT"], save_path=str(tmp_path / "out.csv"))

    assert len(b.dataframe) == 2
    assert b.dataframe["tic"].tolist() == ["BTCUSDT", "BTCUSDT"]
    np.testing.assert_allclose(b.dataframe["close"].to_numpy(), [100.0, 101.0])
