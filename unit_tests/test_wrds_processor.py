import numpy as np
import pandas as pd
import pytest

from meta.data_processors import wrds as wrds_mod
from meta.data_processors.wrds import Wrds


def _make_offline_wrds():
    return Wrds(
        data_source="wrds",
        start_date="2021-01-04",
        end_date="2021-01-05",
        time_interval="60",
        if_offline=True,
    )


def test_clean_data_matches_reference_and_drops_1600():
    times = pd.date_range("2021-01-04 09:30:00", periods=6, freq="min")
    t1600 = pd.Timestamp("2021-01-04 16:00:00")
    df = pd.DataFrame(
        {
            "time": [
                times[0],
                times[1],
                times[3],
                times[5],
                t1600,
                times[0],
                times[2],
                times[4],
                t1600,
            ],
            "open": [10.0, 11.0, 13.0, 15.0, 99.0, 20.0, 22.0, 24.0, 88.0],
            "high": [10.5, 11.5, 13.5, 15.5, 99.5, 20.5, 22.5, 24.5, 88.5],
            "low": [9.5, 10.5, 12.5, 14.5, 98.5, 19.5, 21.5, 23.5, 87.5],
            "close": [10.2, 11.2, 13.2, 15.2, 99.2, 20.2, 22.2, 24.2, 88.2],
            "volume": [100.0, 200.0, 300.0, 400.0, 50.0, 150.0, 250.0, 350.0, 50.0],
            "tic": [
                "AAPL",
                "AAPL",
                "AAPL",
                "AAPL",
                "AAPL",
                "MSFT",
                "MSFT",
                "MSFT",
                "MSFT",
            ],
        }
    )
    proc = _make_offline_wrds()
    proc.dataframe = df
    proc.clean_data()
    out = proc.dataframe

    assert len(out) == 12
    assert not out.isna().any().any()
    assert t1600 not in set(out["time"])

    aapl = out[out["tic"] == "AAPL"].reset_index(drop=True)
    assert list(aapl["time"]) == list(times)
    # Row 2 missing -> forward-filled from row 1 close (11.2) with volume 0
    assert np.isclose(aapl.loc[2, "close"], 11.2)
    assert np.isclose(aapl.loc[2, "open"], 11.2)
    assert np.isclose(aapl.loc[2, "high"], 11.2)
    assert np.isclose(aapl.loc[2, "low"], 11.2)
    assert aapl.loc[2, "volume"] == 0.0
    # Row 4 missing -> forward-filled from row 3 close (13.2)
    assert np.isclose(aapl.loc[4, "close"], 13.2)
    assert aapl.loc[4, "volume"] == 0.0

    msft = out[out["tic"] == "MSFT"].reset_index(drop=True)
    # Row 1 missing -> forward-filled from row 0 close (20.2)
    assert np.isclose(msft.loc[1, "close"], 20.2)
    assert np.isclose(msft.loc[3, "close"], 22.2)
    assert np.isclose(msft.loc[5, "close"], 24.2)


def test_clean_data_leading_missing_no_wraparound_and_all_missing():
    times = pd.date_range("2021-01-04 09:30:00", periods=3, freq="min")
    df = pd.DataFrame(
        {
            "time": [times[2], times[0], times[1]],
            "open": [50.0, 0.0, 0.0],
            "high": [51.0, 0.0, 0.0],
            "low": [49.0, 0.0, 0.0],
            "close": [50.5, 0.0, 0.0],
            "volume": [100.0, 0.0, 0.0],
            "tic": ["AAA", "BBB", "BBB"],
        }
    )
    proc = _make_offline_wrds()
    proc.dataframe = df
    proc.clean_data()
    out = proc.dataframe

    # AAA has missing t=0, t=1 -> must backfill from AAA's own first valid close (50.5),
    # NOT wrap around to BBB's last row!
    aaa = out[out["tic"] == "AAA"].reset_index(drop=True)
    assert np.allclose(aaa["close"].to_numpy(), [50.5, 50.5, 50.5])
    assert aaa.loc[0, "volume"] == 0.0
    assert aaa.loc[2, "volume"] == 100.0

    # BBB has all zero-volume rows -> fills cleanly with 0.0 without crashing
    bbb = out[out["tic"] == "BBB"].reset_index(drop=True)
    assert np.allclose(bbb[["open", "high", "low", "close", "volume"]].to_numpy(), 0.0)


def test_clean_data_string_timestamps_and_empty():
    proc = _make_offline_wrds()
    proc.dataframe = pd.DataFrame(
        columns=["time", "open", "high", "low", "close", "volume", "tic"]
    )
    proc.clean_data()
    assert proc.dataframe.empty
    assert list(proc.dataframe.columns) == [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tic",
    ]

    proc.dataframe = pd.DataFrame(
        {
            "time": [
                "2021-01-04 09:30:00",
                "2021-01-04 16:00:00",
                "2021-01-04 09:31:00",
            ],
            "open": [10.0, 99.0, 12.0],
            "high": [10.5, 99.5, 12.5],
            "low": [9.5, 98.5, 11.5],
            "close": [10.2, 99.2, 12.2],
            "volume": [100.0, 50.0, 200.0],
            "tic": ["AAPL", "AAPL", "MSFT"],
        }
    )
    proc.clean_data()
    out = proc.dataframe
    assert len(out) == 4
    assert "2021-01-04 16:00:00" not in set(out["time"])


def test_preprocess_to_ohlcv_mixed_timestamps_and_pandas2():
    raw = pd.DataFrame(
        {
            "date": ["2021-01-04"] * 6,
            "time_m": [
                "09:30:00.500000",
                "09:30:45",
                "09:31:10.123456",
                "09:30:05",
                "09:30:50.000001",
                "09:31:20",
            ],
            "sym_root": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
            "size": [10.0, 20.0, 30.0, 5.0, 15.0, 25.0],
            "price": [100.0, 102.0, 101.0, 200.0, 204.0, 202.0],
        }
    )
    proc = _make_offline_wrds()
    out = proc.preprocess_to_ohlcv(raw, time_interval="60S")

    assert list(out.columns) == [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tic",
    ]
    assert len(out) == 4
    aapl = out[out["tic"] == "AAPL"].reset_index(drop=True)
    assert np.isclose(aapl.loc[0, "open"], 100.0)
    assert np.isclose(aapl.loc[0, "high"], 102.0)
    assert np.isclose(aapl.loc[0, "low"], 100.0)
    assert np.isclose(aapl.loc[0, "close"], 102.0)
    assert np.isclose(aapl.loc[0, "volume"], 30.0)
    assert np.isclose(aapl.loc[1, "volume"], 30.0)

    msft = out[out["tic"] == "MSFT"].reset_index(drop=True)
    assert np.isclose(msft.loc[0, "volume"], 20.0)
    assert np.isclose(msft.loc[1, "volume"], 25.0)


def test_download_data_single_concat_and_empty_error(tmp_path, monkeypatch):
    proc = _make_offline_wrds()
    monkeypatch.setattr(
        proc, "get_trading_days", lambda s, e: ["2021-01-04", "2021-01-05"]
    )
    monkeypatch.setattr(proc, "save_data", lambda path: None)

    day1 = pd.DataFrame(
        {
            "date": ["2021-01-04"],
            "time_m": ["09:30:00.000000"],
            "sym_root": ["AAPL"],
            "size": [100.0],
            "price": [130.0],
        }
    )
    day2 = pd.DataFrame(
        {
            "date": ["2021-01-05"],
            "time_m": ["09:30:00"],
            "sym_root": ["AAPL"],
            "size": [200.0],
            "price": [132.0],
        }
    )
    calls = iter([(day1, False), (day2, False)])
    monkeypatch.setattr(proc, "data_fetch_wrds", lambda *args, **kwargs: next(calls))

    proc.download_data(["AAPL"], save_path=str(tmp_path / "out.csv"))
    assert len(proc.dataframe) == 2
    assert list(proc.dataframe["close"]) == [130.0, 132.0]

    # All days empty -> raises ValueError
    monkeypatch.setattr(proc, "data_fetch_wrds", lambda *args, **kwargs: (None, True))
    with pytest.raises(ValueError, match="Empty Data"):
        proc.download_data(["AAPL"], save_path=str(tmp_path / "out.csv"))


def test_missing_wrds_dependency_raises_module_not_found(monkeypatch):
    monkeypatch.setattr(wrds_mod, "wrds", None)
    proc = _make_offline_wrds()
    assert proc.start_date == "2021-01-04"
    with pytest.raises(ModuleNotFoundError, match="wrds"):
        Wrds("wrds", "2021-01-04", "2021-01-05", "60", if_offline=False)


def test_parse_wrds_timestamps_whole_and_fractional_fast_paths(monkeypatch):
    dates_whole = pd.Series(["2021-01-04", "2021-01-04", "2021-01-05"])
    times_whole = pd.Series(["09:30:00", "09:31:00", "15:59:00"])
    seen_formats = []
    orig_to_datetime = pd.to_datetime

    def spy_to_datetime(arg, *args, **kwargs):
        seen_formats.append(kwargs.get("format"))
        return orig_to_datetime(arg, *args, **kwargs)

    monkeypatch.setattr(wrds_mod.pd, "to_datetime", spy_to_datetime)
    parsed_whole = wrds_mod._parse_wrds_timestamps(dates_whole, times_whole)
    assert seen_formats[-1] == "%Y-%m-%d %H:%M:%S"
    assert list(parsed_whole) == [
        pd.Timestamp("2021-01-04 09:30:00"),
        pd.Timestamp("2021-01-04 09:31:00"),
        pd.Timestamp("2021-01-05 15:59:00"),
    ]

    dates_frac = pd.Series(["2021-01-04", "2021-01-04"])
    times_frac = pd.Series(["09:30:00.250000", "09:30:01.500000"])
    parsed_frac = wrds_mod._parse_wrds_timestamps(dates_frac, times_frac)
    assert seen_formats[-1] == "%Y-%m-%d %H:%M:%S.%f"
    assert parsed_frac.iloc[0] == pd.Timestamp("2021-01-04 09:30:00.250000")


def test_clean_data_tz_aware_dst_and_microsecond_resolution():
    # DST-spanning tz-aware timestamps (America/New_York across 2021-03-14 spring-forward)
    times_ny = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-03-12 09:30:00", tz="America/New_York"),
            pd.Timestamp("2021-03-12 16:00:00", tz="America/New_York"),
            pd.Timestamp("2021-03-15 09:30:00", tz="America/New_York"),
            pd.Timestamp("2021-03-15 16:00:00", tz="America/New_York"),
        ]
    )
    df_ny = pd.DataFrame(
        {
            "time": times_ny,
            "open": [100.0, 999.0, 102.0, 999.0],
            "high": [101.0, 999.0, 103.0, 999.0],
            "low": [99.0, 999.0, 101.0, 999.0],
            "close": [100.5, 999.0, 102.5, 999.0],
            "volume": [50.0, 10.0, 60.0, 10.0],
            "tic": ["AAPL"] * 4,
        }
    )
    proc = _make_offline_wrds()
    proc.dataframe = df_ny
    proc.clean_data()
    out_ny = proc.dataframe

    assert isinstance(out_ny["time"].dtype, pd.DatetimeTZDtype)
    assert str(out_ny["time"].dt.tz) == "America/New_York"
    assert len(out_ny) == 2
    assert list(out_ny["time"].dt.hour) == [9, 9]
    assert np.allclose(out_ny["close"].to_numpy(), [100.5, 102.5])

    # datetime64[us] resolution (pandas 3.0 default) must filter 16:00:00 cleanly
    times_us = pd.date_range("2021-01-04 15:59:00", periods=3, freq="1min").astype(
        "datetime64[us]"
    )
    df_us = pd.DataFrame(
        {
            "time": times_us,
            "open": [10.0, 99.0, 12.0],
            "high": [10.5, 99.5, 12.5],
            "low": [9.5, 98.5, 11.5],
            "close": [10.2, 99.2, 12.2],
            "volume": [100.0, 50.0, 200.0],
            "tic": ["AAPL", "AAPL", "AAPL"],
        }
    )
    proc.dataframe = df_us
    proc.clean_data()
    out_us = proc.dataframe
    assert len(out_us) == 2
    assert pd.Timestamp("2021-01-04 16:00:00") not in set(out_us["time"])
    assert np.allclose(out_us["close"].to_numpy(), [10.2, 12.2])

    # Fractional 16:00:00.500000 must be retained while 16:00:00.000000 is dropped
    # for both datetime64[us] and tz-aware series.
    times_us_frac = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-01-04 15:59:00"),
            pd.Timestamp("2021-01-04 16:00:00"),
            pd.Timestamp("2021-01-04 16:00:00.500000"),
            pd.Timestamp("2021-01-04 16:01:00"),
        ]
    ).astype("datetime64[us]")
    df_us_frac = pd.DataFrame(
        {
            "time": times_us_frac,
            "open": [10.0, 99.0, 11.0, 12.0],
            "high": [10.5, 99.5, 11.5, 12.5],
            "low": [9.5, 98.5, 10.5, 11.5],
            "close": [10.2, 99.2, 11.2, 12.2],
            "volume": [100.0, 50.0, 150.0, 200.0],
            "tic": ["AAPL"] * 4,
        }
    )
    proc.dataframe = df_us_frac
    proc.clean_data()
    out_us_frac = proc.dataframe
    assert len(out_us_frac) == 3
    assert pd.Timestamp("2021-01-04 16:00:00") not in set(out_us_frac["time"])
    assert pd.Timestamp("2021-01-04 16:00:00.500000") in set(out_us_frac["time"])
    assert np.allclose(out_us_frac["close"].to_numpy(), [10.2, 11.2, 12.2])

    times_tz_frac = pd.DatetimeIndex(
        [
            pd.Timestamp("2021-01-04 15:59:00", tz="America/New_York"),
            pd.Timestamp("2021-01-04 16:00:00", tz="America/New_York"),
            pd.Timestamp("2021-01-04 16:00:00.500000", tz="America/New_York"),
            pd.Timestamp("2021-01-04 16:01:00", tz="America/New_York"),
        ]
    )
    df_tz_frac = pd.DataFrame(
        {
            "time": times_tz_frac,
            "open": [10.0, 99.0, 11.0, 12.0],
            "high": [10.5, 99.5, 11.5, 12.5],
            "low": [9.5, 98.5, 10.5, 11.5],
            "close": [10.2, 99.2, 11.2, 12.2],
            "volume": [100.0, 50.0, 150.0, 200.0],
            "tic": ["AAPL"] * 4,
        }
    )
    proc.dataframe = df_tz_frac
    proc.clean_data()
    out_tz_frac = proc.dataframe
    assert len(out_tz_frac) == 3
    assert pd.Timestamp("2021-01-04 16:00:00", tz="America/New_York") not in set(
        out_tz_frac["time"]
    )
    assert pd.Timestamp("2021-01-04 16:00:00.500000", tz="America/New_York") in set(
        out_tz_frac["time"]
    )
    assert np.allclose(out_tz_frac["close"].to_numpy(), [10.2, 11.2, 12.2])


def test_clean_data_rejects_missing_time_or_ticker_keys():
    base = pd.DataFrame(
        {
            "time": pd.date_range("2021-01-04 09:30:00", periods=3, freq="1min"),
            "open": [10.0, 11.0, 12.0],
            "high": [10.5, 11.5, 12.5],
            "low": [9.5, 10.5, 11.5],
            "close": [10.2, 11.2, 12.2],
            "volume": [100.0, 200.0, 300.0],
            "tic": ["AAPL", "AAPL", "AAPL"],
        }
    )
    proc = _make_offline_wrds()

    df_nat = base.copy()
    df_nat.loc[0, "time"] = pd.NaT
    proc.dataframe = df_nat
    with pytest.raises(ValueError, match="time"):
        proc.clean_data()

    df_nan_tic = base.copy()
    df_nan_tic.loc[0, "tic"] = np.nan
    proc.dataframe = df_nan_tic
    with pytest.raises(ValueError, match="tic"):
        proc.clean_data()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("60S", "60s"),
        ("1S", "1s"),
        ("S", "s"),
        ("1T", "1min"),
        ("T", "min"),
        ("1Min", "1min"),
        ("Min", "min"),
        ("1H", "1h"),
        ("H", "h"),
        ("5min", "5min"),
    ],
)
def test_normalize_resample_freq_aliases(raw, expected):
    assert wrds_mod._normalize_resample_freq(raw) == expected
