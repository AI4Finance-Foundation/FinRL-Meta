import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta.config import TIME_ZONE_JAKARTA
from meta.config import TIME_ZONE_PARIS
from meta.config import TIME_ZONE_USEASTERN
from meta.config_tickers import CAC_40_TICKER
from meta.config_tickers import LQ45_TICKER
from meta.data_processors._base import DataSource
from meta.data_processors._base import _Base
from meta.data_processors._base import calc_time_zone


def _make_processor(data_source=DataSource.yahoofinance):
    return _Base(
        data_source=data_source,
        start_date="2021-01-01",
        end_date="2021-01-10",
        time_interval="1d",
    )


def _ohlcv_frame(dates, tics, close_start=100.0):
    rows = []
    idx = 0
    for dt in dates:
        for tic in tics:
            price = close_start + idx * 0.5
            rows.append(
                {
                    "date": dt,
                    "tic": tic,
                    "open": price,
                    "high": price + 1.0,
                    "low": price - 1.0,
                    "close": price,
                    "volume": 1000.0,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_base_module_imports_without_talib(monkeypatch):
    base_path = (
        Path(__file__).resolve().parents[1] / "meta" / "data_processors" / "_base.py"
    )
    monkeypatch.setitem(sys.modules, "talib", None)
    spec = importlib.util.spec_from_file_location("_test_base_no_talib", str(base_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    proc = module._Base(
        data_source=module.DataSource.fxmacrodata,
        start_date="2021-01-01",
        end_date="2021-01-10",
        time_interval="1d",
    )
    proc.dataframe = _ohlcv_frame(["2021-01-01", "2021-01-02"], ["EURUSD"])
    proc.clean_data()
    with pytest.raises(ImportError, match="talib"):
        proc.add_technical_indicator(
            ["macd"], select_stockstats_talib=module.IndicatorLib.TALIB
        )


def test_save_data_supports_bare_filename_and_directory_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    proc = _make_processor()
    proc.dataframe = pd.DataFrame(
        {"tic": ["AAPL"], "time": ["2021-01-01"], "close": [100.0]}
    )

    # Bare filename in current working directory previously failed with FileNotFoundError("")
    proc.save_data("bare_output.csv")
    assert (tmp_path / "bare_output.csv").exists()

    # Directory without trailing slash
    proc.save_data(str(tmp_path / "nested_dir"))
    assert (tmp_path / "nested_dir" / "dataset.csv").exists()

    # Directory whose parent contains ".csv" substring should not be treated as a CSV file
    proc.save_data(str(tmp_path / "dir.csv_cache"))
    assert (tmp_path / "dir.csv_cache" / "dataset.csv").exists()

    with pytest.raises(ValueError):
        proc.save_data("")


def test_calc_time_zone_matches_cac40_lq45_and_empty_list():
    assert calc_time_zone([CAC_40_TICKER[0]], TIME_ZONE_USEASTERN, 0) == TIME_ZONE_PARIS
    assert calc_time_zone([LQ45_TICKER[0]], TIME_ZONE_USEASTERN, 0) == TIME_ZONE_JAKARTA
    assert calc_time_zone([], "Asia/Tokyo", 1) == "Asia/Tokyo"
    assert calc_time_zone([], TIME_ZONE_USEASTERN, 0) == TIME_ZONE_USEASTERN


def test_calculate_turbulence_handles_short_series_and_unsorted_dates():
    proc = _make_processor()
    dates = (
        pd.date_range("2021-01-01", periods=10, freq="D").strftime("%Y-%m-%d").tolist()
    )
    df = _ohlcv_frame(dates, ["AAPL", "MSFT"])
    proc.dataframe = df
    proc.clean_data()

    # Unsorted dataframe should still align turbulence to sorted pivot dates
    proc.dataframe = proc.dataframe.sample(frac=1.0, random_state=42).reset_index(
        drop=True
    )
    turb = proc.calculate_turbulence(time_period=252)
    assert list(turb.columns) == ["time", "turbulence"]
    assert len(turb) == 10
    assert list(turb["time"]) == sorted(dates)
    assert (turb["turbulence"] == 0).all()


def test_calculate_turbulence_handles_all_nan_window():
    proc = _make_processor()
    dates = (
        pd.date_range("2021-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    )
    rows = []
    for dt in dates:
        rows.append(
            {
                "tic": "AAPL",
                "time": dt,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "adjusted_close": 100.0,
                "volume": 1000.0,
            }
        )
        # Missing MSFT for most dates so a rolling window can have all-NaN columns
        if dt == dates[-1]:
            rows.append(
                {
                    "tic": "MSFT",
                    "time": dt,
                    "open": 200.0,
                    "high": 201.0,
                    "low": 199.0,
                    "close": 200.0,
                    "adjusted_close": 200.0,
                    "volume": 1000.0,
                }
            )
    proc.dataframe = pd.DataFrame(rows)
    turb = proc.calculate_turbulence(time_period=2)
    assert len(turb) == len(dates)
    assert np.isfinite(turb["turbulence"].astype(float)).all()


def test_calculate_turbulence_computes_values_after_warmup():
    proc = _make_processor()
    rng = np.random.default_rng(123)
    dates = (
        pd.date_range("2021-01-01", periods=20, freq="D").strftime("%Y-%m-%d").tolist()
    )
    aapl = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=len(dates)))
    msft = 200.0 + np.cumsum(rng.normal(0.0, 1.5, size=len(dates)))
    rows = []
    for dt, p1, p2 in zip(dates, aapl, msft):
        rows.append({"tic": "AAPL", "time": dt, "close": float(p1)})
        rows.append({"tic": "MSFT", "time": dt, "close": float(p2)})
    proc.dataframe = pd.DataFrame(rows)
    turb = proc.calculate_turbulence(time_period=5)
    assert len(turb) == 20
    assert (turb["turbulence"].iloc[:5] == 0).all()
    # First 2 post-warmup observations stay 0; later observations should produce positive turbulence
    assert (turb["turbulence"].iloc[5:7] == 0).all()
    assert (turb["turbulence"].iloc[7:] > 0).any()


def test_add_vix_unsupported_source_preserves_dataframe_and_df_to_array():
    proc = _make_processor(data_source=DataSource.binance)
    original_df = _ohlcv_frame(["2021-01-01", "2021-01-02"], ["BTCUSDT"])
    proc.dataframe = original_df.copy()

    # Unsupported source must not raise UnboundLocalError or corrupt dataframe
    result = proc.add_vix()
    assert result is None
    pd.testing.assert_frame_equal(proc.dataframe, original_df)

    # df_to_array with if_vix=True when vix column is absent (issue #191)
    proc.dataframe["macd"] = 0.5
    price_array, tech_array, risk_array = proc.df_to_array(["macd"], if_vix=True)
    assert price_array.shape == (2, 1)
    assert tech_array.shape == (2, 1)
    assert risk_array is None


def test_fillna_avoids_deprecated_method_kwarg(monkeypatch):
    proc = _make_processor()
    proc.dataframe = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
            "time": ["2021-01-01", "2021-01-02", "2021-01-03"] * 2,
            "open": [100.0, np.nan, 102.0, np.nan, 200.0, np.nan],
            "high": [101.0, np.nan, 103.0, np.nan, 201.0, np.nan],
            "low": [99.0, np.nan, 101.0, np.nan, 199.0, np.nan],
            "close": [100.0, np.nan, 102.0, np.nan, 200.0, np.nan],
            "adjusted_close": [100.0, np.nan, 102.0, np.nan, 200.0, np.nan],
            "volume": [1000.0, np.nan, 1200.0, np.nan, 1500.0, np.nan],
        }
    )

    orig_fillna = pd.DataFrame.fillna

    def strict_fillna(self, *args, **kwargs):
        if "method" in kwargs:
            raise TypeError("fillna() got an unexpected keyword argument 'method'")
        return orig_fillna(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "fillna", strict_fillna)
    proc.fillna()
    assert not proc.dataframe.isna().any().any()
    assert len(proc.dataframe) == 6


def test_clean_data_ccxt_does_not_duplicate_time_column():
    proc = _make_processor(data_source=DataSource.ccxt)
    proc.dataframe = pd.DataFrame(
        {
            "date": ["2021-01-01", "2021-01-02"],
            "index": [0, 1],
            "tic": ["BTC/USDT", "BTC/USDT"],
            "open": [30000.0, 31000.0],
            "high": [30500.0, 31500.0],
            "low": [29500.0, 30500.0],
            "close": [30200.0, 31200.0],
            "volume": [10.0, 12.0],
        }
    )
    proc.clean_data()
    assert list(proc.dataframe.columns).count("time") == 1
    assert len(proc.dataframe) == 2


def test_add_vix_failure_preserves_original_dataframe(monkeypatch):
    proc = _make_processor(data_source=DataSource.yahoofinance)
    original_df = _ohlcv_frame(["2021-01-01", "2021-01-02"], ["AAPL"])
    proc.dataframe = original_df.copy()

    def failing_download(*args, **kwargs):
        raise RuntimeError("network error")

    monkeypatch.setattr(proc, "download_data", failing_download)
    with pytest.raises(RuntimeError, match="network error"):
        proc.add_vix()

    pd.testing.assert_frame_equal(proc.dataframe, original_df)


def test_fillna_empty_dataframe():
    proc = _make_processor()
    proc.dataframe = pd.DataFrame(columns=["tic", "time", "close"])
    proc.fillna()
    assert proc.dataframe.empty
