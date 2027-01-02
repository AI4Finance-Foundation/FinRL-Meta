import types

import numpy as np
import pandas as pd
import pytest

from meta.data_processors import alpaca as alpaca_mod
from meta.data_processors.alpaca import Alpaca


def _make_offline_alpaca(start="2021-01-04", end="2021-01-04"):
    return Alpaca(
        data_source="alpaca",
        start_date=start,
        end_date=end,
        time_interval="1m",
        API=object(),
    )


def _make_sample_df(trading_days, tz_mode="str", all_nan_tics=()):
    rng = np.random.default_rng(123)
    tics = ["AAPL", "MSFT", "EMPTY"]
    frames = []
    for day in trading_days:
        times = pd.date_range(
            start=pd.Timestamp(day + " 09:30:00").tz_localize("America/New_York"),
            periods=390,
            freq="1min",
        )
        for idx, tic in enumerate(tics):
            if tic in all_nan_tics:
                # Include an out-of-window timestamp so the ticker appears in df.tic
                # yet has zero valid prices inside the trading session grid.
                frames.append(
                    pd.DataFrame(
                        {
                            "time": [
                                pd.Timestamp(day + " 16:30:00", tz="America/New_York")
                            ],
                            "open": [np.nan],
                            "high": [np.nan],
                            "low": [np.nan],
                            "close": [np.nan],
                            "volume": [0.0],
                            "tic": [tic],
                        }
                    )
                )
                continue
            # Drop row 0 (leading NaN) and a few interior rows to exercise both fill paths
            keep = np.ones(390, dtype=bool)
            keep[0] = False
            keep[5] = False
            keep[100] = False
            sub_t = times[keep]
            price = 100.0 + idx * 10.0 + rng.normal(0.0, 0.5, len(sub_t))
            frames.append(
                pd.DataFrame(
                    {
                        "time": sub_t,
                        "open": price,
                        "high": price + 0.25,
                        "low": price - 0.25,
                        "close": price + 0.1,
                        "volume": rng.integers(10, 500, len(sub_t)).astype(float),
                        "tic": tic,
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True)
    if tz_mode == "str":
        df["time"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    elif tz_mode == "naive":
        df["time"] = df["time"].dt.tz_localize(None)
    elif tz_mode == "utc":
        df["time"] = df["time"].dt.tz_convert("UTC")
    return df


@pytest.mark.parametrize("tz_mode", ["ny", "utc", "naive", "str"])
def test_clean_data_timezone_alignment_and_fill(tz_mode):
    proc_ref = _make_offline_alpaca("2021-01-04", "2021-01-04")
    proc_ref.time_zone = "America/New_York"
    proc_ref.dataframe = _make_sample_df(
        ["2021-01-04"], tz_mode="ny", all_nan_tics=("EMPTY",)
    )
    proc_ref.clean_data()
    ref = proc_ref.dataframe

    proc = _make_offline_alpaca("2021-01-04", "2021-01-04")
    proc.time_zone = "America/New_York"
    proc.dataframe = _make_sample_df(
        ["2021-01-04"], tz_mode=tz_mode, all_nan_tics=("EMPTY",)
    )
    proc.clean_data()
    out = proc.dataframe

    assert len(out) == 3 * 390
    assert not out.isna().any().any()
    pd.testing.assert_frame_equal(out, ref, check_dtype=False)

    # Verify (tic, time) row order matches original Alpaca contract
    assert list(out["tic"].iloc[:390].unique()) == ["AAPL"]
    assert out["time"].iloc[0] == pd.Timestamp(
        "2021-01-04 09:30:00", tz="America/New_York"
    )
    assert out["time"].iloc[389] == pd.Timestamp(
        "2021-01-04 15:59:00", tz="America/New_York"
    )

    # Leading NaN on AAPL row 0 backfilled from row 1 close; row 5 forward-filled from row 4 close
    aapl = out[out["tic"] == "AAPL"].reset_index(drop=True)
    assert np.isclose(aapl.loc[0, "close"], aapl.loc[1, "close"])
    assert aapl.loc[0, "volume"] == 0.0
    assert np.isclose(aapl.loc[5, "close"], aapl.loc[4, "close"])
    assert aapl.loc[5, "volume"] == 0.0

    # All-NaN ticker filled cleanly with 0.0
    empty_tic = out[out["tic"] == "EMPTY"]
    assert np.allclose(
        empty_tic[["open", "high", "low", "close", "volume"]].to_numpy(), 0.0
    )


def test_clean_data_works_directly_from_base_start_date():
    proc = _make_offline_alpaca("2021-01-04", "2021-01-04")
    # _Base initializes start_date/end_date and time_zone="" (not self.start)
    assert not hasattr(proc, "start")
    proc.dataframe = _make_sample_df(
        ["2021-01-04"], tz_mode="str", all_nan_tics=("EMPTY",)
    )
    proc.clean_data()
    assert proc.time_zone != ""
    assert len(proc.dataframe) == 3 * 390


def test_fetch_latest_data_fixes_indentation_and_append(monkeypatch):
    proc = _make_offline_alpaca()
    times = pd.date_range(
        "2021-01-04 09:30:00", periods=5, freq="1min", tz="America/New_York"
    )
    # AAPL missing first 2 bars (triggers the former inner-loop `i` overwrite bug); MSFT missing 1 bar
    aapl_df = pd.DataFrame(
        {
            "time": times[2:],
            "open": [101.0, 102.0, 103.0],
            "high": [101.5, 102.5, 103.5],
            "low": [100.5, 101.5, 102.5],
            "close": [101.2, 102.2, 103.2],
            "volume": [10.0, 20.0, 30.0],
        }
    )
    msft_df = pd.DataFrame(
        {
            "time": [times[0], times[2], times[4]],
            "open": [200.0, 202.0, 204.0],
            "high": [200.5, 202.5, 204.5],
            "low": [199.5, 201.5, 203.5],
            "close": [200.2, 202.2, 204.2],
            "volume": [50.0, 60.0, 70.0],
        }
    )
    vixy_df = pd.DataFrame({"close": [20.5]})

    bar_map = {"AAPL": aapl_df, "MSFT": msft_df, "VIXY": vixy_df}

    def fake_get_barset(symbols, time_interval, limit=100):
        sym = symbols[0]
        frame = bar_map[sym]
        if "time" in frame.columns:
            frame = frame.set_index("time")
        return types.SimpleNamespace(df={sym: frame})

    proc.api = types.SimpleNamespace(get_barset=fake_get_barset)

    captured = {}

    def fake_add_tech(new_df, tech_list):
        captured["cleaned"] = new_df.copy()
        proc.dataframe = new_df.copy()
        return new_df

    def fake_df_to_array(df, tech_list, if_vix=True):
        return (
            np.ones((5, 2)),
            np.zeros((5, 2)),
            np.zeros(5),
        )

    monkeypatch.setattr(proc, "add_technical_indicator", fake_add_tech)
    monkeypatch.setattr(proc, "df_to_array", fake_df_to_array)

    latest_price, latest_tech, latest_turb = proc.fetch_latest_data(
        ["AAPL", "MSFT"], "1Min", ["macd"], limit=5
    )
    assert latest_price.shape == (2,)
    assert latest_turb[0] == 20.5

    cleaned = captured["cleaned"]
    assert len(cleaned) == 2 * 5
    aapl = cleaned[cleaned["tic"] == "AAPL"].reset_index(drop=True)
    # Rows 0, 1 backfilled from row 2 (101.2); row 2 preserves 101.2; row 3 preserves 102.2
    assert np.isclose(aapl.loc[0, "close"], 101.2)
    assert np.isclose(aapl.loc[1, "close"], 101.2)
    assert np.isclose(aapl.loc[2, "close"], 101.2)
    assert np.isclose(aapl.loc[3, "close"], 102.2)
    assert aapl.loc[0, "volume"] == 0.0
    assert aapl.loc[2, "volume"] == 10.0


def test_download_data_and_portfolio_history_without_append(tmp_path, monkeypatch):
    proc = _make_offline_alpaca("2021-01-04", "2021-01-04")
    monkeypatch.setattr(proc, "save_data", lambda path: None)

    idx = pd.DatetimeIndex(
        [pd.Timestamp("2021-01-04 09:30:00", tz="America/New_York")], name="timestamp"
    )
    sample_bar = pd.DataFrame(
        {
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [10.0],
        },
        index=idx,
    )
    proc.api = types.SimpleNamespace(
        get_bars=lambda *args, **kwargs: types.SimpleNamespace(df=sample_bar.copy()),
        get_portfolio_history=lambda date_start, timeframe: types.SimpleNamespace(
            df=pd.DataFrame({"equity": [100.0, 102.0, np.nan, 104.0]})
        ),
    )

    proc.download_data(
        ["AAPL", "MSFT"],
        "2021-01-04",
        "2021-01-04",
        "1Min",
        save_path=str(tmp_path / "d.csv"),
    )
    assert len(proc.dataframe) == 2
    assert list(proc.dataframe["time"]) == [
        "2021-01-04 09:30:00",
        "2021-01-04 09:30:00",
    ]

    cumu = proc.get_portfolio_history("2021-01-04", "2021-01-04")
    np.testing.assert_allclose(cumu, [1.0, 1.02, 1.04])


def test_empty_dataframe_and_missing_alpaca_package(monkeypatch):
    proc = _make_offline_alpaca()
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

    monkeypatch.setattr(alpaca_mod, "tradeapi", None)
    with pytest.raises(ModuleNotFoundError, match="alpaca_trade_api"):
        Alpaca("alpaca", "2021-01-04", "2021-01-05", "1m", API=None)
