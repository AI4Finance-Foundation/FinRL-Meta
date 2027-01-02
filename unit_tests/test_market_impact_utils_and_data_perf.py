from __future__ import annotations

import warnings
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from meta.data_processors._base import DataSource
from meta.data_processors._base import IndicatorLib
from meta.env_market_impact.envs.market_data import MarketDataPreparator
from meta.env_market_impact.envs.market_data import Split
from meta.env_market_impact.envs.utils import compute_performance_stats
from meta.env_market_impact.envs.utils import rolling_sharpe


def _ref_rolling_sharpe(returns, window: int = 252, min_periods: int = 180):
    s = pd.Series(returns, dtype=float)
    return s.rolling(window=window, min_periods=min_periods).apply(
        lambda x: (x.mean() * 252) / (x.std() * (252**0.5)) if x.std() != 0 else 0
    )


def _ref_compute_performance_stats(
    portfolio_values, turnovers, costs, trades_df=None, rewards=None
):
    pv = pd.Series(portfolio_values, dtype=float)
    tv = pd.Series(turnovers, dtype=float)
    cs = pd.Series(costs, dtype=float)
    if pv.empty:
        return {
            k: 0.0
            for k in (
                "total_return",
                "annualized_return",
                "total_sharpe",
                "annualized_sharpe",
                "annualized_volatility",
                "sortino_ratio",
                "calmar_ratio",
                "avg_daily_turnover",
                "max_drawdown",
                "total_trading_cost",
                "avg_daily_trading_cost",
                "avg_order_pov",
                "wtd_avg_turnover_percentile",
                "avg_step_reward",
            )
        }
    initial_value = pv.iloc[0]
    final_value = pv.iloc[-1]
    days = len(pv)
    total_return = ((final_value - initial_value) / initial_value) * 100.0
    annualized_return = ((final_value / initial_value) ** (252 / days) - 1) * 100.0
    daily_returns = pv.pct_change().dropna()
    std = daily_returns.std()
    total_sharpe = daily_returns.mean() / std if std != 0 else 0.0
    annualized_sharpe = total_sharpe * (252**0.5)
    annualized_volatility = std * (252**0.5) * 100.0 if std != 0 else 0.0
    neg = daily_returns[daily_returns < 0]
    downside_std = neg.std()
    sortino_ratio = (
        (daily_returns.mean() / downside_std) * (252**0.5)
        if (downside_std != 0 and len(neg) > 1)
        else 0.0
    )
    avg_daily_turnover = tv.mean() * 100.0
    rolling_max = pv.expanding(min_periods=1).max()
    max_drawdown = ((pv - rolling_max) / rolling_max * 100.0).min()
    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0.0
    total_trading_cost = cs.sum()
    avg_daily_trading_cost = cs.mean()
    if trades_df is not None and not trades_df.empty:
        avg_order_pov = trades_df["pov"].mean() * 100.0
        tot_not = trades_df["notional"].sum()
        wtd_tp = (
            (trades_df["turnover_percentile"] * trades_df["notional"]).sum() / tot_not
            if tot_not > 0
            else 0.0
        )
    else:
        avg_order_pov = 0.0
        wtd_tp = 0.0
    avg_step_reward = (
        float(pd.Series(rewards, dtype=float).mean()) if rewards is not None else 0.0
    )
    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "total_sharpe": float(total_sharpe),
        "annualized_sharpe": float(annualized_sharpe),
        "annualized_volatility": float(annualized_volatility),
        "sortino_ratio": float(sortino_ratio),
        "calmar_ratio": float(calmar_ratio),
        "avg_daily_turnover": float(avg_daily_turnover),
        "max_drawdown": float(max_drawdown),
        "total_trading_cost": float(total_trading_cost),
        "avg_daily_trading_cost": float(avg_daily_trading_cost),
        "avg_order_pov": float(avg_order_pov),
        "wtd_avg_turnover_percentile": float(wtd_tp),
        "avg_step_reward": float(avg_step_reward),
    }


def test_rolling_sharpe_parity_and_edge_cases():
    rng = np.random.default_rng(123)
    idx = pd.date_range("2020-01-01", periods=600, freq="B")
    base = rng.normal(0.0004, 0.015, size=600)
    s = pd.Series(base, index=idx, name="strategy_ret")

    # Clean series
    got = rolling_sharpe(s, window=252, min_periods=180)
    ref = _ref_rolling_sharpe(s, window=252, min_periods=180)
    assert got.index.equals(ref.index)
    assert got.name == ref.name
    np.testing.assert_allclose(
        got.to_numpy(), ref.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True
    )

    # Short series (n < window)
    s_short = s.iloc[:100]
    got_short = rolling_sharpe(s_short, window=252, min_periods=20)
    ref_short = _ref_rolling_sharpe(s_short, window=252, min_periods=20)
    np.testing.assert_allclose(
        got_short.to_numpy(),
        ref_short.to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )

    # Series with NaNs (both min_periods > 1 and min_periods == 1)
    arr_na = base.copy()
    arr_na[::17] = np.nan
    s_na = pd.Series(arr_na, index=idx, name="na_ret")
    for mp in (1, 20, 60):
        got_na = rolling_sharpe(s_na, window=60, min_periods=mp)
        ref_na = _ref_rolling_sharpe(s_na, window=60, min_periods=mp)
        np.testing.assert_allclose(
            got_na.to_numpy(),
            ref_na.to_numpy(),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )

    # Empty, window=1, window=0, array-like input
    assert rolling_sharpe([], window=10, min_periods=5).empty
    assert rolling_sharpe([0.01, 0.02, 0.03], window=1, min_periods=1).isna().all()
    assert rolling_sharpe([0.01, 0.02, 0.03], window=0, min_periods=0).isna().all()
    arr_out = rolling_sharpe(base, window=60, min_periods=20)
    assert isinstance(arr_out, pd.Series)
    np.testing.assert_allclose(
        arr_out.to_numpy(),
        _ref_rolling_sharpe(base, window=60, min_periods=20).to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError):
        rolling_sharpe(base, window=-1, min_periods=0)
    with pytest.raises(ValueError):
        rolling_sharpe(base, window=10, min_periods=20)


def test_rolling_sharpe_numerical_stability_and_zero_variance():
    rng = np.random.default_rng(99)

    # Constant non-zero returns must yield exact 0.0 (no Welford cancellation)
    for const_val in (0.0, 0.01, 1e6, -0.003):
        s = pd.Series(np.full(300, const_val, dtype=np.float64))
        got = rolling_sharpe(s, window=50, min_periods=10).to_numpy()
        assert np.all(np.isnan(got[:9]))
        np.testing.assert_array_equal(got[9:], np.zeros(300 - 9))

    # Piecewise constant with non-zero offset
    piece = np.concatenate([np.zeros(80), np.full(220, 0.01)])
    got_piece = rolling_sharpe(piece, window=50, min_periods=10).to_numpy()
    assert np.all(np.isfinite(got_piece[9:]))
    np.testing.assert_array_equal(got_piece[60:79], np.zeros(19))
    np.testing.assert_array_equal(got_piece[129:], np.zeros(171))

    # Huge constant offset + small noise (condition-number guard preserves 2-pass accuracy)
    noise = rng.normal(0.0, 1e-3, size=500)
    s_offset = pd.Series(1e6 + noise)
    got_off = rolling_sharpe(s_offset, window=60, min_periods=20).to_numpy()
    ref_off = np.full(500, np.nan)
    for i in range(19, 500):
        seg = s_offset.iloc[max(0, i - 59) : i + 1].to_numpy()
        ref_off[i] = (seg.mean() * 252.0) / (seg.std(ddof=1) * (252.0**0.5))
    np.testing.assert_allclose(got_off, ref_off, rtol=1e-10, atol=1e-10, equal_nan=True)

    # Extreme spike followed by tiny returns
    arr_spike = np.concatenate([[1e12], rng.normal(0.0, 1e-3, size=499)])
    got_sp = rolling_sharpe(arr_spike, window=60, min_periods=20).to_numpy()
    ref_sp = np.full(500, np.nan)
    for i in range(19, 500):
        seg = arr_spike[max(0, i - 59) : i + 1]
        ref_sp[i] = (seg.mean() * 252.0) / (seg.std(ddof=1) * (252.0**0.5))
    np.testing.assert_allclose(got_sp, ref_sp, rtol=1e-10, atol=1e-10, equal_nan=True)

    # Series containing inf produces NaN cleanly without RuntimeWarning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        got_inf = rolling_sharpe(
            [0.01, np.inf, 0.03, 0.04, 0.05], window=2, min_periods=1
        )
    assert [w for w in rec if issubclass(w.category, RuntimeWarning)] == []
    np.testing.assert_allclose(
        got_inf.to_numpy(),
        _ref_rolling_sharpe(
            [0.01, np.inf, 0.03, 0.04, 0.05], window=2, min_periods=1
        ).to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )


def test_compute_performance_stats_parity_and_edge_guards():
    rng = np.random.default_rng(7)
    pv = 1_000_000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, size=500))
    tv = rng.uniform(0.01, 0.15, size=500)
    cs = rng.uniform(10.0, 500.0, size=500)
    rew = rng.normal(0.0, 1.0, size=500)
    trades = pd.DataFrame(
        {
            "pov": rng.uniform(0.001, 0.05, size=200),
            "notional": rng.uniform(1e4, 1e5, size=200),
            "turnover_percentile": rng.uniform(0.0, 100.0, size=200),
        }
    )

    got = compute_performance_stats(pv, tv, cs, trades_df=trades, rewards=rew)
    ref = _ref_compute_performance_stats(pv, tv, cs, trades_df=trades, rewards=rew)
    assert set(got.keys()) == set(ref.keys())
    for k in ref:
        assert isinstance(got[k], float)
        assert got[k] == pytest.approx(ref[k], rel=1e-11, abs=1e-11)

    # Empty portfolio returns all-zero dict
    assert compute_performance_stats([], [], []) == _ref_compute_performance_stats(
        [], [], []
    )

    # Single-day portfolio must not produce NaN Sharpe/volatility/Calmar
    single = compute_performance_stats([100_000.0], [0.0], [0.0])
    assert all(np.isfinite(v) for v in single.values())
    assert single["total_sharpe"] == 0.0
    assert single["annualized_volatility"] == 0.0
    assert single["calmar_ratio"] == 0.0

    # Leading zero portfolio values must not poison max_drawdown with 0/0 NaN
    lead_zero = compute_performance_stats([0.0, 0.0, 100.0, 80.0], [0.1] * 4, [1.0] * 4)
    assert np.isfinite(lead_zero["max_drawdown"])
    assert lead_zero["max_drawdown"] == pytest.approx(-20.0)
    assert np.isfinite(lead_zero["calmar_ratio"])

    # Negative final value must not raise TypeError on complex fractional power
    wiped = compute_performance_stats(
        [100.0, 50.0, -10.0], [0.1, 0.1, 0.1], [0.0, 0.0, 0.0]
    )
    assert all(np.isfinite(v) for v in wiped.values())
    assert wiped["annualized_return"] == 0.0

    # NaN-mixed turnovers/costs/trades match pandas skipna semantics
    tv_na = tv.copy()
    tv_na[::10] = np.nan
    cs_na = cs.copy()
    cs_na[::15] = np.nan
    got_na = compute_performance_stats(pv, tv_na, cs_na, trades_df=trades)
    ref_na = _ref_compute_performance_stats(pv, tv_na, cs_na, trades_df=trades)
    for k in ref_na:
        assert got_na[k] == pytest.approx(ref_na[k], rel=1e-11, abs=1e-11)


def _make_synthetic_market_df(n_days: int = 60, n_tics: int = 5, seed: int = 11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")
    tics = [f"T{i:02d}" for i in range(n_tics)] + ["SPY", "^IRX"]
    all_tics = tics
    n_all = len(all_tics)
    closes = 100.0 + np.cumsum(rng.normal(0.05, 1.0, size=(n_days, n_all)), axis=0)
    volumes = rng.uniform(1e5, 5e6, size=(n_days, n_all))
    tech1 = rng.normal(0.0, 1.0, size=(n_days, n_all))
    tech2 = rng.normal(0.0, 1.0, size=(n_days, n_all))
    rows = []
    for d_i, d in enumerate(dates):
        for t_i, t in enumerate(all_tics):
            rows.append(
                {
                    "time": d,
                    "tic": t,
                    "open": closes[d_i, t_i],
                    "high": closes[d_i, t_i] * 1.01,
                    "low": closes[d_i, t_i] * 0.99,
                    "close": closes[d_i, t_i],
                    "volume": volumes[d_i, t_i],
                    "macd": tech1[d_i, t_i],
                    "rsi": tech2[d_i, t_i],
                }
            )
    return pd.DataFrame(rows)


def test_market_data_preparator_cache_key_atomic_write_and_splits(tmp_path):
    tics = ["AAPL", "MSFT"]
    common = dict(
        tickers=tics,
        start_date="2022-01-01",
        end_date="2022-06-01",
        tech_indicators=["macd", "rsi"],
        train_ratio=0.8,
        benchmark_ticker="SPY",
        rf_ticker="^IRX",
        data_source=DataSource.yahoofinance,
        indicator_lib=IndicatorLib.TALIB,
        cache_dir=str(tmp_path),
    )

    # Construct without triggering network by mocking _fetch_data
    cached_df = _make_synthetic_market_df(40, 2).rename(columns={"time": "date"})
    with patch.object(
        MarketDataPreparator, "_fetch_data", side_effect=lambda: cached_df.copy()
    ):
        p1 = MarketDataPreparator(**common)
        path1 = p1._get_cache_path()

        # Reordered/duplicate tickers map to the same deterministic cache key
        p1_dup = MarketDataPreparator(**{**common, "tickers": ["MSFT", "AAPL", "AAPL"]})
        assert p1_dup._get_cache_path() == path1

        # Changing tech_indicators, data_source, or indicator_lib MUST produce a distinct cache path
        p_diff_ind = MarketDataPreparator(**{**common, "tech_indicators": ["macd"]})
        assert p_diff_ind._get_cache_path() != path1

        p_diff_lib = MarketDataPreparator(
            **{**common, "indicator_lib": IndicatorLib.STOCKSTATS}
        )
        assert p_diff_lib._get_cache_path() != path1

        p_diff_ds = MarketDataPreparator(**{**common, "data_source": DataSource.alpaca})
        assert p_diff_ds._get_cache_path() != path1

        # Atomic pickle write leaves no stray temp files
        cache_files = list(tmp_path.glob("*.pickle"))
        assert len(cache_files) >= 1
        assert not list(tmp_path.glob(".cache_tmp_*"))


def test_market_data_create_env_config_and_fetch_data_parity(tmp_path):
    raw_df = _make_synthetic_market_df(n_days=45, n_tics=4)
    tics = ["T00", "T01", "T02", "T03"]

    mock_dp = MagicMock()

    def _make_dp(*args, **kwargs):
        inst = MagicMock()
        inst.dataframe = raw_df.copy()
        return inst

    mock_dp.side_effect = _make_dp

    with patch("meta.env_market_impact.envs.market_data.DataProcessor", mock_dp):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            prep = MarketDataPreparator(
                tickers=tics,
                start_date="2022-01-03",
                end_date="2022-03-10",
                tech_indicators=["macd", "rsi"],
                train_ratio=0.8,
                benchmark_ticker="SPY",
                rf_ticker="^IRX",
                cache_dir=str(tmp_path),
            )
        assert [w for w in rec if issubclass(w.category, FutureWarning)] == []

    cfg_train = prep.create_env_config(Split.TRAIN)
    cfg_trade = prep.create_env_config(Split.TRADE)

    # Verify exact parity against original per-date loop
    for split, cfg in ((Split.TRAIN, cfg_train), (Split.TRADE, cfg_trade)):
        df, rf_df = prep._get_split(split)
        df = df.sort_values(["date", "tic"], ignore_index=True)
        date_list = df["date"].unique()
        tic_list = df["tic"].unique()
        exp_price = np.array([df[df["date"] == d]["close"].values for d in date_list])
        exp_tech = np.array(
            [df[df["date"] == d][["macd", "rsi"]].values.flatten() for d in date_list]
        )
        exp_vol = np.array(
            [df[df["date"] == d]["volatility"].values for d in date_list]
        )
        exp_volume = np.array([df[df["date"] == d]["volume"].values for d in date_list])
        exp_adv20 = np.array([df[df["date"] == d]["adv20"].values for d in date_list])
        exp_tbill = rf_df[rf_df["date"].isin(date_list)]["close"].values

        np.testing.assert_array_equal(cfg["date_list"], date_list)
        np.testing.assert_array_equal(cfg["tic_list"], tic_list)
        np.testing.assert_allclose(cfg["price_array"], exp_price)
        np.testing.assert_allclose(cfg["tech_array"], exp_tech)
        np.testing.assert_allclose(cfg["volatility_array"], exp_vol)
        np.testing.assert_allclose(cfg["volume_array"], exp_volume)
        np.testing.assert_allclose(cfg["adv20_array"], exp_adv20)
        np.testing.assert_allclose(cfg["tbill_rates"], exp_tbill)

    # Unsorted input + partial missing day + unsorted rf_df still aligns cleanly
    prep_partial = MarketDataPreparator.__new__(MarketDataPreparator)
    prep_partial.tech_indicators = ["macd", "rsi"]
    prep_partial.train_ratio = 0.5

    df_part = prep._train_df.copy()
    # Drop one ticker on day 1 and reverse row order
    drop_date = df_part["date"].unique()[1]
    drop_tic = df_part["tic"].unique()[0]
    df_part = df_part[~((df_part["date"] == drop_date) & (df_part["tic"] == drop_tic))]
    df_part = df_part.iloc[::-1].reset_index(drop=True)

    rf_shuffled = prep._train_rf_df.iloc[::-1].reset_index(drop=True)
    prep_partial._train_df = df_part
    prep_partial._train_rf_df = rf_shuffled

    cfg_part = prep_partial.create_env_config(Split.TRAIN)
    dates_u = cfg_part["date_list"]
    tics_u = cfg_part["tic_list"]
    assert cfg_part["price_array"].shape == (len(dates_u), len(tics_u))
    assert cfg_part["tech_array"].shape == (len(dates_u), len(tics_u) * 2)
    assert cfg_part["tbill_rates"].shape == (len(dates_u),)
    # Shuffled rf_df must still align 1-to-1 with sorted date_list
    rf_map = dict(zip(rf_shuffled["date"], rf_shuffled["close"]))
    np.testing.assert_allclose(
        cfg_part["tbill_rates"], [rf_map[d] for d in cfg_part["date_list"]]
    )
    # Missing cell on day 1 is NaN rather than crashing or shifting columns
    miss_col = int(np.where(tics_u == drop_tic)[0][0])
    assert np.isnan(cfg_part["price_array"][1, miss_col])
    # Neighboring column on day 1 retains its exact close price
    other_col = 1 if miss_col == 0 else 0
    other_tic = tics_u[other_col]
    expected_other = float(
        df_part[(df_part["date"] == drop_date) & (df_part["tic"] == other_tic)][
            "close"
        ].iloc[0]
    )
    assert cfg_part["price_array"][1, other_col] == pytest.approx(expected_other)

    # Edge train_ratio boundaries (0.0, 1.0, empty) never raise IndexError
    for ratio in (0.0, 1.0):
        prep_edge = MarketDataPreparator.__new__(MarketDataPreparator)
        prep_edge.tech_indicators = ["macd", "rsi"]
        prep_edge.train_ratio = ratio
        prep_edge._market_df = prep._market_df.copy()
        prep_edge._benchmark_df = prep._benchmark_df.copy()
        prep_edge._rf_df = prep._rf_df.copy()
        prep_edge._split()
        assert prep_edge.create_env_config(Split.TRAIN)["price_array"].shape[0] >= 0
        assert isinstance(prep_edge.create_env_config(Split.TRADE), dict)

    prep_empty = MarketDataPreparator.__new__(MarketDataPreparator)
    prep_empty.tech_indicators = ["macd", "rsi"]
    prep_empty.train_ratio = 0.8
    prep_empty._market_df = prep._market_df.iloc[0:0].copy()
    prep_empty._benchmark_df = prep._benchmark_df.iloc[0:0].copy()
    prep_empty._rf_df = prep._rf_df.iloc[0:0].copy()
    prep_empty._split()
    assert prep_empty.create_env_config(Split.TRAIN)["price_array"].shape == (0, 0)
