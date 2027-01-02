import importlib.util
import sys
import types

import numpy as np
import pandas as pd
import pytest


def _import_poe(monkeypatch):
    if importlib.util.find_spec("quantstats") is None:
        qs_stub = types.ModuleType("quantstats")
        qs_stub.stats = types.SimpleNamespace(
            max_drawdown=lambda series: 0.0,
            sharpe=lambda series: 0.0,
        )
        qs_stub.plots = types.SimpleNamespace(
            snapshot=lambda *args, **kwargs: None,
        )
        monkeypatch.setitem(sys.modules, "quantstats", qs_stub)
    from meta.env_portfolio_optimization.env_portfolio_optimization import (
        PortfolioOptimizationEnv,
    )

    return PortfolioOptimizationEnv


def _make_panel_df(T=25, N=6, F=3, seed=42, as_str_dates=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=T, freq="B")
    tics = ["TIC{}".format(i) for i in range(N)]
    n_rows = T * N
    data = {
        "date": np.repeat(dates.to_numpy(), N),
        "tic": np.tile(tics, T),
        "close": (100.0 + rng.normal(0.0, 1.0, n_rows)).astype(np.float64),
        "high": (101.0 + rng.normal(0.0, 1.0, n_rows)).astype(np.float64),
        "low": (99.0 + rng.normal(0.0, 1.0, n_rows)).astype(np.float64),
    }
    for k in range(3, F):
        data["feat_{}".format(k)] = rng.normal(0.0, 1.0, n_rows)
    df = pd.DataFrame(data)
    if as_str_dates:
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def _reference_window_state(env, time_index):
    end_time = env._sorted_times[time_index]
    start_time = env._sorted_times[time_index - (env._time_window - 1)]
    window_df = env._df[
        (env._df[env._time_column] >= start_time)
        & (env._df[env._time_column] <= end_time)
    ]
    slices = []
    for tic in env._tic_list:
        tic_arr = (
            window_df[window_df[env._tic_column] == tic][env._features]
            .to_numpy(dtype=np.float32)
            .T
        )
        slices.append(tic_arr)
    state = np.stack(slices, axis=0).transpose((1, 0, 2))
    pv = env._df_price_variation[env._df_price_variation[env._time_column] == end_time][
        env._valuation_feature
    ].to_numpy(dtype=np.float32)
    pv = np.insert(pv, 0, 1.0)
    return state, pv, window_df


def test_rectangular_panel_matches_reference(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    df = _make_panel_df(T=25, N=6, F=3, seed=10)
    features = ["close", "high", "low"]
    env = poe_cls(
        df=df,
        initial_amount=1e6,
        time_window=5,
        features=features,
        cwd=str(tmp_path),
    )

    for return_last_action in (False, True):
        env = poe_cls(
            df=df,
            initial_amount=1e6,
            time_window=5,
            features=features,
            return_last_action=return_last_action,
            cwd=str(tmp_path),
        )
        obs = env.reset()
        state = obs["state"] if return_last_action else obs
        ref_state, ref_pv, ref_win = _reference_window_state(env, env._time_index)

        assert state.shape == (3, 6, 5)
        assert state.dtype == np.float32
        assert state.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(state, ref_state, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(env._price_variation, ref_pv, rtol=1e-6, atol=1e-6)
        assert len(env._data) == len(ref_win)

        weights = np.ones(7, dtype=np.float32) / 7.0
        for _ in range(10):
            obs, reward, done, info = env.step(weights)
            state = obs["state"] if return_last_action else obs
            ref_state, ref_pv, ref_win = _reference_window_state(env, env._time_index)
            assert not done
            assert np.isfinite(reward)
            assert state.flags["C_CONTIGUOUS"]
            np.testing.assert_allclose(state, ref_state, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(
                info["price_variation"], ref_pv, rtol=1e-6, atol=1e-6
            )
            assert list(info["data"].columns) == ["date", "tic"] + features
            assert len(info["data"]) == 5 * 6


def test_shuffled_rows_and_no_caller_mutation(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    df_str = _make_panel_df(T=15, N=4, F=3, seed=21, as_str_dates=True)
    shuffled = df_str.sample(frac=1.0, random_state=7).reset_index(drop=True)
    orig_shuffled = shuffled.copy(deep=True)
    orig_df_str = df_str.copy(deep=True)

    # order_df=True must produce identical results regardless of input row order
    env_orig = poe_cls(
        df=df_str,
        initial_amount=1e6,
        order_df=True,
        time_window=4,
        cwd=str(tmp_path),
    )
    env_shuf = poe_cls(
        df=shuffled,
        initial_amount=1e6,
        order_df=True,
        time_window=4,
        cwd=str(tmp_path),
    )
    # order_df=False on already-ordered frame must not mutate caller's DataFrame
    env_unordered = poe_cls(
        df=df_str,
        initial_amount=1e6,
        order_df=False,
        time_window=4,
        cwd=str(tmp_path),
    )

    pd.testing.assert_frame_equal(shuffled, orig_shuffled)
    pd.testing.assert_frame_equal(df_str, orig_df_str)

    s1 = env_orig.reset()
    s2 = env_shuf.reset()
    s3 = env_unordered.reset()
    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s1, s3, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        env_orig._price_variation, env_shuf._price_variation, rtol=1e-6, atol=1e-6
    )

    weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    for _ in range(6):
        s1, r1, _, _ = env_orig.step(weights)
        s2, r2, _, _ = env_shuf.step(weights)
        s3, r3, _, _ = env_unordered.step(weights)
        np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(s1, s3, rtol=1e-6, atol=1e-6)
        assert np.isclose(r1, r2, rtol=1e-6, atol=1e-6)
        assert np.isclose(r1, r3, rtol=1e-6, atol=1e-6)


def test_non_rectangular_panel_missing_and_duplicate_rows(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    df = _make_panel_df(T=12, N=4, F=3, seed=33)
    # Drop (t=0, TIC0) and duplicate (t=0, TIC1) — outside window [2..5]
    first_date = df["date"].min()
    drop_idx = df[(df["date"] == first_date) & (df["tic"] == "TIC0")].index
    df_irregular = df.drop(index=drop_idx)
    dup_row = df[(df["date"] == first_date) & (df["tic"] == "TIC1")].copy()
    df_irregular = pd.concat([df_irregular, dup_row], ignore_index=True)

    env = poe_cls(
        df=df_irregular,
        initial_amount=1e6,
        time_window=4,
        cwd=str(tmp_path),
    )
    assert not env._is_rectangular

    # Inspect window [2..5] via _get_state_and_info_from_time_index where all tics have 4 rows
    s, info = env._get_state_and_info_from_time_index(5)
    ref_state, ref_pv, ref_win = _reference_window_state(env, 5)
    assert s.shape == (3, 4, 4)
    np.testing.assert_allclose(s, ref_state, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(info["price_variation"], ref_pv, rtol=1e-6, atol=1e-6)
    assert len(info["data"]) == len(ref_win) == 4 * 4


def test_normalization_modes_and_custom_valuation_feature(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    df = _make_panel_df(T=12, N=3, F=4, seed=5)
    df["open"] = 50.0

    for norm_mode in (
        "by_previous_time",
        "by_fist_time_window_value",
        "by_close",
        lambda d: d.assign(close=d["close"] / d["close"].iloc[0]),
        None,
    ):
        env = poe_cls(
            df=df,
            initial_amount=1e6,
            normalize_df=norm_mode,
            features=["close", "high", "low", "feat_3"],
            valuation_feature="open",
            time_window=3,
            cwd=str(tmp_path),
        )
        s = env.reset()
        assert s.shape == (4, 3, 3)
        assert env._price_variation.dtype == np.float32
        assert env._price_variation[0] == 1.0
        assert np.all(np.isfinite(s))


def test_softmax_numerical_stability(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    df = _make_panel_df(T=10, N=3, F=3, seed=1)
    env = poe_cls(df=df, initial_amount=1e6, time_window=2, cwd=str(tmp_path))

    for extreme in (
        np.array([1000.0, 1000.0, 1000.0, 1000.0], dtype=np.float32),
        np.array([-1000.0, -1000.0, -1000.0, -1000.0], dtype=np.float32),
        np.array([1e6, 0.0, -1e6, 0.0], dtype=np.float32),
    ):
        weights = env._softmax_normalization(extreme)
        assert np.all(np.isfinite(weights))
        assert np.all(weights >= 0.0)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-6)

    normal = np.array([0.2, 0.5, -0.1, 0.3], dtype=np.float32)
    expected = np.exp(normal) / np.sum(np.exp(normal))
    np.testing.assert_allclose(
        env._softmax_normalization(normal), expected, rtol=1e-6, atol=1e-6
    )


def test_immediate_terminal_step_and_gym_apis(tmp_path, monkeypatch):
    poe_cls = _import_poe(monkeypatch)
    # time_window == T triggers terminal on the very first step()
    df = _make_panel_df(T=3, N=2, F=3, seed=9)
    env = poe_cls(
        df=df,
        initial_amount=1e6,
        time_window=3,
        comission_fee_model="trf",
        comission_fee_pct=0.001,
        new_gym_api=True,
        cwd=str(tmp_path),
    )
    state, info = env.reset()
    assert state.shape == (3, 2, 3)
    assert "price_variation" in info

    next_state, reward, terminal, truncated, step_info = env.step([0.5, 0.25, 0.25])
    assert terminal is True
    assert truncated is False
    assert reward == 0.0
    assert np.array_equal(next_state, state)

    # Standard gym API + wvm multi-step rollout
    df_longer = _make_panel_df(T=10, N=3, F=3, seed=12)
    env_wvm = poe_cls(
        df=df_longer,
        initial_amount=1e6,
        time_window=2,
        comission_fee_model="wvm",
        comission_fee_pct=0.001,
        cwd=str(tmp_path),
    )
    obs = env_wvm.reset()
    assert obs.shape == (3, 3, 2)
    step_action = np.ones(4, dtype=np.float32) / 4.0
    for _ in range(5):
        obs, reward, terminal, info = env_wvm.step(step_action)
        assert np.isfinite(reward)
        assert "price_variation" in info
    assert terminal is False
