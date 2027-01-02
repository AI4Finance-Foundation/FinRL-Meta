from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch as th

from meta.env_future_trading.ELegantRL_FutureTradingEnv_new_gym import (
    FutureTradingVecEnv,
    get_arys_move_average_05_15_30,
    get_data_of_arys_from_df,
    get_week_factors_to_data,
    moving_average,
    split_df_by_time,
)


def _ref_moving_average(ary0, k):
    window = np.ones(k) / k
    ary1 = ary0.astype(np.float64, copy=True)
    if len(ary0) >= k:
        ary1[k - 1 :] = np.convolve(ary0.astype(np.float64), window, mode="valid")
    for i in range(min(k, len(ary0))):
        ary1[i] = ary0[: i + 1].mean()
    return ary1


def _ref_ma_05_15_30(ary):
    arys = []
    for i, j in ((0, 5), (5, 15), (15, 30)):
        _ary = _ref_moving_average(ary, k=j - i)
        if i == 0:
            _ary = ary.astype(np.float64, copy=True)
        else:
            if i < len(_ary):
                _ary[i:] = _ary[:-i]
                _ary[:i] = 0
            else:
                _ary[:] = 0
        arys.append(_ary)
    return arys


def _make_tick_df(
    ts_list,
    ins_id="cu2302",
    prices=None,
    volumes=None,
    index=None,
):
    n = len(ts_list)
    rng = np.random.default_rng(17)
    if prices is None:
        prices = 66000.0 + np.cumsum(rng.normal(0.0, 20.0, size=n))
    if volumes is None:
        volumes = np.cumsum(rng.integers(1, 20, size=n))
    return pd.DataFrame(
        {
            "ExchangeTS": pd.to_datetime(ts_list),
            "InstrumentID": [ins_id] * n,
            "BidPrice1": prices - 10.0,
            "BidVolume1": rng.integers(1, 30, size=n),
            "AskPrice1": prices + 10.0,
            "AskVolume1": rng.integers(1, 30, size=n),
            "LastPrice": prices,
            "Volume": volumes,
        },
        index=index,
    )


def _make_session_data(n_ticks: int = 120, ins_id: str = "cu2302", seed: int = 3):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2023-01-03 09:00:00.500", periods=n_ticks, freq="500ms")
    prices = 66000.0 + np.cumsum(rng.normal(0.0, 25.0, size=n_ticks))
    vols = np.cumsum(rng.integers(1, 20, size=n_ticks))
    df = _make_tick_df(ts, ins_id=ins_id, prices=prices, volumes=vols)
    data = get_data_of_arys_from_df(df)
    data.week_factors = get_week_factors_to_data(data)
    return data


def test_split_df_by_time_preserves_all_ticks_and_handles_non_range_index():
    ts = [
        "2023-01-03 09:00:00.500",
        "2023-01-03 09:00:01.000",
        "2023-01-03 09:00:01.500",
        # >10 min gap -> new session starts at index 3
        "2023-01-03 10:30:00.000",
        "2023-01-03 10:30:00.500",
        # >10 min gap -> new session starts at index 5
        "2023-01-03 13:30:00.000",
        "2023-01-03 13:30:00.500",
    ]
    # Non-RangeIndex verifies positional breakpoints instead of label-based .index
    df = _make_tick_df(ts, index=[100, 200, 300, 400, 500, 600, 700])
    dfs = split_df_by_time(df, time_col="ExchangeTS")
    assert len(dfs) == 3
    assert [len(d) for d in dfs] == [3, 2, 2]
    assert sum(len(d) for d in dfs) == len(df)
    # First tick of every session must be preserved (original bp+1 dropped indices 3 and 5)
    assert dfs[1].iloc[0]["ExchangeTS"] == pd.Timestamp("2023-01-03 10:30:00.000")
    assert dfs[2].iloc[0]["ExchangeTS"] == pd.Timestamp("2023-01-03 13:30:00.000")
    assert split_df_by_time(df.iloc[0:0], time_col="ExchangeTS") == []


def test_get_data_of_arys_and_week_factors_parity():
    data = _make_session_data(n_ticks=200)
    raw_vol = data.vol + data.vol[0]  # sanity check non-empty diff
    assert data.px0.shape == (200,)
    assert data.vol.shape == (200,)
    assert raw_vol.shape == (200,)

    with pytest.raises(ValueError):
        get_data_of_arys_from_df(pd.DataFrame())

    # moving_average parity
    ary = data.px0.astype(np.float64)
    got_ma = moving_average(ary, k=15)
    ref_ma = _ref_moving_average(ary, k=15)
    np.testing.assert_allclose(got_ma, ref_ma, rtol=1e-12, atol=1e-12)

    # Short array (len < k) must not raise broadcast ValueError
    short_ary = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    np.testing.assert_allclose(
        moving_average(short_ary, k=10), [10.0, 15.0, 20.0], rtol=1e-12
    )
    with pytest.raises(ValueError):
        moving_average(short_ary, k=0)

    # get_arys_move_average_05_15_30 parity (long and short arrays)
    for cand in (ary, np.arange(7, dtype=np.float64)):
        got_list = get_arys_move_average_05_15_30(cand)
        ref_list = _ref_ma_05_15_30(cand)
        for g, r in zip(got_list, ref_list):
            np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-12)

    # get_week_factors_to_data 36-column parity
    got_wf = get_week_factors_to_data(data)
    assert got_wf.shape == (200, 36)

    px0 = data.px0.astype(np.float64)
    vol = data.vol.astype(np.float64)
    ap1 = data.ap1.astype(np.float64)
    bp1 = data.bp1.astype(np.float64)
    av1 = data.av1.astype(np.float64)
    bv1 = data.bv1.astype(np.float64)
    wol = vol + 1.0
    rate_av1 = av1 / wol
    rate_bv1 = bv1 / wol
    press1 = ap1 * av1 - bp1 * bv1
    press1_px = press1 / (av1 + bv1 + 1.0)
    press1_pv = press1 / wol
    delta1_px = press1_px - px0
    amount0 = px0 * wol
    amount1 = press1_px * (rate_av1 + rate_bv1)
    weight_px = (amount1 + amount0) / wol
    weight_vpx = (amount1 + amount0) / (rate_av1 + rate_bv1 + wol)
    ref_cols = []
    for a in (
        px0,
        vol,
        rate_av1,
        rate_bv1,
        press1,
        press1_px,
        press1_pv,
        delta1_px,
        amount0,
        amount1,
        weight_px,
        weight_vpx,
    ):
        ref_cols.extend(_ref_ma_05_15_30(a))
    ref_wf = np.stack(ref_cols, axis=1)
    np.testing.assert_allclose(got_wf, ref_wf, rtol=1e-11, atol=1e-11)


def test_future_trading_vec_env_commission_truncate_and_accounting():
    sessions = [
        _make_session_data(n_ticks=50, seed=10),
        _make_session_data(n_ticks=40, seed=20),
    ]

    for num_envs in (1, 6, 16):
        env = FutureTradingVecEnv(
            num_envs=num_envs,
            cost_pct=1e-4,
            max_position=10,
            max_holding=5,
            gpu_id=-1,
            datas=sessions,
        )
        obs, info = env.reset()
        assert obs.shape == (num_envs, env.state_dim)
        assert info == {}

        # Deterministic step: buy action index 3 -> +4 contracts
        action = th.full((num_envs,), 3, dtype=th.long)
        price = env.px0[1]
        next_obs, reward, terminal, truncate, step_info = env.step(action)

        # 1) Truncate shape MUST match (num_envs,), not hardcoded (4,)
        assert truncate.shape == (num_envs,)
        assert truncate.dtype == th.bool
        assert truncate.device == env.device
        assert terminal.shape == (num_envs,)

        # 2) Commission must scale with notional: |a1| * close_price * cost_pct
        expected_a1 = th.clamp(
            th.full((num_envs,), 4.0), max=(env.vol[1] * 0.5).to(th.long)
        )
        expected_comm = th.abs(expected_a1) * price * 1e-4
        expected_amount = -expected_a1 * price - expected_comm
        expected_asset = expected_amount + expected_a1 * price
        # Asset change equals -commission (not -$0.0004!)
        th.testing.assert_close(env.amount, expected_amount, rtol=1e-5, atol=1e-4)
        th.testing.assert_close(reward, expected_asset, rtol=1e-5, atol=1e-4)
        assert isinstance(step_info, dict)

    # Test max_holding forced liquidation, flip clamp, negative volume, and auto-reset
    env2 = FutureTradingVecEnv(
        num_envs=3,
        cost_pct=1e-4,
        max_position=10,
        max_holding=2,
        gpu_id=-1,
        datas=sessions,
    )
    env2.reset()
    env2.vol[1] = 100.0
    env2.position = th.tensor([6.0, 4.0, 0.0])
    env2.amount = th.tensor([-6.0 * env2.px0[0], -4.0 * env2.px0[0], 0.0])
    env2.asset = th.zeros(3)
    env2.holding = th.tensor([3.0, 1.0, 0.0])  # env 0 exceeds max_holding=2

    # Pass NumPy array action (buy on all 3) -> env 0 forced to liquidate (-6),
    # env 1 buys +4 (to 8), env 2 opens +4
    _, rew2, term2, trunc2, _ = env2.step(np.array([3, 3, 3], dtype=np.int64))
    assert env2.position[0].item() == 0.0
    assert env2.holding[0].item() == 1.0  # reset to 0 on flat, then +1
    assert env2.position[1].item() == 8.0
    assert env2.position[2].item() == 4.0
    assert term2.tolist() == [True, False, False]
    assert trunc2.shape == (3,)

    # Negative volume tick clamps trade_volume to 0 (no min > max inversion),
    # even when env.vol is mutated in-place after reset().
    env2.vol[2] = -5.0
    pos_before = env2.position.clone()
    # Action index 3 -> +4 (buy), index 6 -> -1 (sell), index 5 -> -2 (sell)
    env2.step(np.array([3, 6, 5], dtype=np.int64))
    th.testing.assert_close(env2.position, pos_before)

    # Step through end of episode -> auto-reset preserves info dict and resets t=0
    last_info = None
    for _ in range(env2.max_step + 2):
        _, _, _, trunc2, last_info = env2.step(th.tensor([0, 0, 0], dtype=th.long))
        if trunc2.all():
            assert isinstance(last_info, dict)
            assert env2.t == 0
            break
    assert last_info is not None
