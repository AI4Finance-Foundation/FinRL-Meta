import numpy as np
import pandas as pd
import pytest

from meta.env_portfolio_allocation.env_portfolio_yahoofinance import StockPortfolioEnv


def _make_portfolio_df(T=20, N=5, K=4, seed=42, as_str_time=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=T, freq="B")
    tics = ["TIC{}".format(i) for i in range(N)]
    n_rows = T * N
    covs = []
    for _ in range(T):
        a = rng.standard_normal((N, N)) * 0.01
        covs.append((a @ a.T).astype(np.float64))
    df = pd.DataFrame(
        {
            "time": np.repeat(dates.to_numpy(), N),
            "tic": np.tile(tics, T),
            "close": (100.0 + rng.normal(0.0, 1.0, n_rows)).astype(np.float64),
        }
    )
    for k in range(K):
        df["ind_{}".format(k)] = rng.standard_normal(n_rows)
    cov_col = np.empty(n_rows, dtype=object)
    for t in range(T):
        cov_col[t * N : (t + 1) * N] = [covs[t]] * N
    df["cov_list"] = cov_col
    if as_str_time:
        df["time"] = df["time"].dt.strftime("%Y-%m-%d")
    return df


def _reference_state(df, day_val, tech_list):
    day_data = df[pd.to_datetime(df["time"]) == day_val]
    covs = np.array(day_data["cov_list"].values[0], dtype=np.float64)
    tech = np.array(
        [day_data[t].to_numpy(dtype=np.float64) for t in tech_list],
        dtype=np.float64,
    )
    return np.append(covs, tech, axis=0)


def test_state_and_info_match_reference(tmp_path):
    df = _make_portfolio_df(T=20, N=5, K=4, seed=7)
    tech_list = ["ind_{}".format(k) for k in range(4)]
    env = StockPortfolioEnv(
        df=df,
        stock_dim=5,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=5,
        action_space=5,
        tech_indicator_list=tech_list,
        cwd=str(tmp_path),
    )

    state, info = env.reset()
    ref_state = _reference_state(df, env.sorted_times[0], tech_list)
    assert state.shape == (9, 5)
    np.testing.assert_allclose(state, ref_state, rtol=1e-12, atol=1e-12)
    assert len(info["data"]) == 5

    # Mutating returned state must not corrupt internal panel
    state[0, 0] = -99999.0
    state_again, _ = env.get_state_and_info_from_day(env.sorted_times[0])
    np.testing.assert_allclose(state_again, ref_state, rtol=1e-12, atol=1e-12)

    weights = np.ones(5, dtype=np.float64) / 5.0
    for step_idx in range(1, 10):
        state, reward, terminal, truncated, info = env.step(weights)
        ref_state = _reference_state(df, env.sorted_times[step_idx], tech_list)
        assert not terminal
        assert not truncated
        np.testing.assert_allclose(state, ref_state, rtol=1e-12, atol=1e-12)
        assert len(info["data"]) == (step_idx + 1) * 5
        assert np.isclose(reward, env.portfolio_value)

    actions_df = env.save_action_memory()
    assert list(actions_df.columns) == ["TIC0", "TIC1", "TIC2", "TIC3", "TIC4"]
    assert len(env.save_asset_memory()) == 10


def test_inconsistent_ticker_order_aligned_across_days(tmp_path):
    dates = pd.date_range("2020-01-02", periods=3, freq="B")
    cov = np.eye(2, dtype=np.float64) * 0.01
    # Day 0: [AAPL=100, MSFT=200]; Day 1: [MSFT=180 (-10%), AAPL=110 (+10%)]
    df = pd.DataFrame(
        {
            "time": [dates[0], dates[0], dates[1], dates[1], dates[2], dates[2]],
            "tic": ["AAPL", "MSFT", "MSFT", "AAPL", "AAPL", "MSFT"],
            "close": [100.0, 200.0, 180.0, 110.0, 121.0, 180.0],
            "ind_0": [1.0, 2.0, 20.0, 10.0, 100.0, 200.0],
            "cov_list": [cov] * 6,
        }
    )
    env = StockPortfolioEnv(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=2,
        action_space=2,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    env.reset()
    # 100% in AAPL (index 0), 0% in MSFT (index 1) -> exact return must be +10%!
    _, reward, terminal, _, _ = env.step([1.0, 0.0])
    assert not terminal
    assert np.isclose(env.portfolio_value, 1.1e6, rtol=1e-12)
    assert np.isclose(reward, 1.1e6, rtol=1e-12)
    assert list(env.data.tic.values) == ["AAPL", "MSFT"]
    np.testing.assert_allclose(env.state[2], [10.0, 20.0])


def test_unsorted_tic_time_order_and_string_dates(tmp_path):
    df = _make_portfolio_df(T=10, N=4, K=3, seed=19, as_str_time=True)
    df_sorted_tic_first = df.sort_values(["tic", "time"]).reset_index(drop=True)
    orig_snapshot = df_sorted_tic_first.copy(deep=True)
    tech_list = ["ind_0", "ind_1", "ind_2"]

    env = StockPortfolioEnv(
        df=df_sorted_tic_first,
        stock_dim=4,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=4,
        action_space=4,
        tech_indicator_list=tech_list,
        cwd=str(tmp_path),
    )
    # Caller DataFrame is not mutated in-place
    pd.testing.assert_frame_equal(df_sorted_tic_first, orig_snapshot)

    # Both Timestamp and int index lookups work identically
    s_ts, info_ts = env.get_state_and_info_from_day(env.sorted_times[3])
    s_int, info_int = env.get_state_and_info_from_day(3)
    np.testing.assert_allclose(s_ts, s_int)
    assert len(info_ts["data"]) == len(info_int["data"]) == 16


def test_softmax_numerical_stability(tmp_path):
    df = _make_portfolio_df(T=5, N=3, K=2, seed=3)
    env = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0", "ind_1"],
        cwd=str(tmp_path),
    )

    for extreme in (
        np.array([1000.0, 1000.0, 1000.0]),
        np.array([-1000.0, -1000.0, -1000.0]),
        np.array([1e5, 0.0, -1e5]),
    ):
        weights = env.softmax_normalization(extreme)
        assert np.all(np.isfinite(weights))
        assert np.all(weights >= 0.0)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-9)

    normal = np.array([0.1, 0.2, 0.7])
    expected = np.exp(normal) / np.sum(np.exp(normal))
    np.testing.assert_allclose(
        env.softmax_normalization(normal), expected, rtol=1e-12, atol=1e-12
    )


def test_immediate_terminal_step_initializes_reward(tmp_path):
    df = _make_portfolio_df(T=1, N=3, K=2, seed=5)
    env = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0", "ind_1"],
        cwd=str(tmp_path),
    )
    env.reset()
    state, reward, terminal, truncated, info = env.step([0.3, 0.3, 0.4])
    assert terminal is True
    assert truncated is False
    assert reward == 0.0
    assert state.shape == (5, 3)


def test_non_uniform_tics_branch_with_k_less_than_m(tmp_path):
    # Day 0 has M=4 stocks (4x4 cov), Day 1 has M=5 stocks (5x5 cov), K=2 (< M)
    # so _is_uniform_tics is False and K < M exercises the non-uniform vstack path.
    dates = pd.date_range("2020-01-02", periods=2, freq="B")
    cov4 = np.eye(4, dtype=np.float64) * 0.01
    cov5 = np.eye(5, dtype=np.float64) * 0.01
    df_non_uniform = pd.DataFrame(
        {
            "time": [dates[0]] * 4 + [dates[1]] * 5,
            "tic": ["TIC0", "TIC1", "TIC2", "TIC3"]
            + ["TIC0", "TIC1", "TIC2", "TIC3", "TIC4"],
            "close": [100.0, 100.0, 100.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0],
            "ind_0": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            "ind_1": [-1.0, -2.0, -3.0, -4.0, -10.0, -20.0, -30.0, -40.0, -50.0],
            "cov_list": [cov4] * 4 + [cov5] * 5,
        }
    )
    tech_list = ["ind_0", "ind_1"]

    env = StockPortfolioEnv(
        df=df_non_uniform,
        stock_dim=5,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=4,
        action_space=5,
        tech_indicator_list=tech_list,
        cwd=str(tmp_path),
    )
    assert not env._is_uniform_tics
    assert env._tech_3d is None
    assert env._close_matrix is None

    state0, _ = env.reset()
    assert state0.shape == (6, 4)
    assert len(env.data) == 4

    # Loading day 1 (M = 5, K = 2) must NOT crash with shape (2, 2) broadcast error
    state1, _ = env._get_state_and_info_from_index(1)
    assert state1.shape == (7, 5)
    assert len(env.data) == 5
    np.testing.assert_allclose(state1[:5], cov5)
    np.testing.assert_allclose(
        state1[5], [10.0, 20.0, 30.0, 40.0, 50.0], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        state1[6], [-10.0, -20.0, -30.0, -40.0, -50.0], rtol=1e-12, atol=1e-12
    )

    # Also test M=5 -> M=4 (K=2) direct lookup
    df_5_to_4 = pd.DataFrame(
        {
            "time": [dates[0]] * 5 + [dates[1]] * 4,
            "tic": ["TIC0", "TIC1", "TIC2", "TIC3", "TIC4"]
            + ["TIC0", "TIC1", "TIC2", "TIC3"],
            "close": [100.0] * 5 + [110.0] * 4,
            "ind_0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            "ind_1": [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0],
            "cov_list": [cov5] * 5 + [cov4] * 4,
        }
    )
    env_5_to_4 = StockPortfolioEnv(
        df=df_5_to_4,
        stock_dim=5,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=5,
        action_space=5,
        tech_indicator_list=tech_list,
        cwd=str(tmp_path),
    )
    assert not env_5_to_4._is_uniform_tics
    s0, _ = env_5_to_4.get_state_and_info_from_day(0)
    s1, _ = env_5_to_4.get_state_and_info_from_day(1)
    assert s0.shape == (7, 5)
    assert s1.shape == (6, 4)


def test_float32_simplex_actions_not_corrupted_by_softmax(tmp_path):
    dates = pd.date_range("2020-01-02", periods=3, freq="B")
    cov = np.eye(3, dtype=np.float64) * 0.01
    # Day 0 -> Day 1 returns: +10%, +20%, +30%
    df = pd.DataFrame(
        {
            "time": np.repeat(dates.to_numpy(), 3),
            "tic": ["AAPL", "MSFT", "NVDA"] * 3,
            "close": [100.0, 100.0, 100.0, 110.0, 120.0, 130.0, 121.0, 144.0, 169.0],
            "ind_0": [1.0, 2.0, 3.0] * 3,
            "cov_list": [cov] * 9,
        }
    )

    # Case 1: float32 [0.1, 0.2, 0.7] (float64 sum is 0.9999999925... != 1.0)
    # Exact portfolio return = 0.1*0.1 + 0.2*0.2 + 0.7*0.3 = 0.26 (softmax would distort)
    env1 = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    env1.reset()
    act1 = np.array([0.1, 0.2, 0.7], dtype=np.float32)
    env1.step(act1)
    np.testing.assert_allclose(
        env1.actions_memory[-1], np.array([0.1, 0.2, 0.7]), rtol=1e-6, atol=1e-6
    )
    assert np.isclose(env1.portfolio_value, 1.26e6, rtol=1e-6, atol=1e-6)

    # Case 2: uniform float32 simplex np.ones(3, dtype=np.float32) / 3.0
    env2 = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    env2.reset()
    act2 = np.ones(3, dtype=np.float32) / np.float32(3.0)
    env2.step(act2)
    np.testing.assert_allclose(
        env2.actions_memory[-1], np.full(3, 1.0 / 3.0), rtol=1e-6, atol=1e-6
    )
    assert np.isclose(env2.portfolio_value, 1.2e6, rtol=1e-6, atol=1e-6)


def test_non_identity_cov_list_permutation_and_negative_day_index(tmp_path):
    dates = pd.date_range("2020-01-02", periods=2, freq="B")
    # Day 0 rows are in order [MSFT, NVDA, AAPL] with tagged symmetric cov matrix:
    # index 0=MSFT (0.04), index 1=NVDA (0.06), index 2=AAPL (0.09)
    cov_d0_orig = np.array(
        [
            [0.04, 0.01, 0.02],
            [0.01, 0.06, 0.03],
            [0.02, 0.03, 0.09],
        ],
        dtype=np.float64,
    )
    # Day 1 rows are in order [AAPL, MSFT, NVDA]
    cov_d1_orig = np.array(
        [
            [0.09, 0.02, 0.03],
            [0.02, 0.04, 0.01],
            [0.03, 0.01, 0.06],
        ],
        dtype=np.float64,
    )
    # Canonical alphabetical order is [AAPL, MSFT, NVDA]:
    # Day 0 permutation of [MSFT(1), NVDA(2), AAPL(0)] -> [AAPL, MSFT, NVDA] is perm=[2, 0, 1]
    perm_d0 = [2, 0, 1]
    expected_cov_d0 = cov_d0_orig[np.ix_(perm_d0, perm_d0)]

    df = pd.DataFrame(
        {
            "time": [dates[0]] * 3 + [dates[1]] * 3,
            "tic": ["MSFT", "NVDA", "AAPL", "AAPL", "MSFT", "NVDA"],
            "close": [200.0, 300.0, 100.0, 110.0, 220.0, 330.0],
            "ind_0": [20.0, 30.0, 10.0, 11.0, 22.0, 33.0],
            "cov_list": [cov_d0_orig] * 3 + [cov_d1_orig] * 3,
        }
    )

    env = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    state0, _ = env.reset()
    assert list(env.data.tic.values) == ["AAPL", "MSFT", "NVDA"]
    np.testing.assert_allclose(state0[:3], expected_cov_d0)
    np.testing.assert_allclose(state0[3], [10.0, 20.0, 30.0])

    # Negative index get_state_and_info_from_day(-1) must return the last day's state/data
    state_last, info_last = env.get_state_and_info_from_day(-1)
    state_d1, info_d1 = env.get_state_and_info_from_day(1)
    np.testing.assert_allclose(state_last, state_d1)
    np.testing.assert_allclose(state_last[:3], cov_d1_orig)
    assert len(env.data) == 3
    assert list(env.data.tic.values) == ["AAPL", "MSFT", "NVDA"]
    assert len(info_last["data"]) == len(info_d1["data"]) == 6

    state_first, _ = env.get_state_and_info_from_day(-2)
    np.testing.assert_allclose(state_first, state0)


def test_post_init_df_mutation_isolated_and_edge_cases(tmp_path):
    # 1. Mutating caller's df after init (already_aligned=True) must NOT corrupt internal panel
    df = _make_portfolio_df(T=5, N=3, K=2, seed=29)
    df_orig = df.copy(deep=True)
    env = StockPortfolioEnv(
        df=df,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0", "ind_1"],
        cwd=str(tmp_path),
    )
    s0_before, _ = env.reset()
    df["close"] = -999999.0
    df["ind_0"] = -999999.0
    df["tic"] = "CORRUPTED"

    s0_after, _ = env.reset()
    np.testing.assert_allclose(s0_after, s0_before)
    env.step(np.ones(3) / 3.0)
    ref_d1 = _reference_state(df_orig, env.sorted_times[1], ["ind_0", "ind_1"])
    np.testing.assert_allclose(env.state, ref_d1)

    # 2. Unequal per-day row counts ([0, 0, 0, 1] with n_days=2, n_tics=2) must sort properly
    dates = pd.date_range("2020-01-02", periods=2, freq="B")
    cov3 = np.eye(3, dtype=np.float64) * 0.01
    cov1 = np.eye(1, dtype=np.float64) * 0.01
    df_unequal = pd.DataFrame(
        {
            "time": [dates[0], dates[0], dates[0], dates[1]],
            "tic": ["AAPL", "MSFT", "AAPL", "MSFT"],
            "close": [100.0, 200.0, 101.0, 210.0],
            "ind_0": [1.0, 2.0, 3.0, 4.0],
            "cov_list": [cov3, cov3, cov3, cov1],
        }
    )
    env_unequal = StockPortfolioEnv(
        df=df_unequal,
        stock_dim=2,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=2,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    assert not env_unequal._is_uniform_tics
    assert list(env_unequal._time_offsets) == [0, 3, 4]
    env_unequal.reset()
    assert len(env_unequal.data) == 3
    assert list(env_unequal.data.tic.values) == ["AAPL", "AAPL", "MSFT"]
    np.testing.assert_allclose(env_unequal.state[3], [1.0, 3.0, 2.0])

    # 3. Missing NaT/NaN keys rejected explicitly
    df_nat = _make_portfolio_df(T=2, N=2, K=1, seed=2)
    df_nat.loc[0, "time"] = pd.NaT
    with pytest.raises(ValueError, match="time"):
        StockPortfolioEnv(
            df=df_nat,
            stock_dim=2,
            hmax=100,
            initial_amount=1e6,
            transaction_cost_pct=0.001,
            reward_scaling=1e-4,
            state_space=2,
            action_space=2,
            tech_indicator_list=["ind_0"],
            cwd=str(tmp_path),
        )

    df_nan_tic = _make_portfolio_df(T=2, N=2, K=1, seed=2)
    df_nan_tic.loc[0, "tic"] = np.nan
    with pytest.raises(ValueError, match="tic"):
        StockPortfolioEnv(
            df=df_nan_tic,
            stock_dim=2,
            hmax=100,
            initial_amount=1e6,
            transaction_cost_pct=0.001,
            reward_scaling=1e-4,
            state_space=2,
            action_space=2,
            tech_indicator_list=["ind_0"],
            cwd=str(tmp_path),
        )


def test_cov_permutation_unsorted_time_non_uniform_and_day_bounds(tmp_path):
    dates = pd.date_range("2020-01-02", periods=2, freq="B")
    # Distinct asymmetric-tagged symmetric cov matrices so wrong day/perm is immediately visible:
    # Canonical alphabetical order is [AAPL, MSFT, NVDA].
    # Day 0 original rows: [MSFT, NVDA, AAPL] -> perm=[2, 0, 1]
    cov_d0_orig = np.array(
        [[0.04, 0.01, 0.02], [0.01, 0.06, 0.03], [0.02, 0.03, 0.09]],
        dtype=np.float64,
    )
    cov_d0_expected = cov_d0_orig[np.ix_([2, 0, 1], [2, 0, 1])]
    # Day 1 original rows: [AAPL, MSFT, NVDA] -> already sorted
    cov_d1_orig = np.array(
        [[0.09, 0.02, 0.03], [0.02, 0.04, 0.01], [0.03, 0.01, 0.06]],
        dtype=np.float64,
    )

    # 1. Reverse-chronological DataFrame (Day 1 rows first, then Day 0 rows)
    df_rev = pd.DataFrame(
        {
            "time": [dates[1]] * 3 + [dates[0]] * 3,
            "tic": ["AAPL", "MSFT", "NVDA", "MSFT", "NVDA", "AAPL"],
            "close": [110.0, 220.0, 330.0, 200.0, 300.0, 100.0],
            "ind_0": [11.0, 22.0, 33.0, 20.0, 30.0, 10.0],
            "cov_list": [cov_d1_orig] * 3 + [cov_d0_orig] * 3,
        }
    )
    env_rev = StockPortfolioEnv(
        df=df_rev,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    s0, _ = env_rev.get_state_and_info_from_day(0)
    s1, _ = env_rev.get_state_and_info_from_day(1)
    np.testing.assert_allclose(s0[:3], cov_d0_expected)
    np.testing.assert_allclose(s0[3], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(s1[:3], cov_d1_orig)
    np.testing.assert_allclose(s1[3], [11.0, 22.0, 33.0])

    # Out-of-range negative and positive day indices must raise IndexError
    with pytest.raises(IndexError):
        env_rev.get_state_and_info_from_day(-3)
    with pytest.raises(IndexError):
        env_rev.get_state_and_info_from_day(-4)
    with pytest.raises(IndexError):
        env_rev.get_state_and_info_from_day(2)

    # 2. Time-sorted per day with descending tic order (as produced by
    #    sort_values(["tic", "time"], ascending=[False, True])):
    #    within each day, stable lexsort preserves [NVDA, MSFT, AAPL] -> perm=[2, 1, 0]
    cov_d0_desc = cov_d0_orig[np.ix_([1, 0, 2], [1, 0, 2])]
    cov_d1_desc = cov_d1_orig[np.ix_([2, 1, 0], [2, 1, 0])]
    df_desc = pd.DataFrame(
        {
            "time": [dates[0], dates[1], dates[0], dates[1], dates[0], dates[1]],
            "tic": ["NVDA", "NVDA", "MSFT", "MSFT", "AAPL", "AAPL"],
            "close": [300.0, 330.0, 200.0, 220.0, 100.0, 110.0],
            "ind_0": [30.0, 33.0, 20.0, 22.0, 10.0, 11.0],
            "cov_list": [
                cov_d0_desc,
                cov_d1_desc,
                cov_d0_desc,
                cov_d1_desc,
                cov_d0_desc,
                cov_d1_desc,
            ],
        }
    )
    env_desc = StockPortfolioEnv(
        df=df_desc,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    sd0, _ = env_desc.get_state_and_info_from_day(0)
    sd1, _ = env_desc.get_state_and_info_from_day(1)
    np.testing.assert_allclose(sd0[:3], cov_d0_expected)
    np.testing.assert_allclose(sd1[:3], cov_d1_orig)

    # 3. Non-uniform per-day ticker counts: Day 0 has M=3 unsorted, Day 1 has M=2 unsorted
    cov_d1_m2_orig = np.array([[0.05, 0.01], [0.01, 0.08]], dtype=np.float64)
    # Day 1 rows: [NVDA, AAPL] -> canonical [AAPL, NVDA] perm=[1, 0]
    cov_d1_m2_expected = cov_d1_m2_orig[np.ix_([1, 0], [1, 0])]
    df_non_unif = pd.DataFrame(
        {
            "time": [dates[1]] * 2 + [dates[0]] * 3,
            "tic": ["NVDA", "AAPL", "MSFT", "NVDA", "AAPL"],
            "close": [330.0, 110.0, 200.0, 300.0, 100.0],
            "ind_0": [33.0, 11.0, 20.0, 30.0, 10.0],
            "cov_list": [cov_d1_m2_orig] * 2 + [cov_d0_orig] * 3,
        }
    )
    env_nu = StockPortfolioEnv(
        df=df_non_unif,
        stock_dim=3,
        hmax=100,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        reward_scaling=1e-4,
        state_space=3,
        action_space=3,
        tech_indicator_list=["ind_0"],
        cwd=str(tmp_path),
    )
    assert not env_nu._is_uniform_tics
    snu0, _ = env_nu.get_state_and_info_from_day(0)
    snu1, _ = env_nu.get_state_and_info_from_day(1)
    np.testing.assert_allclose(snu0[:3], cov_d0_expected)
    np.testing.assert_allclose(snu0[3], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(snu1[:2], cov_d1_m2_expected)
    np.testing.assert_allclose(snu1[2], [11.0, 33.0])
