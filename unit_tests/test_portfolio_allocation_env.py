import numpy as np
import pandas as pd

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
