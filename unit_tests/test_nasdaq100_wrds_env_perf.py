import types
import warnings

import numpy as np
import pytest

from meta.env_stock_trading.env_nasdaq100_wrds import StockEnvNAS100


def _make_arrays(T=60, N=8, K=4, seed=42, dtype=np.float32, turb_val=5.0):
    rng = np.random.default_rng(seed)
    price_ary = (100.0 + rng.uniform(-10.0, 10.0, (T, N))).astype(dtype)
    tech_ary = rng.standard_normal((T, K)).astype(dtype)
    turb_ary = np.full(T, turb_val, dtype=np.float32)
    return price_ary, tech_ary, turb_ary


def _ref_sigmoid_sign(ary, thresh):
    with np.errstate(over="ignore"):
        return (1.0 / (1.0 + np.exp(-(ary / thresh) * np.e)) - 0.5) * thresh


def _ref_get_state(env, price):
    amount = np.array(max(env.amount, 1e4) * (2**-12), dtype=np.float32)
    scale = np.array(2**-6, dtype=np.float32)
    return np.hstack(
        (
            amount,
            env.turbulence_ary[env.day],
            env.turbulence_bool[env.day],
            price * scale,
            env.stocks * scale,
            env.stocks_cd,
            env.tech_ary[env.day],
        )
    )


def test_fee_aware_buy_sizing_and_cooldown_semantics():
    T, N = 5, 2
    price_ary = np.full((T, N), 100.0, dtype=np.float32)
    tech_ary = np.zeros((T, 2), dtype=np.float32)
    turb_ary = np.zeros(T, dtype=np.float32)

    env = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        initial_capital=100_000.0,
        max_stock=1000.0,
        buy_cost_pct=0.01,
        sell_cost_pct=0.01,
        data_gap=1,
        initial_stocks=np.array([0.0, 0.0], dtype=np.float32),
    )
    env.reset()
    # Force exact deterministic initial state
    env.stocks = np.array([0.0, 0.0], dtype=np.float32)
    env.stocks_cd = np.array([5.0, 5.0], dtype=np.float32)
    env.amount = 10_000.0
    env.total_asset = 10_000.0

    # Buy signal > cash capacity on stock 0 (unit_cost = 101.0 -> max 99 shares),
    # sell signal with 0 shares held on stock 1 (must NOT reset stocks_cd[1])
    actions = np.array([1.0, -1.0], dtype=np.float32)
    state, reward, done, info = env.step(actions)

    assert env.stocks[0] == 99.0
    assert env.stocks[1] == 0.0
    # Cash must remain non-negative after fees (10000 - 99*101 = 1.0)
    assert env.amount >= 0.0
    assert np.isclose(env.amount, 1.0, atol=1e-9)
    assert env.stocks_cd[0] == 0.0
    assert env.stocks_cd[1] == 6.0
    assert not done
    assert isinstance(info, dict)
    np.testing.assert_allclose(state, _ref_get_state(env, price_ary[1]), rtol=1e-6)


def test_turbulence_zero_price_preserves_unpriced_shares():
    price_ary = np.array(
        [
            [100.0, 50.0, 0.0],
            [105.0, 48.0, 0.0],
            [110.0, 49.0, 80.0],
        ],
        dtype=np.float32,
    )
    tech_ary = np.zeros((3, 2), dtype=np.float32)
    turb_ary = np.array([0.0, 50.0, 0.0], dtype=np.float32)

    env = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        turbulence_thresh=30.0,
        sell_cost_pct=0.01,
        data_gap=1,
    )
    env.reset()
    env.stocks = np.array([10.0, 20.0, 5.0], dtype=np.float32)
    env.stocks_cd = np.array([3.0, 3.0, 3.0], dtype=np.float32)
    env.amount = 1000.0

    env.step(np.zeros(3, dtype=np.float32))
    # Priced stocks (0, 1) liquidated at 0.99 * (10*105 + 20*48) = 1990*0.99 = 1970.1
    expected_cash = 1000.0 + (10.0 * 105.0 + 20.0 * 48.0) * 0.99
    assert np.isclose(env.amount, expected_cash, rtol=1e-12)
    np.testing.assert_array_equal(env.stocks, [0.0, 0.0, 5.0])
    np.testing.assert_array_equal(env.stocks_cd, [0.0, 0.0, 4.0])


def test_sigmoid_sign_stability_and_zero_threshold():
    # Extreme negative values must not overflow or collapse to 0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out_arr = StockEnvNAS100.sigmoid_sign(
            np.array([-1e6, -100.0, 0.0, 100.0, 1e6]), thresh=30.0
        )
        out_scalar_neg = StockEnvNAS100.sigmoid_sign(-1e6, 30.0)
        out_scalar_pos = StockEnvNAS100.sigmoid_sign(1e6, 30.0)
        out_zero_thresh = StockEnvNAS100.sigmoid_sign(np.array([1.0, 2.0]), thresh=0)
    runtime_warns = [w for w in rec if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []

    assert np.isclose(out_arr[0], -15.0, atol=1e-12)
    assert np.isclose(out_arr[1], _ref_sigmoid_sign(-100.0, 30.0), atol=1e-12)
    assert out_arr[2] == 0.0
    assert np.isclose(out_arr[3], _ref_sigmoid_sign(100.0, 30.0), atol=1e-12)
    assert np.isclose(out_arr[4], 15.0, atol=1e-12)
    assert np.isclose(out_scalar_neg, -15.0, atol=1e-12)
    assert np.isclose(out_scalar_pos, 15.0, atol=1e-12)
    np.testing.assert_array_equal(out_zero_thresh, [0.0, 0.0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vectorized_step_matches_sequential_reference_and_get_state(dtype):
    price_ary, tech_ary, turb_ary = _make_arrays(
        T=80, N=10, K=5, seed=19, dtype=dtype, turb_val=10.0
    )
    # Include a zero-price missing day on stock 3 and a turbulence spike
    price_ary[20, 3] = 0.0
    turb_ary[50] = 60.0

    env_fast = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        turbulence_thresh=30.0,
        max_stock=20.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        data_gap=1,
    )
    env_ref = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        turbulence_thresh=30.0,
        max_stock=20.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        data_gap=1,
    )

    np.random.seed(123)
    s_fast = env_fast.reset()
    np.random.seed(123)
    s_ref = env_ref.reset()
    np.testing.assert_allclose(s_fast, _ref_get_state(env_ref, price_ary[0]), rtol=1e-6)

    prev_state = s_fast
    rng = np.random.default_rng(77)
    for step_i in range(env_fast.max_step):
        action = rng.uniform(-1.0, 1.0, size=env_fast.action_dim).astype(np.float32)
        s_fast, r_fast, d_fast, _ = env_fast.step(action)

        # Ensure returned state is a fresh array (does not alias previous step)
        if step_i > 0:
            assert not np.shares_memory(s_fast, prev_state)
        prev_state = s_fast

        # Exact sequential reference step on env_ref
        actions_int = (action * env_ref.max_stock).astype(int)
        env_ref.day += 1
        p = env_ref.price_ary[env_ref.day]
        env_ref.stocks_cd += 1
        if env_ref.turbulence_bool[env_ref.day] == 0:
            min_a = int(env_ref.max_stock * env_ref.min_stock_rate)
            for idx in np.where(actions_int < -min_a)[0]:
                if p[idx] > 0:
                    qty = min(env_ref.stocks[idx], -actions_int[idx])
                    if qty > 0:
                        env_ref.stocks[idx] -= qty
                        env_ref.amount += (
                            float(p[idx]) * qty * (1 - env_ref.sell_cost_pct)
                        )
                        env_ref.stocks_cd[idx] = 0
            for idx in np.where(actions_int > min_a)[0]:
                if p[idx] > 0:
                    uc = float(p[idx]) * (1 + env_ref.buy_cost_pct)
                    if env_ref.amount > 0 and uc > 0:
                        qty = min(int(env_ref.amount // uc), int(actions_int[idx]))
                        while qty > 0 and qty * uc > env_ref.amount:
                            qty -= 1
                        if qty > 0:
                            env_ref.stocks[idx] += qty
                            env_ref.amount -= (
                                float(p[idx]) * qty * (1 + env_ref.buy_cost_pct)
                            )
                            env_ref.stocks_cd[idx] = 0
        else:
            vp = p > 0
            if np.any(vp):
                env_ref.amount += float(
                    np.dot(
                        env_ref.stocks[vp].astype(np.float64),
                        p[vp].astype(np.float64),
                    )
                ) * (1 - env_ref.sell_cost_pct)
                env_ref.stocks[vp] = 0
                env_ref.stocks_cd[vp] = 0
        s_ref = _ref_get_state(env_ref, p)
        tot_ref = env_ref.amount + float(
            np.dot(env_ref.stocks.astype(np.float64), p.astype(np.float64))
        )
        r_ref = (tot_ref - env_ref.total_asset) * env_ref.reward_scaling
        env_ref.total_asset = tot_ref
        env_ref.gamma_reward = env_ref.gamma_reward * env_ref.gamma + r_ref
        d_ref = env_ref.day == env_ref.max_step
        if d_ref:
            r_ref = env_ref.gamma_reward

        assert d_fast == d_ref
        np.testing.assert_allclose(
            env_fast.amount, env_ref.amount, rtol=1e-11, atol=1e-9
        )
        np.testing.assert_allclose(
            env_fast.stocks, env_ref.stocks, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(r_fast, r_ref, rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose(s_fast, s_ref, rtol=1e-5, atol=1e-6)


def test_draw_cumulative_return_and_missing_load_data(tmp_path, monkeypatch):
    price_ary, tech_ary, turb_ary = _make_arrays(T=20, N=4, K=3, seed=5)
    env = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        data_gap=1,
    )

    import torch

    class _FakeAgent:
        device = torch.device("cpu")

        def init(self, net_dim, state_dim, action_dim):
            self.action_dim = action_dim

        def save_load_model(self, cwd, if_save=False):
            pass

        def act(self, s_tensor):
            return torch.zeros(
                (s_tensor.shape[0], self.action_dim), dtype=torch.float32
            )

    # Stub matplotlib.pyplot to verify plt.close() is called and ylabel is set
    plot_calls = {"closed": 0, "ylabel": None, "xlabel": []}
    fake_plt = types.SimpleNamespace(
        plot=lambda *a, **k: None,
        grid=lambda: None,
        title=lambda *a, **k: None,
        xlabel=lambda s: plot_calls["xlabel"].append(s),
        ylabel=lambda s: plot_calls.__setitem__("ylabel", s),
        savefig=lambda p: None,
        close=lambda: plot_calls.__setitem__("closed", plot_calls["closed"] + 1),
    )
    monkeypatch.setitem(__import__("sys").modules, "matplotlib.pyplot", fake_plt)

    args = types.SimpleNamespace(agent=_FakeAgent(), net_dim=32, cwd=str(tmp_path))
    returns = env.draw_cumulative_return(args, torch)
    assert len(returns) == env.max_step
    assert plot_calls["closed"] == 1
    assert plot_calls["xlabel"] == ["day"]
    assert plot_calls["ylabel"] == "multiple of initial_account"
    assert np.isclose(returns[-1], env.episode_return, rtol=1e-12)

    # Missing .npy file raises FileNotFoundError instead of UnboundLocalError
    with pytest.raises(FileNotFoundError):
        env.load_data(str(tmp_path))


def test_consecutive_turbulence_resets_stocks_cd_consistently():
    price_ary = np.array(
        [
            [100.0, 50.0, 0.0],
            [105.0, 48.0, 0.0],
            [106.0, 49.0, 0.0],
            [107.0, 50.0, 0.0],
        ],
        dtype=np.float32,
    )
    tech_ary = np.zeros((4, 2), dtype=np.float32)
    # Consecutive turbulence steps (matching real NASDAQ-100 390x daily repetition)
    turb_ary = np.array([0.0, 50.0, 50.0, 50.0], dtype=np.float32)

    env = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        turbulence_thresh=30.0,
        sell_cost_pct=0.01,
        data_gap=1,
    )
    env.reset()
    env.stocks = np.array([10.0, 20.0, 5.0], dtype=np.float32)
    env.stocks_cd = np.array([3.0, 3.0, 3.0], dtype=np.float32)
    env.amount = 1000.0

    # Step 1: first turbulence step liquidates priced stocks (0, 1) and resets their cd to 0
    env.step(np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(env.stocks, [0.0, 0.0, 5.0])
    np.testing.assert_array_equal(env.stocks_cd, [0.0, 0.0, 4.0])

    # Step 2: consecutive turbulence step with 0 priced holdings still resets valid-priced cd to 0
    env.step(np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(env.stocks, [0.0, 0.0, 5.0])
    np.testing.assert_array_equal(env.stocks_cd, [0.0, 0.0, 5.0])

    # Also verify when all prices are valid
    price_all = np.full((4, 2), 100.0, dtype=np.float32)
    env_all = StockEnvNAS100(
        cwd=None,
        price_ary=price_all,
        tech_ary=np.zeros((4, 2), dtype=np.float32),
        turbulence_ary=np.array([0.0, 50.0, 50.0, 0.0], dtype=np.float32),
        turbulence_thresh=30.0,
        data_gap=1,
    )
    env_all.reset()
    env_all.stocks = np.array([10.0, 0.0], dtype=np.float32)
    env_all.stocks_cd = np.array([2.0, 2.0], dtype=np.float32)
    env_all.step(np.zeros(2, dtype=np.float32))
    np.testing.assert_array_equal(env_all.stocks_cd, [0.0, 0.0])
    env_all.step(np.zeros(2, dtype=np.float32))
    np.testing.assert_array_equal(env_all.stocks_cd, [0.0, 0.0])


def test_get_state_preserves_float64_tech_ary_precision():
    price_ary = np.full((4, 2), 100.0, dtype=np.float32)
    tech_val = np.float64(1.0 + 2.0**-25) * 128.0
    tech_ary = np.full((4, 3), tech_val, dtype=np.float64)
    turb_ary = np.zeros(4, dtype=np.float32)

    env = StockEnvNAS100(
        cwd=None,
        price_ary=price_ary,
        tech_ary=tech_ary,
        turbulence_ary=turb_ary,
        data_gap=1,
    )
    assert env._state_dtype == np.float64
    state = env.reset()
    assert state.dtype == np.float64
    expected_tech = tech_val * (2.0**-7)
    np.testing.assert_allclose(state[-3:], expected_tech, rtol=0.0, atol=0.0)
