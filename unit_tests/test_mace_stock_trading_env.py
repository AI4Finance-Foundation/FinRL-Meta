import numpy as np
import pytest

from meta.env_market_impact.envs.env_mace_stock_trading import (
    EnvParams,
    MACEStockTradingEnv,
)
from meta.env_market_impact.envs.impact_models import (
    ACImpactModel,
    BaselineImpactModel,
    OWImpactModel,
    SqrtImpactModel,
)


def _make_config(prices, volume=1e6, volatility=0.02):
    arr = np.asarray(prices, dtype=np.float32)
    num_days, stock_dim = arr.shape
    return {
        "date_list": [f"2024-01-{d + 1:02d}" for d in range(num_days)],
        "price_array": arr,
        "tech_array": np.zeros((num_days, 2), dtype=np.float32),
        "volatility_array": np.full(
            (num_days, stock_dim), volatility, dtype=np.float32
        ),
        "volume_array": np.full((num_days, stock_dim), volume, dtype=np.float32),
        "adv20_array": np.full((num_days, stock_dim), volume, dtype=np.float32),
        "tbill_rates": np.zeros(num_days, dtype=np.float32),
        "tic_list": [f"STK{i}" for i in range(stock_dim)],
    }


@pytest.mark.parametrize(
    "impact_model",
    [SqrtImpactModel(), ACImpactModel(), OWImpactModel()],
    ids=["sqrt", "ac", "ow"],
)
def test_rejected_buy_does_not_pollute_impact_state(impact_model):
    # initial_capital=100, price=10, max_stock_pct=1.0 -> requests 10 shares;
    # notional=100 + impact_cost > cash -> buy must be rejected with zero impact mutation.
    cfg = _make_config([[10.0], [10.0], [10.0]], volume=10.0, volatility=0.05)
    env = MACEStockTradingEnv(
        cfg,
        params=EnvParams(
            max_stock_pct=1.0,
            max_trade_volume_pct=1.0,
            use_obs_normalizer=False,
        ),
        impact_model=impact_model,
        initial_capital=100.0,
    )
    env.reset()
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))

    assert info["trades"] == []
    assert info["cash"] == pytest.approx(100.0)
    assert env.stocks[0] == 0
    assert impact_model.get_perm_state("STK0") == 0.0
    history = impact_model.get_impact_history()
    assert history["permanent_impact"].iloc[0] == 0.0
    if hasattr(impact_model, "_transient_states"):
        assert impact_model._transient_states.get("STK0", 0.0) == 0.0


def test_accepted_buy_still_updates_permanent_impact():
    model = SqrtImpactModel(perm_half_life_days=5.0)
    cfg = _make_config([[10.0], [10.0], [10.0]], volume=1000.0, volatility=0.05)
    env = MACEStockTradingEnv(
        cfg,
        params=EnvParams(
            max_stock_pct=0.5,
            max_trade_volume_pct=0.5,
            use_obs_normalizer=False,
        ),
        impact_model=model,
        initial_capital=1000.0,
    )
    env.reset()
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))

    assert len(info["trades"]) == 1
    assert env.stocks[0] > 0
    assert model.get_impact_history()["permanent_impact"].iloc[0] > 0.0


def test_non_terminal_reward_does_not_peek_at_next_day_price():
    # Both runs have identical prices on days 0 and 1 (100 -> 100), differing only on day 2 (200 vs 50).
    # Step 1 reward, moments, peak, and drawdown must be identical regardless of day 2's price.
    cfg_jump = _make_config([[100.0], [100.0], [200.0]])
    cfg_drop = _make_config([[100.0], [100.0], [50.0]])

    env_jump = MACEStockTradingEnv(
        cfg_jump,
        params=EnvParams(
            max_stock_pct=0.5,
            max_trade_volume_pct=0.5,
            use_obs_normalizer=False,
        ),
        impact_model=BaselineImpactModel(basis_points=0),
        initial_capital=1000.0,
    )
    env_drop = MACEStockTradingEnv(
        cfg_drop,
        params=EnvParams(
            max_stock_pct=0.5,
            max_trade_volume_pct=0.5,
            use_obs_normalizer=False,
        ),
        impact_model=BaselineImpactModel(basis_points=0),
        initial_capital=1000.0,
    )

    env_jump.reset()
    env_drop.reset()

    _, r1_jump, term1_j, _, _ = env_jump.step(np.array([1.0], dtype=np.float32))
    _, r1_drop, term1_d, _, _ = env_drop.step(np.array([1.0], dtype=np.float32))

    assert term1_j is False and term1_d is False
    assert r1_jump == pytest.approx(0.0)
    assert r1_drop == pytest.approx(0.0)
    assert env_jump.mu_prev == pytest.approx(0.0)
    assert env_drop.mu_prev == pytest.approx(0.0)
    assert env_jump.peak == pytest.approx(1000.0)
    assert env_drop.peak == pytest.approx(1000.0)


@pytest.mark.parametrize(
    "final_price,expected_r_t",
    [(200.0, 0.5), (50.0, -0.25)],
)
def test_terminal_step_reward_reflects_final_day_return(final_price, expected_r_t):
    # Day 0: 100, Day 1: 100 (buy 5 shares -> 500 cash + 500 stock = 1000 total),
    # Day 2 (terminal): price moves to final_price -> 5*final_price + 500 cash.
    cfg = _make_config([[100.0], [100.0], [final_price]])
    env = MACEStockTradingEnv(
        cfg,
        params=EnvParams(
            max_stock_pct=0.5,
            max_trade_volume_pct=0.5,
            horizon=20,
            use_obs_normalizer=False,
        ),
        impact_model=BaselineImpactModel(basis_points=0),
        initial_capital=1000.0,
    )
    env.reset()
    _, _, term1, _, _ = env.step(np.array([1.0], dtype=np.float32))
    assert term1 is False
    assert env.mu_prev == pytest.approx(0.0)

    mu_before_terminal = env.mu_prev
    m2_before_terminal = env.m2_prev
    _, _, term2, _, _ = env.step(np.array([0.0], dtype=np.float32))
    assert term2 is True

    expected_asset = 500.0 + 5.0 * final_price
    assert env.total_asset == pytest.approx(expected_asset)
    assert env.episode_return == pytest.approx(expected_asset / 1000.0)

    expected_mu = (1.0 - env.alpha) * mu_before_terminal + env.alpha * expected_r_t
    expected_m2 = (1.0 - env.alpha) * m2_before_terminal + env.alpha * (expected_r_t**2)
    assert env.mu_prev == pytest.approx(expected_mu)
    assert env.m2_prev == pytest.approx(expected_m2)


def test_multi_step_episode_with_obs_normalizer():
    cfg = _make_config([[100.0, 50.0], [102.0, 51.0], [101.0, 53.0], [105.0, 52.0]])
    env = MACEStockTradingEnv(
        cfg,
        params=EnvParams(max_stock_pct=0.4, use_obs_normalizer=True),
        impact_model=SqrtImpactModel(),
        initial_capital=10000.0,
    )
    obs, _ = env.reset()
    assert obs.shape == (env.state_dim,)
    assert np.all(np.isfinite(obs))

    terminated = False
    steps = 0
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.5, 0.5], dtype=np.float32)
        )
        assert truncated is False
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert info["cash"] >= 0.0
        steps += 1

    assert steps == 3
    assert env.episode_return > 0.0
