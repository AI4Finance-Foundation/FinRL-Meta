from __future__ import annotations

import numpy as np
import pytest

from meta.env_market_impact.envs.env_portfolio_optimization_impact import (
    PortfolioOptimizationImpactEnv,
)
from meta.env_market_impact.envs.impact_models import (
    ACImpactModel,
    BaselineImpactModel,
    ImpactModel,
    OWImpactModel,
    SqrtImpactModel,
    TradeImpact,
)


def _make_config(
    num_days: int = 10,
    stock_dim: int = 5,
    prices: np.ndarray = None,
    volatility: float = 0.02,
    volume: float = 1e6,
    seed: int = 123,
) -> dict:
    rng = np.random.default_rng(seed)
    if prices is None:
        prices = rng.uniform(50.0, 150.0, size=(num_days, stock_dim)).astype(np.float32)
    else:
        prices = np.asarray(prices, dtype=np.float32)
        num_days, stock_dim = prices.shape
    return {
        "date_list": [f"2024-01-{d + 1:02d}" for d in range(num_days)],
        "price_array": prices,
        "tech_array": rng.normal(0.0, 1.0, size=(num_days, 3)).astype(np.float32),
        "volatility_array": np.full(
            (num_days, stock_dim), volatility, dtype=np.float32
        ),
        "volume_array": np.full((num_days, stock_dim), volume, dtype=np.float32),
        "tic_list": [f"STK{i}" for i in range(stock_dim)],
    }


@pytest.mark.parametrize(
    "model_cls",
    [BaselineImpactModel, SqrtImpactModel, ACImpactModel, OWImpactModel],
    ids=["baseline", "sqrt", "ac", "ow"],
)
def test_impact_model_batch_matches_scalar_and_history(model_cls):
    rng = np.random.default_rng(7)
    n_assets, n_days = 30, 15
    symbols = [f"A{i}" for i in range(n_assets)]

    m_scalar = model_cls()
    m_batch = model_cls()
    indices = m_batch.register_symbols(symbols)

    for day in range(n_days):
        ts = rng.integers(-2000, 2000, size=n_assets).astype(np.float64)
        if day == 0:
            ts[:4] = 0.0
        prices = rng.uniform(25.0, 250.0, size=n_assets)
        vols = rng.uniform(0.01, 0.05, size=n_assets)
        vols_volume = rng.uniform(1e5, 5e6, size=n_assets)
        if day == 1:
            vols_volume[5] = 0.0

        scalar_costs = np.zeros(n_assets, dtype=np.float64)
        scalar_shifts = np.zeros(n_assets, dtype=np.float64)
        for i in range(n_assets):
            res = m_scalar.apply_trade(
                ts[i], prices[i], vols[i], vols_volume[i], symbols[i]
            )
            scalar_costs[i] = res.cost
            scalar_shifts[i] = res.price_shift

        batch_costs, batch_shifts = m_batch.apply_trades_batch(
            ts, prices, vols, vols_volume, symbol_indices=indices
        )

        np.testing.assert_allclose(batch_costs, scalar_costs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(batch_shifts, scalar_shifts, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            m_batch.get_perm_state_array(symbols),
            m_scalar.get_perm_state_array(symbols),
            rtol=1e-6,
            atol=1e-6,
        )

        m_scalar.end_day(f"2024-01-{day + 1:02d}")
        m_batch.end_day(f"2024-01-{day + 1:02d}")

    h_scalar = (
        m_scalar.get_impact_history()
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    h_batch = (
        m_batch.get_impact_history()
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    assert list(h_batch.columns) == ["date", "symbol", "permanent_impact"]
    assert len(h_batch) == len(h_scalar)
    if len(h_scalar) > 0:
        np.testing.assert_allclose(
            h_batch["permanent_impact"].to_numpy(),
            h_scalar["permanent_impact"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )


def test_impact_model_state_view_and_try_apply_atomicity():
    model = OWImpactModel(half_life_days=0.5, perm_half_life_days=5.0)
    symbols = ["S0", "S1", "S2"]
    idx = model.register_symbols(symbols)

    # Un-traded symbols must not appear in history or active dict
    model.end_day("2024-01-01")
    assert model.get_impact_history().empty
    assert len(model._perm_state) == 0
    assert len(model._transient_states) == 0

    # Rejected try_apply_trades_batch must not mutate permanent or transient state
    committed, costs, shifts = model.try_apply_trades_batch(
        np.array([100.0, 200.0]),
        np.array([50.0, 60.0]),
        np.array([0.02, 0.03]),
        np.array([1000.0, 1000.0]),
        idx[:2],
        cash_limit=1.0,
    )
    assert not committed
    assert costs.sum() > 0.0
    assert shifts[0] > 0.0
    assert model.get_perm_state("S0") == 0.0
    assert "S0" not in model._transient_states
    assert model._transient_states.get("S0") == 0.0
    assert model._transient_states.get("S0", None) is None

    # Direct view setitem / pop / rollback compatibility
    model._perm_state["S1"] = 1.25
    model._transient_states["S1"] = 0.5
    assert model.get_perm_state("S1") == pytest.approx(1.25)
    assert model._transient_states.get("S1") == pytest.approx(0.5)
    popped = model._transient_states.pop("S1", None)
    assert popped == pytest.approx(0.5)
    assert "S1" not in model._transient_states
    assert model._transient_states.get("S1") == 0.0


@pytest.mark.parametrize(
    "model_cls",
    [BaselineImpactModel, SqrtImpactModel, ACImpactModel, OWImpactModel],
    ids=["baseline", "sqrt", "ac", "ow"],
)
def test_portfolio_impact_env_sell_before_buy_and_non_negative_cash(model_cls):
    # Asset 0 starts at 100% weight; target flips completely to Asset 1 (higher index)
    # with high impact cost so naive buy-before-sell or unguarded buys produce negative cash.
    prices = np.full((6, 2), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.2, volume=1e4)
    init_state = {"cash": 0.0, "holdings": np.array([1000.0, 0.0], dtype=np.float32)}
    model = model_cls()
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=1e5,
        max_trade_volume_pct=1.0,
        impact_model=model,
        initial_portfolio_state=init_state,
    )
    obs, _ = env.reset(options={"reset_impact_model": True})
    assert obs.dtype == np.float32
    assert env.cash == pytest.approx(0.0)

    # Target 100% Asset 1 (logit -100 for cash and Asset 0, 0 for Asset 1)
    actions = np.array([-100.0, -100.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(actions)

    # Must execute sells first, stay strictly non-negative in cash, and never short
    assert info["cash"] >= 0.0
    assert env.cash >= 0.0
    assert env.holdings[0] == 0.0
    assert env.holdings[1] > 0.0
    sides = [t["side"] for t in info["trades"]]
    assert sides == ["sell", "buy"]
    # No implicit leverage: sum of weights == 1.0 and all weights in [0, 1]
    assert np.all(env._current_weights >= -1e-6)
    assert np.all(env._current_weights <= 1.0 + 1e-6)
    assert env._current_weights.sum() == pytest.approx(1.0, abs=1e-5)


def test_portfolio_impact_env_permutation_invariance_of_buy_scaling():
    # Reordering identical assets must yield identical scaled buy shares under cash constraint
    prices = np.full((4, 3), 50.0, dtype=np.float32)
    cfg_a = _make_config(prices=prices, volatility=0.05, volume=1e5)
    cfg_b = {
        **cfg_a,
        "tic_list": ["STK2", "STK0", "STK1"],
    }
    env_a = PortfolioOptimizationImpactEnv(
        cfg_a,
        initial_amount=1000.0,
        max_trade_volume_pct=1.0,
        impact_model=ACImpactModel(alpha=5.0, beta=5.0, epsilon=0.01),
    )
    env_b = PortfolioOptimizationImpactEnv(
        cfg_b,
        initial_amount=1000.0,
        max_trade_volume_pct=1.0,
        impact_model=ACImpactModel(alpha=5.0, beta=5.0, epsilon=0.01),
    )
    env_a.reset()
    env_b.reset()

    # Request 40% cash, 20% each stock -> after 50% cash reserve, buy requests exceed remaining cash
    # Use all-in weights on 3 stocks where impact pushes total buy cost over cash
    act_a = np.array([-50.0, 0.0, 0.0, 0.0], dtype=np.float32)
    act_b = np.array([-50.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info_a = env_a.step(act_a)
    _, _, _, _, info_b = env_b.step(act_b)

    assert info_a["cash"] >= 0.0
    assert info_b["cash"] >= 0.0
    np.testing.assert_allclose(env_a.holdings, env_b.holdings, atol=1e-6)
    assert info_a["total_buy_value"] == pytest.approx(
        info_b["total_buy_value"], rel=1e-12
    )


def test_portfolio_impact_env_handles_zero_nan_prices_volumes_and_custom_model():
    class CustomModel(ImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            cost = 0.001 * abs(trade_size) * price
            return TradeImpact(cost=cost, price_shift=0.0)

    prices = np.array(
        [
            [100.0, 50.0, 0.0],
            [100.0, np.nan, -5.0],
            [110.0, 50.0, 25.0],
        ],
        dtype=np.float32,
    )
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    cfg["volume_array"][1, 1] = np.nan
    cfg["volume_array"][1, 2] = -100.0

    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10000.0,
        impact_model=CustomModel(),
    )
    obs, _ = env.reset()
    assert np.all(np.isfinite(obs))

    next_obs, reward, _, _, info = env.step(
        np.array([0.0, 0.5, 0.5, 0.5], dtype=np.float32)
    )
    assert np.all(np.isfinite(next_obs))
    assert np.isfinite(reward)
    assert info["cash"] >= 0.0
    # Non-positive / NaN price stocks (1 and 2) must have zero trades on day 1
    traded_idx = {t["stock_idx"] for t in info["trades"]}
    assert traded_idx == {0}
