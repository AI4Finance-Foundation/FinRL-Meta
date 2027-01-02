from __future__ import annotations

import numpy as np
import pytest

from meta.env_market_impact.envs.env_margin_trader_impact import (
    MarginTraderImpactEnv,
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
    num_days: int = 8,
    stock_dim: int = 5,
    prices: np.ndarray = None,
    volatility: float = 0.02,
    volume: float = 1e6,
    seed: int = 42,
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
    [SqrtImpactModel, ACImpactModel, OWImpactModel],
    ids=["sqrt", "ac", "ow"],
)
def test_rejected_buy_and_sell_do_not_pollute_impact_state(model_cls):
    # Rejected buy: notional == long_cash, impact_cost > 0 -> total_cost > long_cash
    cfg = _make_config(
        prices=np.full((4, 1), 10.0, dtype=np.float32),
        volatility=0.5,
        volume=100.0,
    )
    model = model_cls()
    env = MarginTraderImpactEnv(
        cfg,
        initial_capital=1000.0,
        max_stock_pct=1.0,
        margin_rate=1.0,
        long_short_ratio=1e9,
        max_trade_volume_pct=1.0,
        impact_model=model,
    )
    env.reset()
    # Direct _buy_long where notional == long_cash and impact pushes total_cost > long_cash
    val, cost = env._buy_long(
        0,
        100,
        np.array([10.0], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        np.array([100.0], dtype=np.float64),
    )
    assert val == 0.0 and cost == 0.0
    assert env.stocks[0] == 0.0
    assert model.get_perm_state("STK0") == 0.0
    if hasattr(model, "_transient_states"):
        assert "STK0" not in model._transient_states

    # In step(), cash-constrained batch buy scales down safely to <= long_cash
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert env.long_cash >= 0.0
    assert env.stocks[0] > 0.0
    if info["trades"]:
        assert info["trades"][0]["shares"] < 100

    # Rejected sell in batch step: extreme volatility so impact_cost > notional -> proceeds <= 0
    cfg2 = _make_config(
        prices=np.full((4, 1), 10.0, dtype=np.float32),
        volatility=50.0,
        volume=10.0,
    )
    model2 = model_cls()
    init_ms = {
        "long_cash": 0.0,
        "loan": 0.0,
        "long_equity": 100.0,
        "short_limit": 0.0,
        "short_credit": 0.0,
        "short_equity": 0.0,
        "stocks": np.array([10.0], dtype=np.float64),
    }
    env2 = MarginTraderImpactEnv(
        cfg2,
        initial_capital=100.0,
        max_stock_pct=1.0,
        max_trade_volume_pct=1.0,
        impact_model=model2,
        initial_margin_state=init_ms,
    )
    env2.reset()
    _, _, _, _, info2 = env2.step(np.array([-1.0], dtype=np.float32))
    assert all(t["side"] != "sell" for t in info2["trades"])
    assert env2.stocks[0] == 10.0
    assert model2.get_perm_state("STK0") == 0.0


def test_underwater_margin_adjust_conserves_equity():
    cfg = _make_config(
        prices=np.full((3, 2), 100.0, dtype=np.float32),
        volatility=0.02,
        volume=1e6,
    )

    # Long account underwater: cash=0, loan=1200, 8 shares @ 100 (mv=800) -> equity=-400
    # After full liquidation (proceeds ~ 800 - impact), loan can only be repaid by ~800,
    # leaving loan ~ 400 and equity strictly equal to -400 - impact (never +400).
    model_l = SqrtImpactModel()
    env_l = MarginTraderImpactEnv(
        cfg,
        initial_capital=1000.0,
        max_stock_pct=1.0,
        margin_rate=2.0,
        long_short_ratio=1e9,
        max_trade_volume_pct=1.0,
        impact_model=model_l,
    )
    env_l.reset()
    env_l.long_cash = 0.0
    env_l.loan = 1200.0
    env_l.stocks = np.array([3.0, 5.0], dtype=np.float64)
    env_l._update_equities(np.array([100.0, 100.0], dtype=np.float64))
    eq_before = env_l.long_equity
    assert eq_before == pytest.approx(-400.0)

    env_l._margin_adjust_long(
        np.array([100.0, 100.0], dtype=np.float64),
        np.array([0.02, 0.02], dtype=np.float64),
        np.array([1e6, 1e6], dtype=np.float64),
    )
    assert np.all(env_l.stocks == 0.0)
    assert env_l.long_cash == pytest.approx(0.0)
    # Accounting identity: long_equity == long_cash + long_mv - loan
    assert env_l.long_equity == pytest.approx(env_l.long_cash - env_l.loan, abs=1e-9)
    # Equity must only decrease by liquidation impact cost, never jump upward
    assert env_l.long_equity < eq_before
    assert env_l.long_equity > eq_before - 5.0

    # Short account underwater: short_limit=0, short_credit=600, -10 shares @ 100 (mv=1000)
    # Equity = 600 - 0 - 1000 = -400. After covering all 10 shares (~1000 - impact),
    # short_limit=0, short_mv=0, short_credit ~ -400 - impact -> equity strictly conserved!
    model_s = SqrtImpactModel()
    env_s = MarginTraderImpactEnv(
        cfg,
        initial_capital=1000.0,
        max_stock_pct=1.0,
        margin_rate=2.0,
        long_short_ratio=1e-9,
        max_trade_volume_pct=1.0,
        impact_model=model_s,
    )
    env_s.reset()
    env_s.short_limit = 0.0
    env_s.short_credit = 600.0
    env_s.stocks = np.array([-4.0, -6.0], dtype=np.float64)
    env_s._update_equities(np.array([100.0, 100.0], dtype=np.float64))
    seq_before = env_s.short_equity
    assert seq_before == pytest.approx(-400.0)

    env_s._margin_adjust_short(
        np.array([100.0, 100.0], dtype=np.float64),
        np.array([0.02, 0.02], dtype=np.float64),
        np.array([1e6, 1e6], dtype=np.float64),
    )
    assert np.all(env_s.stocks == 0.0)
    assert env_s.short_limit == pytest.approx(0.0)
    assert env_s.short_equity == pytest.approx(env_s.short_credit, abs=1e-9)
    assert env_s.short_equity < seq_before
    assert env_s.short_equity > seq_before - 5.0


def test_cover_short_does_not_affect_long_positions():
    cfg = _make_config(
        prices=np.full((3, 2), 100.0, dtype=np.float32),
        volatility=0.02,
        volume=1e6,
    )
    env = MarginTraderImpactEnv(
        cfg, initial_capital=1000.0, impact_model=SqrtImpactModel()
    )
    env.reset()
    env.stocks = np.array([10.0, -6.0], dtype=np.float64)
    p = np.array([100.0, 100.0], dtype=np.float64)
    v = np.array([0.02, 0.02], dtype=np.float64)
    vol = np.array([1e6, 1e6], dtype=np.float64)

    # Calling _cover_short on a long position must be a no-op
    val, cost = env._cover_short(0, 5, p, v, vol)
    assert val == 0.0 and cost == 0.0
    assert env.stocks[0] == 10.0

    # Calling _cover_short on a short position covers up to abs(short_holding)
    val2, _ = env._cover_short(1, 10, p, v, vol)
    assert val2 == pytest.approx(600.0)
    assert env.stocks[1] == 0.0


def test_position_flipping_and_cooldown_reset():
    cfg = _make_config(
        prices=np.full((4, 2), 100.0, dtype=np.float32),
        volatility=0.02,
        volume=1e6,
    )
    env = MarginTraderImpactEnv(
        cfg, initial_capital=1e6, max_stock_pct=0.5, impact_model=ACImpactModel()
    )
    env.reset()
    env.stocks = np.array([100.0, -100.0], dtype=np.float64)

    # Flip stock 0 long -> short and stock 1 short -> long
    _, _, _, _, info = env.step(np.array([-1.0, 1.0], dtype=np.float32))
    sides_by_stock = {}
    for tr in info["trades"]:
        sides_by_stock.setdefault(tr["stock_idx"], []).append(
            (tr["side"], tr["shares"])
        )
    assert len(sides_by_stock[0]) == 2
    assert sides_by_stock[0][0][0] == "sell"
    assert sides_by_stock[0][1][0] == "short"
    assert len(sides_by_stock[1]) == 2
    assert sides_by_stock[1][0][0] == "cover"
    assert sides_by_stock[1][1][0] == "buy"
    assert env.stocks_cool_down[0] == 0
    assert env.stocks_cool_down[1] == 0


@pytest.mark.parametrize(
    "model_cls",
    [BaselineImpactModel, SqrtImpactModel, ACImpactModel, OWImpactModel],
    ids=["baseline", "sqrt", "ac", "ow"],
)
def test_batch_step_matches_single_trade_execution_when_unconstrained(model_cls):
    rng = np.random.default_rng(101)
    cfg = _make_config(num_days=10, stock_dim=12, seed=101)
    actions_seq = rng.uniform(-1.0, 1.0, size=(9, 12)).astype(np.float32)

    env_batch = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e9,
        max_stock_pct=0.02,
        impact_model=model_cls(),
    )
    env_ref = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e9,
        max_stock_pct=0.02,
        impact_model=model_cls(),
    )
    # Force reference path by disabling batch preview
    env_ref._can_preview_batch = False

    s_b, _ = env_batch.reset()
    s_r, _ = env_ref.reset()
    np.testing.assert_allclose(s_b, s_r, atol=1e-6)

    for t in range(9):
        env_ref._can_preview_batch = False
        s_b, r_b, d_b, _, i_b = env_batch.step(actions_seq[t])
        s_r, r_r, d_r, _, i_r = env_ref.step(actions_seq[t])
        assert d_b == d_r
        assert r_b == pytest.approx(r_r, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(s_b, s_r, rtol=1e-5, atol=1e-5)
        assert i_b["total_buy_value"] == pytest.approx(i_r["total_buy_value"], rel=1e-9)
        assert i_b["total_sell_value"] == pytest.approx(
            i_r["total_sell_value"], rel=1e-9
        )
        assert i_b["cost"] == pytest.approx(i_r["cost"], rel=1e-9)


def test_non_finite_inputs_and_custom_impact_model_fallback():
    class FixedFeeModel(ImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            return TradeImpact(cost=0.0005 * abs(trade_size) * price, price_shift=0.0)

    prices = np.array(
        [
            [100.0, 50.0, 25.0],
            [100.0, np.nan, -10.0],
            [105.0, 55.0, 30.0],
        ],
        dtype=np.float32,
    )
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    cfg["volume_array"][1, 1] = np.nan
    cfg["volume_array"][1, 2] = -50.0

    env = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.2,
        impact_model=FixedFeeModel(),
    )
    obs, _ = env.reset()
    assert np.all(np.isfinite(obs))

    next_obs, reward, _, _, info = env.step(
        np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    )
    assert np.all(np.isfinite(next_obs))
    assert np.isfinite(reward)
    assert info["trades"] == []
