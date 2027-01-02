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


def test_sell_only_short_only_step_batch_matches_single():
    prices = np.full((5, 3), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e6)
    actions_seq = [
        np.array([-1.0, -0.5, 0.0], dtype=np.float32),
        np.array([0.0, -1.0, -0.8], dtype=np.float32),
    ]

    env_b = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e6,
        max_stock_pct=0.1,
        impact_model=SqrtImpactModel(),
    )
    env_r = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e6,
        max_stock_pct=0.1,
        impact_model=SqrtImpactModel(),
    )
    s_b, _ = env_b.reset()
    s_r, _ = env_r.reset()
    np.testing.assert_allclose(s_b, s_r, atol=1e-6)

    for act in actions_seq:
        env_r._can_preview_batch = False
        s_b, r_b, _, _, i_b = env_b.step(act)
        s_r, r_r, _, _, i_r = env_r.step(act)
        assert any(t["side"] == "short" for t in i_b["trades"])
        assert r_b == pytest.approx(r_r, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(s_b, s_r, rtol=1e-5, atol=1e-5)
        assert i_b["total_sell_value"] == pytest.approx(
            i_r["total_sell_value"], rel=1e-9
        )


def test_partial_margin_adjust_preserves_larger_long_and_short_positions():
    prices = np.full((4, 3), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.01, volume=1e6)

    # 1) Partial long liquidation: day-1 long_mv = 2000 + 9500 + 18000 = 29,500,
    #    loan = 15,000 -> long_equity = 14,500 -> shortfall = 500 (< $2,000 STK0),
    #    so larger holdings STK1 (100) and STK2 (200) must remain untouched.
    env_l = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.5,
        impact_model=BaselineImpactModel(basis_points=10),
        initial_margin_state={
            "long_cash": 0.0,
            "loan": 15_000.0,
            "long_equity": 17_000.0,
            "short_limit": 10_000.0,
            "short_credit": 20_000.0,
            "short_equity": 10_000.0,
            "stocks": np.array([20.0, 100.0, 200.0], dtype=np.float64),
        },
    )
    env_l.reset(options={"reset_impact_model": True})
    env_l._prices_f64[1] = np.array([100.0, 95.0, 90.0], dtype=np.float64)
    env_l._margin_adjust_long(
        env_l._prices_f64[1],
        env_l._vol_f64[1],
        env_l._volume_f64[1],
    )
    assert env_l.stocks[0] == pytest.approx(0.0)
    assert env_l.stocks[1] == pytest.approx(100.0)
    assert env_l.stocks[2] == pytest.approx(200.0)

    # 2) Partial short cover: short_mv = 32,000, short_limit = 0, short_equity = 15,750 ->
    #    max_borrow = 31,500 -> shortfall = 500 (< $2,000 STK0), leaving larger shorts untouched.
    env_s = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.5,
        impact_model=BaselineImpactModel(basis_points=10),
        initial_margin_state={
            "long_cash": 10_000.0,
            "loan": 10_000.0,
            "long_equity": 10_000.0,
            "short_limit": 0.0,
            "short_credit": 47_750.0,
            "short_equity": 15_750.0,
            "stocks": np.array([-20.0, -100.0, -200.0], dtype=np.float64),
        },
    )
    env_s.reset(options={"reset_impact_model": True})
    env_s._margin_adjust_short(
        env_s._prices_f64[1],
        env_s._vol_f64[1],
        env_s._volume_f64[1],
    )
    assert env_s.stocks[0] == pytest.approx(0.0)
    assert env_s.stocks[1] == pytest.approx(-100.0)
    assert env_s.stocks[2] == pytest.approx(-200.0)


def test_ow_mixed_zero_volume_batch_no_index_error_or_zero_key_pollution():
    prices = np.full((4, 4), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.05, volume=1e6)
    # Mix positive and zero/NaN volumes in the same batched step
    cfg["volume_array"][0, 1] = 0.0
    cfg["volume_array"][0, 3] = np.nan

    model = OWImpactModel()
    env = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e6,
        max_stock_pct=0.2,
        impact_model=model,
        initial_stocks=np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64),
    )
    env.reset()

    p0 = env._prices_f64[0]
    v0 = env._vol_f64[0]
    vol0 = env._volume_f64[0]
    tp = env._calculate_turnover_percentiles(p0, vol0)
    all_idx = np.arange(4, dtype=np.intp)
    empty_idx = np.empty(0, dtype=np.intp)

    # Phase 1a sell_long with mixed positive & zero/NaN volumes (all accepted)
    trades_sell = []
    env._execute_batch_trades(
        p0,
        v0,
        vol0,
        all_idx,
        empty_idx,
        np.array([-50, -50, -50, -50], dtype=np.int64),
        tp,
        trades_sell,
    )
    assert [t["stock_idx"] for t in trades_sell] == [0, 1, 2, 3]
    assert "STK0" in model._perm_state and "STK0" in model._transient_states
    assert "STK2" in model._perm_state and "STK2" in model._transient_states
    assert "STK1" not in model._perm_state and "STK1" not in model._transient_states
    assert "STK3" not in model._perm_state and "STK3" not in model._transient_states

    # Phase 2b buy_long with mixed positive & zero/NaN volumes (all accepted)
    trades_buy = []
    env._execute_batch_trades(
        p0,
        v0,
        vol0,
        empty_idx,
        all_idx,
        np.array([50, 50, 50, 50], dtype=np.int64),
        tp,
        trades_buy,
    )
    assert [t["stock_idx"] for t in trades_buy] == [0, 1, 2, 3]
    assert "STK1" not in model._perm_state and "STK1" not in model._transient_states
    assert "STK3" not in model._perm_state and "STK3" not in model._transient_states
    assert model._transient_states["STK0"] > 0.0
    assert model._transient_states["STK2"] > 0.0


def test_reset_preserves_spaces_and_negative_volatility_sanitized():
    prices = np.full((4, 3), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    cfg["volatility_array"][1, 0] = -0.5
    cfg["volatility_array"][1, 1] = np.nan

    env = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.2,
        impact_model=SqrtImpactModel(),
    )
    assert np.all(env._vol_f64 >= 0.0)
    obs_space_id = id(env.observation_space)
    act_space_id = id(env.action_space)
    env.reset()
    env.reset()
    assert id(env.observation_space) == obs_space_id
    assert id(env.action_space) == act_space_id


def test_nan_and_nonpositive_prices_preserve_existing_long_and_short_holdings():
    prices = np.array(
        [
            [np.nan, 0.0, -5.0],
            [100.0, 100.0, 100.0],
            [np.nan, np.nan, np.nan],
            [100.0, 100.0, 100.0],
        ],
        dtype=np.float32,
    )
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)

    for act in (
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([-1.0, -1.0, -1.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
    ):
        init_ms = {
            "long_cash": 10_000.0,
            "loan": 0.0,
            "long_equity": 22_500.0,
            "short_limit": 5_000.0,
            "short_credit": 20_000.0,
            "short_equity": 10_000.0,
            "stocks": np.array([100.0, -50.0, 25.0], dtype=np.float64),
        }
        env = MarginTraderImpactEnv(
            cfg,
            initial_capital=1e5,
            max_stock_pct=0.5,
            impact_model=SqrtImpactModel(),
            initial_margin_state=init_ms,
        )
        env.reset(options={"reset_impact_model": True})
        limit_before = env.short_limit

        # Step 1 trades at day-0 (NaN/0/-5) and marks to day-1 (100, 100, 100)
        _, reward, _, _, info = env.step(act)
        assert info["trades"] == []
        np.testing.assert_allclose(env.stocks, [100.0, -50.0, 25.0])
        assert env.long_equity == pytest.approx(22_500.0)
        assert env.short_equity == pytest.approx(10_000.0)
        assert env.short_limit == pytest.approx(limit_before)
        assert np.isfinite(reward)

        # Step 2 trades at day-1 (100) and marks to day-2 (NaN) without wiping positions
        _, reward2, _, _, _ = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        assert np.isfinite(reward2)
        assert env.stocks[0] > 0.0
        assert env.stocks[1] < 0.0
        assert env.stocks[2] > 0.0

    # Direct _execute_batch_trades call with NaN/<=0 prices must also gate Phase 2a/2b
    env_direct = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.5,
        impact_model=SqrtImpactModel(),
        initial_margin_state=init_ms,
    )
    env_direct.reset(options={"reset_impact_model": True})
    p_bad = np.array([np.nan, 0.0, -10.0], dtype=np.float64)
    v_ok = np.array([0.02, 0.02, 0.02], dtype=np.float64)
    vol_ok = np.array([1e5, 1e5, 1e5], dtype=np.float64)
    tp = env_direct._calculate_turnover_percentiles(
        np.array([100.0, 100.0, 100.0]), vol_ok
    )
    trades_direct = []
    env_direct._execute_batch_trades(
        p_bad,
        v_ok,
        vol_ok,
        np.array([0, 1], dtype=np.intp),
        np.array([1, 2], dtype=np.intp),
        np.array([-100, -50, 50], dtype=np.int64),
        tp,
        trades_direct,
    )
    assert trades_direct == []
    np.testing.assert_allclose(env_direct.stocks, [100.0, -50.0, 25.0])


def test_rejected_sell_long_during_flip_does_not_open_short():
    # Extreme volatility causes Phase 1a sell_long impact > notional (proceeds <= 0),
    # so the long position stays positive and Phase 2a must NOT open a short on it.
    prices = np.full((4, 1), 10.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=50.0, volume=10.0)
    init_ms = {
        "long_cash": 0.0,
        "loan": 0.0,
        "long_equity": 100.0,
        "short_limit": 500.0,
        "short_credit": 700.0,
        "short_equity": 200.0,
        "stocks": np.array([10.0], dtype=np.float64),
    }
    model = SqrtImpactModel()
    env = MarginTraderImpactEnv(
        cfg,
        initial_capital=300.0,
        max_stock_pct=1.0,
        max_trade_volume_pct=1.0,
        impact_model=model,
        initial_margin_state=init_ms,
    )
    env.reset(options={"reset_impact_model": True})
    limit_before = env.short_limit

    _, _, _, _, info = env.step(np.array([-2.0], dtype=np.float32))
    assert all(t["side"] not in ("sell", "short") for t in info["trades"])
    assert env.stocks[0] == pytest.approx(10.0)
    assert env.short_limit == pytest.approx(limit_before)
    assert model.get_perm_state("STK0") == 0.0


def test_cross_pr_ow_subclass_and_base_not_implemented_compat(monkeypatch):
    # 1) Custom ImpactModel subclass inheriting a base preview_trades_batch that
    #    raises NotImplementedError (post-#383 shape) must not crash or enter batch path.
    def _base_not_impl(self, *args, **kwargs):
        raise NotImplementedError("base preview_trades_batch")

    monkeypatch.setattr(
        ImpactModel, "preview_trades_batch", _base_not_impl, raising=False
    )

    class CustomNoBatchModel(ImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            return TradeImpact(cost=0.001 * abs(trade_size) * price, price_shift=0.0)

    prices = np.full((5, 2), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    env_custom = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.2,
        impact_model=CustomNoBatchModel(),
    )
    assert not env_custom._can_preview_batch
    env_custom.reset()
    _, _, _, _, info_custom = env_custom.step(np.array([0.5, -0.5], dtype=np.float32))
    assert len(info_custom["trades"]) == 2

    # 2) Subclass of OWImpactModel inheriting _supports_vectorized_batch=True and
    #    preview_trades_batch/apply_trades_batch from OWImpactModel (post-#383 shape)
    #    must commit BOTH _perm_state AND _transient_states on sell_long & buy_long.
    class TrackedOWModel(OWImpactModel):
        pass

    def _ow_preview(
        self,
        trade_sizes,
        prices,
        volatilities,
        volumes,
        symbols=None,
        symbol_indices=None,
    ):
        # Non-mutating preview compatible with both pre-#383 and post-#383 OWImpactModel
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        if hasattr(self, "_compute_batch"):
            if symbol_indices is not None:
                idx = np.asarray(symbol_indices, dtype=np.intp)
            elif hasattr(self, "_symbol_to_idx"):
                idx = np.array([self._symbol_to_idx[s] for s in symbols], dtype=np.intp)
            else:
                idx = np.array(
                    [
                        (
                            self._transient_states._get_active_idx(s)
                            if self._transient_states._get_active_idx(s) is not None
                            else -1
                        )
                        for s in symbols
                    ],
                    dtype=np.intp,
                )
            costs, shifts, _, _ = self._compute_batch(
                ts,
                p,
                sig,
                v,
                idx,
                unique=True,
                ensure_capacity=hasattr(self, "_symbol_to_idx"),
            )
            return costs, shifts
        costs = np.zeros(ts.shape[0], dtype=np.float64)
        shifts = np.zeros(ts.shape[0], dtype=np.float64)
        decay = float(np.exp(-self.kappa))
        for k in range(ts.shape[0]):
            if v[k] <= 0.0 or ts[k] == 0.0:
                continue
            abs_ts = abs(float(ts[k]))
            inst = self.Y * float(sig[k]) * np.sqrt(abs_ts / float(v[k]))
            sh = (
                self.perm_fraction * inst * float(p[k])
                if ts[k] > 0.0
                else -self.perm_fraction * inst * float(p[k])
            )
            prev_tr = self._transient_states.get(symbols[k], 0.0) * decay
            costs[k] = (
                0.5 * abs(sh) * abs_ts
                + (1.0 - self.perm_fraction) * inst * abs_ts * float(p[k])
                + prev_tr * abs_ts * float(p[k])
            )
            shifts[k] = sh
        return costs, shifts

    def _ow_apply_batch(
        self,
        trade_sizes,
        prices,
        volatilities,
        volumes,
        symbols=None,
        symbol_indices=None,
    ):
        ts = np.asarray(trade_sizes, dtype=np.float64)
        p = np.asarray(prices, dtype=np.float64)
        sig = np.asarray(volatilities, dtype=np.float64)
        v = np.asarray(volumes, dtype=np.float64)
        if hasattr(self, "_commit_ow_batch") and hasattr(self, "_symbol_to_idx"):
            idx = (
                np.asarray(symbol_indices, dtype=np.intp)
                if symbol_indices is not None
                else np.array([self._symbol_to_idx[s] for s in symbols], dtype=np.intp)
            )
            costs, shifts, valid, next_tr = self._compute_batch(
                ts, p, sig, v, idx, unique=True, ensure_capacity=True
            )
            if valid is None or valid.any():
                self._commit_ow_batch(idx, shifts, next_tr, valid, True)
            return costs, shifts
        syms = (
            symbols
            if symbols is not None
            else [
                self._idx_to_symbol[int(i)]
                for i in np.asarray(symbol_indices, dtype=np.intp)
            ]
        )
        costs = np.zeros(ts.shape[0], dtype=np.float64)
        shifts = np.zeros(ts.shape[0], dtype=np.float64)
        for k in range(ts.shape[0]):
            res = self.apply_trade(
                float(ts[k]), float(p[k]), float(sig[k]), float(v[k]), syms[k]
            )
            costs[k] = res.cost
            shifts[k] = res.price_shift
        return costs, shifts

    monkeypatch.setattr(
        OWImpactModel, "_supports_vectorized_batch", True, raising=False
    )
    monkeypatch.setattr(
        OWImpactModel, "preview_trades_batch", _ow_preview, raising=False
    )
    monkeypatch.setattr(
        OWImpactModel, "apply_trades_batch", _ow_apply_batch, raising=False
    )

    sub_model = TrackedOWModel(half_life_days=2.0, perm_half_life_days=5.0)
    ref_model = OWImpactModel(half_life_days=2.0, perm_half_life_days=5.0)
    env_sub = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.2,
        impact_model=sub_model,
        initial_stocks=np.array([100.0, 50.0], dtype=np.float64),
    )
    env_ref = MarginTraderImpactEnv(
        cfg,
        initial_capital=1e5,
        max_stock_pct=0.2,
        impact_model=ref_model,
        initial_stocks=np.array([100.0, 50.0], dtype=np.float64),
    )
    assert env_sub._can_preview_batch
    assert not env_sub._is_exact_builtin_impact

    env_sub.reset(options={"reset_impact_model": True})
    env_ref.reset(options={"reset_impact_model": True})

    # Step 1: sell_long on STK0 and buy_long on STK1; Step 2: buy_long on STK0
    for act in (
        np.array([-1.0, 1.0], dtype=np.float32),
        np.array([1.0, -0.5], dtype=np.float32),
    ):
        s_sub, r_sub, _, _, i_sub = env_sub.step(act)
        s_ref, r_ref, _, _, i_ref = env_ref.step(act)
        assert r_sub == pytest.approx(r_ref, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(s_sub, s_ref, rtol=1e-5, atol=1e-5)
        assert i_sub["cost"] == pytest.approx(i_ref["cost"], rel=1e-9)
        for sym in ("STK0", "STK1"):
            assert sub_model.get_perm_state(sym) == pytest.approx(
                ref_model.get_perm_state(sym), rel=1e-12
            )
            assert sub_model._transient_states[sym] == pytest.approx(
                ref_model._transient_states[sym], rel=1e-12
            )


def test_batch_apply_guard_and_nan_cost_rejection(monkeypatch):
    # 1) Subclass overriding apply_trade (and optionally preview_trades_batch) without
    #    overriding apply_trades_batch must NOT dispatch to inherited apply_trades_batch.
    def _parent_apply_batch(
        self,
        trade_sizes,
        prices,
        volatilities,
        volumes,
        symbols=None,
        symbol_indices=None,
    ):
        raise AssertionError(
            "inherited SqrtImpactModel.apply_trades_batch must not be called"
        )

    def _parent_preview_batch(
        self,
        trade_sizes,
        prices,
        volatilities,
        volumes,
        symbols=None,
        symbol_indices=None,
    ):
        ts = np.asarray(trade_sizes, dtype=np.float64)
        return np.zeros(ts.shape[0], dtype=np.float64), np.zeros(
            ts.shape[0], dtype=np.float64
        )

    monkeypatch.setattr(
        SqrtImpactModel, "_supports_vectorized_batch", True, raising=False
    )
    monkeypatch.setattr(
        SqrtImpactModel, "preview_trades_batch", _parent_preview_batch, raising=False
    )
    monkeypatch.setattr(
        SqrtImpactModel, "apply_trades_batch", _parent_apply_batch, raising=False
    )

    class FeeSqrtModel(SqrtImpactModel):
        def __init__(self, extra_rate=0.01):
            super().__init__()
            self.extra_rate = extra_rate
            self.apply_calls = 0

        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            self.apply_calls += 1
            base = super().apply_trade(trade_size, price, volatility, volume, symbol)
            extra = self.extra_rate * abs(float(trade_size)) * float(price)
            return TradeImpact(cost=base.cost + extra, price_shift=base.price_shift)

    class PreviewOverrideFeeSqrt(FeeSqrtModel):
        def preview_trades_batch(
            self,
            trade_sizes,
            prices,
            volatilities,
            volumes,
            symbols=None,
            symbol_indices=None,
        ):
            ts = np.asarray(trade_sizes, dtype=np.float64)
            p = np.asarray(prices, dtype=np.float64)
            sig = np.asarray(volatilities, dtype=np.float64)
            v = np.asarray(volumes, dtype=np.float64)
            abs_s = np.abs(ts)
            peak = (self.Y * sig) * np.sqrt(abs_s / v)
            costs = (self._k * abs_s * p) * peak + (self.extra_rate * abs_s) * p
            return costs, np.sign(ts) * (self.perm_fraction * peak) * p

    prices = np.full((4, 2), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)

    fee_model = FeeSqrtModel(extra_rate=0.01)
    env_fee = MarginTraderImpactEnv(
        cfg, initial_capital=1e5, max_stock_pct=0.2, impact_model=fee_model
    )
    assert not env_fee._has_vectorized_batch_preview(fee_model)
    assert not env_fee._has_vectorized_batch_apply(fee_model)
    env_fee.reset()
    env_fee._batch_impact_eval(
        np.array([0], dtype=np.intp),
        np.array([10.0], dtype=np.float64),
        np.array([100.0], dtype=np.float64),
        np.array([0.02], dtype=np.float64),
        np.array([1e5], dtype=np.float64),
        commit=True,
    )
    assert fee_model.apply_calls == 1

    # Also verify _margin_adjust_short calls FeeSqrtModel.apply_trade
    env_fee.stocks[0] = (
        -1100.0
    )  # short_mv = 110_000 > max_borrow (80_000) -> triggers cover
    env_fee.short_limit = 0.0
    fee_model.apply_calls = 0
    env_fee._margin_adjust_short(
        np.array([100.0, 100.0]),
        np.array([0.02, 0.02]),
        np.array([1e5, 1e5]),
    )
    assert fee_model.apply_calls == 1
    assert env_fee.stocks[0] > -1100.0

    # PreviewOverrideFeeSqrt: preview uses subclass preview, commit falls back to apply_trade
    prev_model = PreviewOverrideFeeSqrt(extra_rate=0.01)
    env_prev = MarginTraderImpactEnv(
        cfg, initial_capital=1e5, max_stock_pct=0.2, impact_model=prev_model
    )
    assert env_prev._has_vectorized_batch_preview(prev_model)
    assert not env_prev._has_vectorized_batch_apply(prev_model)
    env_prev.reset()
    val, cost = env_prev._buy_long(
        0,
        10,
        np.array([100.0, 100.0]),
        np.array([0.02, 0.02]),
        np.array([1e5, 1e5]),
    )
    assert val == pytest.approx(1000.0)
    assert prev_model.apply_calls == 1
    assert (
        cost > 9.9
    )  # includes 1% custom fee from FeeSqrtModel.apply_trade (preview was 0.0)
    assert env_prev.long_cash >= 0.0

    # 2) _buy_long and _sell_long reject NaN impact costs on BOTH scalar and preview branches
    from meta.env_market_impact.envs.impact_models import ImpactModel

    class NanCostModel(ImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            return TradeImpact(cost=float("nan"), price_shift=0.0)

    class NanPreviewModel(SqrtImpactModel):
        def preview_trades_batch(
            self,
            trade_sizes,
            prices,
            volatilities,
            volumes,
            symbols=None,
            symbol_indices=None,
        ):
            ts = np.asarray(trade_sizes, dtype=np.float64)
            return np.full(ts.shape[0], np.nan, dtype=np.float64), np.zeros(
                ts.shape[0], dtype=np.float64
            )

    for bad_model, expect_preview in (
        (NanCostModel(), False),
        (NanPreviewModel(), True),
    ):
        env_nan = MarginTraderImpactEnv(
            cfg,
            initial_capital=1e5,
            max_stock_pct=0.2,
            impact_model=bad_model,
            initial_stocks=np.array([20.0, 0.0], dtype=np.float64),
        )
        assert env_nan._can_preview_batch is expect_preview
        env_nan.reset()
        cash_before = env_nan.long_cash
        eq_before = env_nan.long_equity
        stocks_before = env_nan.stocks.copy()

        v_b, c_b = env_nan._buy_long(
            1,
            10,
            np.array([100.0, 100.0]),
            np.array([0.02, 0.02]),
            np.array([1e5, 1e5]),
        )
        assert (v_b, c_b) == (0.0, 0.0)
        assert np.isfinite(env_nan.long_cash) and env_nan.long_cash == cash_before
        assert np.isfinite(env_nan.long_equity) and env_nan.long_equity == eq_before
        np.testing.assert_array_equal(env_nan.stocks, stocks_before)
        assert "STK1" not in bad_model._perm_state

        v_s, c_s = env_nan._sell_long(
            0,
            10,
            np.array([100.0, 100.0]),
            np.array([0.02, 0.02]),
            np.array([1e5, 1e5]),
        )
        assert (v_s, c_s) == (0.0, 0.0)
        assert np.isfinite(env_nan.long_cash) and env_nan.long_cash == cash_before
        assert np.isfinite(env_nan.long_equity) and env_nan.long_equity == eq_before
        np.testing.assert_array_equal(env_nan.stocks, stocks_before)
        assert "STK0" not in bad_model._perm_state
