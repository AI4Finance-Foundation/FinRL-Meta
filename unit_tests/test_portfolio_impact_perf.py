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


def test_stateful_custom_impact_model_exact_once_and_rollback():
    class StatefulCustomModel(ImpactModel):
        def __init__(self):
            super().__init__(perm_half_life_days=5.0)
            self.apply_calls = 0

        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            self.apply_calls += 1
            shift = 0.01 * trade_size * price / max(volume, 1.0)
            cost = 0.5 * abs(shift) * abs(trade_size)
            self._perm_state[symbol] += shift
            return TradeImpact(cost=cost, price_shift=shift)

    # Base ImpactModel must never silently mutate on preview_trades_batch
    m = StatefulCustomModel()
    with pytest.raises(NotImplementedError):
        m.preview_trades_batch(
            np.array([10.0]),
            np.array([100.0]),
            np.array([0.02]),
            np.array([1e5]),
            symbols=["S0"],
        )
    assert len(m._perm_state) == 0

    # 1) Fully affordable buy applies exact 1x permanent impact
    prices = np.array([[100.0, 100.0], [100.0, 100.0]], dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    cfg["tic_list"] = ["S0", "S1"]
    model_ok = StatefulCustomModel()
    env_ok = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=10_000.0, impact_model=model_ok
    )
    assert not env_ok._has_try_batch_impact
    env_ok.reset()
    _, _, _, _, info_ok = env_ok.step(
        np.array([-100.0, 100.0, -100.0], dtype=np.float32)
    )
    assert len(info_ok["trades"]) == 1
    qty = int(info_ok["trades"][0]["shares"])
    ref_m = StatefulCustomModel()
    ref_res = ref_m.apply_trade(qty, 100.0, 0.02, 1e5, "S0")
    ref_m.end_day("2024-01-02")
    assert model_ok.get_perm_state("S0") == pytest.approx(
        ref_m.get_perm_state("S0"), rel=1e-12
    )
    assert ref_res.price_shift > 0.0
    assert model_ok.get_perm_state("S1") == 0.0

    # 2) Rejected buy (notional fits cash, but superlinear impact exceeds cash) leaks 0 impact
    class ProhibitiveImpactModel(StatefulCustomModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            self.apply_calls += 1
            # Fee larger than the entire cash budget
            cost = 1e6 * abs(trade_size)
            shift = 5.0
            self._perm_state[symbol] += shift
            return TradeImpact(cost=cost, price_shift=shift)

    model_rej = ProhibitiveImpactModel()
    env_rej = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=1_000.0, impact_model=model_rej
    )
    env_rej.reset()
    _, _, _, _, info_rej = env_rej.step(
        np.array([-100.0, 100.0, -100.0], dtype=np.float32)
    )
    assert info_rej["trades"] == []
    assert len(model_rej._perm_state) == 0
    assert model_rej.get_perm_state("S0") == 0.0


def test_fit_buys_to_cash_zero_guess_and_non_inverted_bound():
    prices = np.array([[100.0, 100.0], [100.0, 100.0]], dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e6)
    cfg["tic_list"] = ["S0", "S1"]
    model = SqrtImpactModel()
    env = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=10_000.0, impact_model=model
    )
    env.reset()

    # Case A: superlinear impact makes full_outlay([2,2]) >> 2 * outlay([1,1]), so
    # avail = 0.48 * full_outlay([2,2]) >> outlay([1,1]) while floor([2,2] * 0.48) == [0,0]
    buy_shares = np.array([2, 2], dtype=np.int64)
    b_prices_hi = np.array([1.0, 1.0], dtype=np.float64)
    b_vols = np.array([2.0, 2.0], dtype=np.float64)
    b_vols_arr = np.array([1.0, 1.0], dtype=np.float64)
    sym_idx = np.array([0, 1], dtype=np.intp)
    full_costs_hi, _ = model.preview_trades_batch(
        buy_shares.astype(np.float64),
        b_prices_hi,
        b_vols,
        b_vols_arr,
        symbol_indices=sym_idx,
    )
    full_outlay_hi = float(np.dot(buy_shares, b_prices_hi) + full_costs_hi.sum())
    one_costs_hi, _ = model.preview_trades_batch(
        np.array([1.0, 1.0]),
        b_prices_hi,
        b_vols,
        b_vols_arr,
        symbol_indices=sym_idx,
    )
    one_outlay_hi = float(np.dot([1, 1], b_prices_hi) + one_costs_hi.sum())
    avail = 0.48 * full_outlay_hi
    assert avail > one_outlay_hi
    assert not np.floor(buy_shares * (avail / full_outlay_hi)).any()

    exec_shares, exec_costs = env._fit_buys_to_cash(
        buy_shares, b_prices_hi, b_vols, b_vols_arr, sym_idx, avail, full_outlay_hi
    )
    np.testing.assert_array_equal(exec_shares, np.array([1, 1], dtype=np.int64))
    np.testing.assert_allclose(exec_costs, one_costs_hi, rtol=1e-12)

    # Case B: non-inverted bound — buy_shares=[1, 0], s_guess=0.48 -> must find [1, 0]
    one_share = np.array([1, 0], dtype=np.int64)
    exec_b, _ = env._fit_buys_to_cash(
        one_share,
        b_prices_hi,
        b_vols,
        b_vols_arr,
        sym_idx,
        avail,
        full_outlay_hi,
    )
    np.testing.assert_array_equal(exec_b, np.array([1, 0], dtype=np.int64))


def test_duplicate_symbols_register_commit_and_ow_batch_parity():
    # 1) register_symbols with duplicates must preserve 1-to-1 _idx_to_symbol bijection
    m_dup = SqrtImpactModel()
    idx = m_dup.register_symbols(["A", "B", "A"])
    assert idx[0] == idx[2]
    assert len(m_dup._idx_to_symbol) == len(set(m_dup._idx_to_symbol)) == 2
    m_dup.apply_trades_batch(
        np.array([100.0, 50.0, 100.0]),
        np.array([100.0, 100.0, 100.0]),
        np.array([0.02, 0.02, 0.02]),
        np.array([1e5, 1e5, 1e5]),
        symbol_indices=idx,
    )
    assert len(m_dup._perm_state) == m_dup._perm_active_count == 2

    # 2) OWImpactModel duplicate symbol_indices in one batch matches sequential apply_trade
    ow_batch = OWImpactModel()
    ow_seq = OWImpactModel()
    dup_idx = ow_batch.register_symbols(["A", "B", "A"])
    trades = np.array([1000.0, -500.0, 400.0])
    prices = np.array([100.0, 80.0, 100.0])
    vols = np.array([0.02, 0.03, 0.02])
    vols_v = np.array([1e5, 0.0, 1e5])  # mix positive and zero volume

    b_costs, b_shifts = ow_batch.apply_trades_batch(
        trades, prices, vols, vols_v, symbol_indices=dup_idx
    )
    s_costs = np.zeros(3)
    s_shifts = np.zeros(3)
    syms = ["A", "B", "A"]
    for i in range(3):
        res = ow_seq.apply_trade(trades[i], prices[i], vols[i], vols_v[i], syms[i])
        s_costs[i] = res.cost
        s_shifts[i] = res.price_shift

    np.testing.assert_allclose(b_costs, s_costs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b_shifts, s_shifts, rtol=1e-12, atol=1e-12)
    assert ow_batch.get_perm_state("A") == pytest.approx(
        ow_seq.get_perm_state("A"), rel=1e-12
    )
    assert ow_batch._transient_states["A"] == pytest.approx(
        ow_seq._transient_states["A"], rel=1e-12
    )
    assert len(ow_batch._perm_state) == ow_batch._perm_active_count
    assert len(ow_batch._transient_states) == ow_batch._transient_active_count


def test_get_impact_history_after_expanding_registered_symbols():
    m = SqrtImpactModel()
    m.register_symbols(["A", "B"])
    m.apply_trades_batch(
        np.array([100.0, 200.0]),
        np.array([100.0, 100.0]),
        np.array([0.02, 0.02]),
        np.array([1e5, 1e5]),
        symbols=["A", "B"],
    )
    m.end_day("2021-01-01")

    # Expand registered symbols after an earlier end_day()
    m.register_symbols(["A", "B", "C"])
    m.apply_trades_batch(
        np.array([100.0, 200.0, 300.0]),
        np.array([100.0, 100.0, 100.0]),
        np.array([0.02, 0.02, 0.02]),
        np.array([1e5, 1e5, 1e5]),
        symbol_indices=np.array([0, 1, 2], dtype=np.intp),
    )
    m.end_day("2021-01-02")

    hist = m.get_impact_history()
    assert len(hist) == 2 + 3
    assert hist[hist["date"] == "2021-01-01"]["symbol"].tolist() == ["A", "B"]
    assert hist[hist["date"] == "2021-01-02"]["symbol"].tolist() == ["A", "B", "C"]


def test_ow_preview_unregistered_distinct_vs_duplicate_symbols():
    model = OWImpactModel(Y=0.6, perm_fraction=0.5, half_life_days=1.0)
    trades = np.array([1000.0, 1000.0])
    prices = np.array([100.0, 100.0])
    vols = np.array([0.02, 0.02])
    volumes = np.array([10_000.0, 10_000.0])

    # Distinct unregistered symbols must get distinct negative virtual slots
    # and never leak transient impact from one symbol onto another.
    single_cost, _ = model.preview_trades_batch(
        trades[:1], prices[:1], vols[:1], volumes[:1], symbols=["AAPL"]
    )
    distinct_costs, _ = model.preview_trades_batch(
        trades, prices, vols, volumes, symbols=["AAPL", "MSFT"]
    )
    np.testing.assert_allclose(
        distinct_costs, [single_cost[0], single_cost[0]], rtol=1e-12, atol=1e-12
    )
    assert len(model._perm_state) == 0
    assert len(model._transient_states) == 0

    # Duplicate unregistered symbol must share one virtual slot and match two
    # sequential apply_trade calls without mutating model state.
    dup_costs, _ = model.preview_trades_batch(
        trades, prices, vols, volumes, symbols=["AAPL", "AAPL"]
    )
    ref = OWImpactModel(Y=0.6, perm_fraction=0.5, half_life_days=1.0)
    r0 = ref.apply_trade(1000.0, 100.0, 0.02, 10_000.0, "AAPL")
    r1 = ref.apply_trade(1000.0, 100.0, 0.02, 10_000.0, "AAPL")
    np.testing.assert_allclose(dup_costs, [r0.cost, r1.cost], rtol=1e-12, atol=1e-12)
    assert dup_costs[1] > dup_costs[0]
    assert len(model._perm_state) == 0
    assert len(model._transient_states) == 0

    # Mix of registered and repeated unregistered symbols must also match sequential
    mixed_model = OWImpactModel(Y=0.6, perm_fraction=0.5, half_life_days=1.0)
    mixed_model.apply_trade(500.0, 100.0, 0.02, 10_000.0, "REG")
    mixed_ref = OWImpactModel(Y=0.6, perm_fraction=0.5, half_life_days=1.0)
    mixed_ref.apply_trade(500.0, 100.0, 0.02, 10_000.0, "REG")
    syms = ["REG", "NEW1", "NEW2", "NEW1"]
    ts_m = np.array([200.0, 1000.0, 1000.0, 800.0])
    p_m = np.full(4, 100.0)
    v_m = np.full(4, 0.02)
    vol_m = np.full(4, 10_000.0)
    mc, _ = mixed_model.preview_trades_batch(ts_m, p_m, v_m, vol_m, symbols=syms)
    ref_c = np.array(
        [
            mixed_ref.apply_trade(ts_m[i], p_m[i], v_m[i], vol_m[i], syms[i]).cost
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(mc, ref_c, rtol=1e-12, atol=1e-12)
    assert len(mixed_model._perm_state) == 1
    assert len(mixed_model._transient_states) == 1


def test_fit_buys_to_cash_one_ulp_over_budget_at_s_guess():
    prices = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e6)
    cfg["tic_list"] = ["S0", "S1"]
    model = BaselineImpactModel(basis_points=10)
    env = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=10_000.0, impact_model=model
    )
    env.reset()

    buy_shares = np.array([10], dtype=np.int64)
    buy_prices = np.array([1.0], dtype=np.float64)
    buy_vols = np.array([0.02], dtype=np.float64)
    buy_volumes = np.array([1e6], dtype=np.float64)
    buy_sym_idx = np.array([0], dtype=np.intp)
    full_outlay = 10.01
    avail_cash = float(np.nextafter(3.003, 0.0))

    exec_shares, exec_costs = env._fit_buys_to_cash(
        buy_shares,
        buy_prices,
        buy_vols,
        buy_volumes,
        buy_sym_idx,
        avail_cash,
        full_outlay,
    )
    np.testing.assert_array_equal(exec_shares, np.array([2], dtype=np.int64))
    assert float(np.dot(exec_shares, buy_prices) + exec_costs.sum()) <= avail_cash


def test_negative_volatility_sanitized_and_nan_outlay_rejected():
    prices = np.array([[100.0, 100.0], [100.0, 100.0]], dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    cfg["volatility_array"][1, 0] = -0.5
    cfg["volatility_array"][1, 1] = -np.inf

    model = SqrtImpactModel()
    env = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=10_000.0, impact_model=model
    )
    assert np.all(env._vol_f64 >= 0.0)
    assert np.all(np.isfinite(env._vol_f64))
    env.reset()
    _, reward, _, _, info = env.step(np.array([-100.0, 0.0, 0.0], dtype=np.float32))
    assert info["cost"] >= 0.0
    assert info["cash"] >= 0.0
    assert np.isfinite(reward)

    # NaN outlay must never commit permanent or transient impact state
    for cls in (SqrtImpactModel, ACImpactModel, OWImpactModel, BaselineImpactModel):
        m = cls()
        idx = m.register_symbols(["S0"])
        committed, _, _ = m.try_apply_trades_batch(
            np.array([100.0]),
            np.array([np.nan]),
            np.array([0.02]),
            np.array([1e5]),
            idx,
            cash_limit=1e6,
        )
        assert not committed
        assert len(m._perm_state) == 0


def test_builtin_subclass_overriding_apply_trade_not_bypassed():
    class FeeSqrtModel(SqrtImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            base = super().apply_trade(trade_size, price, volatility, volume, symbol)
            extra_fee = 0.01 * abs(float(trade_size)) * float(price)
            return TradeImpact(cost=base.cost + extra_fee, price_shift=base.price_shift)

    prices = np.full((4, 2), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)
    fee_model = FeeSqrtModel()
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=50_000.0,
        max_trade_volume_pct=0.1,
        impact_model=fee_model,
    )
    assert not env._has_try_batch_impact

    calls = []
    orig_apply = fee_model.apply_trade

    def _tracked_apply(trade_size, price, volatility, volume, symbol):
        calls.append((symbol, float(trade_size)))
        return orig_apply(trade_size, price, volatility, volume, symbol)

    fee_model.apply_trade = _tracked_apply
    env.reset()

    # Step 1: buy both stocks (cash cap downsizes buys through FeeSqrtModel.apply_trade)
    _, _, _, _, info1 = env.step(np.array([-100.0, 0.0, 0.0], dtype=np.float32))
    assert len(calls) >= 2
    assert {sym for sym, _ in calls} == {"STK0", "STK1"}
    assert info1["cost"] > 100.0  # includes the 1% custom fee
    for sym in ("STK0", "STK1"):
        assert fee_model.get_perm_state(sym) > 0.0

    # Step 2: sell STK0 to verify sells also go through subclass apply_trade
    calls.clear()
    _, _, _, _, info2 = env.step(np.array([0.0, -100.0, 100.0], dtype=np.float32))
    assert any(sym == "STK0" and sz < 0.0 for sym, sz in calls)
    assert info2["cost"] > 0.0

    # Subclass overriding apply_trade AND all batch hooks keeps batch path enabled
    class FullBatchFeeSqrt(SqrtImpactModel):
        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            return super().apply_trade(trade_size, price, volatility, volume, symbol)

        def preview_trades_batch(self, *args, **kwargs):
            return super().preview_trades_batch(*args, **kwargs)

        def apply_trades_batch(self, *args, **kwargs):
            return super().apply_trades_batch(*args, **kwargs)

        def try_apply_trades_batch(self, *args, **kwargs):
            return super().try_apply_trades_batch(*args, **kwargs)

    env_full = PortfolioOptimizationImpactEnv(
        cfg, initial_amount=50_000.0, impact_model=FullBatchFeeSqrt()
    )
    assert env_full._has_try_batch_impact


def test_custom_ow_subclass_rollback_restores_transient_states():
    class ProhibitiveOWModel(OWImpactModel):
        def __init__(self, extra_cost=0.0, **kwargs):
            super().__init__(**kwargs)
            self.extra_cost = extra_cost

        def apply_trade(self, trade_size, price, volatility, volume, symbol):
            base = super().apply_trade(trade_size, price, volatility, volume, symbol)
            return TradeImpact(
                cost=base.cost + self.extra_cost, price_shift=base.price_shift
            )

    prices = np.full((4, 1), 100.0, dtype=np.float32)
    cfg = _make_config(prices=prices, volatility=0.02, volume=1e5)

    # Case A: fresh symbol (not previously in _transient_states) -> rejected buy must pop it
    model_fresh = ProhibitiveOWModel(extra_cost=20_000.0, half_life_days=2.0)
    env_fresh = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=0.1,
        impact_model=model_fresh,
    )
    assert not env_fresh._has_try_batch_impact
    env_fresh.reset()
    _, _, _, _, info_fresh = env_fresh.step(np.array([-100.0, 0.0], dtype=np.float32))
    assert info_fresh["cost"] == 0.0
    assert "STK0" not in model_fresh._perm_state
    assert "STK0" not in model_fresh._transient_states
    assert len(model_fresh._transient_states) == 0

    # Case B: symbol with existing _transient_states -> rejected buy must restore prior value
    model_prev = ProhibitiveOWModel(extra_cost=0.0, half_life_days=2.0)
    env_prev = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=0.1,
        impact_model=model_prev,
    )
    env_prev.reset()
    # Step 1: establish existing transient state via accepted buy (step() calls end_day())
    _, _, _, _, info1 = env_prev.step(np.array([-100.0, 0.0], dtype=np.float32))
    assert info1["cost"] > 0.0
    expected_tr_before = model_prev._transient_states["STK0"]
    expected_perm_before = model_prev.get_perm_state("STK0")
    assert expected_tr_before > 0.0
    assert expected_perm_before > 0.0

    # Step 2: prohibitive cost forces buy rejection -> transient & perm states roll back cleanly
    # (end_day() at the end of step 2 decays perm_state by 1 day, never adding rejected buy impact)
    model_prev.extra_cost = 50_000.0
    _, _, _, _, info2 = env_prev.step(np.array([-100.0, 0.0], dtype=np.float32))
    assert info2["cost"] == 0.0
    assert model_prev._transient_states["STK0"] == pytest.approx(
        expected_tr_before, rel=1e-12
    )
    assert model_prev.get_perm_state("STK0") == pytest.approx(
        expected_perm_before * (1.0 - model_prev.perm_decay_rate), rel=1e-12
    )

    # Direct budget-check rollback without end_day() restores both states bit-for-bit
    perm_snap = model_prev.get_perm_state("STK0")
    tr_snap = model_prev._transient_states["STK0"]
    qty, cost = env_prev._apply_custom_buy_with_budget(
        "STK0", 50, 100.0, 0.02, 1e5, avail_cash=500.0
    )
    assert (qty, cost) == (0, 0.0)
    assert model_prev.get_perm_state("STK0") == pytest.approx(perm_snap, rel=1e-12)
    assert model_prev._transient_states["STK0"] == pytest.approx(tr_snap, rel=1e-12)
