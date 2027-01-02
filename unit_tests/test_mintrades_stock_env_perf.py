from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meta.env_stock_trading.env_mintrades_stocktrading import (
    StockTradingEnvMinTrades,
)


def _make_df(
    stock_dim: int = 3,
    num_days: int = 8,
    closes: np.ndarray = None,
    techs: list = None,
    turbulence: np.ndarray = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if techs is None:
        techs = ["macd", "rsi", "cci", "adx"]
    dates = pd.date_range("2022-01-01", periods=num_days, freq="B")
    if closes is None:
        closes = rng.uniform(50.0, 150.0, size=(num_days, stock_dim))
    else:
        closes = np.asarray(closes, dtype=np.float64)
        num_days, stock_dim = closes.shape
    if turbulence is None:
        turbulence = np.zeros(num_days, dtype=np.float64)

    frames = []
    for i in range(stock_dim):
        data = {
            "date": dates,
            "tic": f"STK{i}",
            "close": closes[:, i],
        }
        for tech in techs:
            data[tech] = rng.normal(0.0, 1.0, size=num_days)
        data["turbulence"] = turbulence
        frames.append(pd.DataFrame(data))
    df = pd.concat(frames, axis=0, ignore_index=True)
    df.index = pd.factorize(df["date"])[0]
    df = df.sort_index(kind="stable")
    return df


def test_import_and_default_constructor_succeed():
    df = _make_df(stock_dim=2, num_days=5)
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=100_000,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=1 + 2 * 2 + len(techs) * 2,
        action_space=2,
        tech_indicator_list=techs,
    )
    obs, _ = env.reset()
    assert obs.shape == (1 + 2 * 2 + len(techs) * 2,)
    assert env.min_trade_factor == pytest.approx(0.75)


def test_tech_value_equal_to_one_does_not_block_trading():
    df = _make_df(stock_dim=2, num_days=5, closes=np.full((5, 2), 100.0))
    df.loc[df["tic"] == "STK0", "macd"] = 1.0
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=1 + 4 + 4,
        action_space=2,
        tech_indicator_list=techs,
        print_verbosity=0,
    )
    env.reset()
    env.step(np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(env.actions_memory[-1], np.array([10, 10]))
    assert env.trades == 2
    assert env.unique_trades == 1


def test_fee_aware_buy_keeps_cash_non_negative():
    # Cash = 10_000, price = 100, buy_cost_pct = 0.001 -> max 99 shares (9909.9), never 100 (10010)
    df = _make_df(stock_dim=2, num_days=4, closes=np.full((4, 2), 100.0))
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=1 + 4 + 4,
        action_space=2,
        tech_indicator_list=techs,
        print_verbosity=0,
    )
    env.reset()
    env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert env.state[0] >= 0.0
    assert env.state[0] == pytest.approx(10_000.0 - 99.0 * 100.0 * 1.001)
    np.testing.assert_array_equal(
        env.state[3:5], np.array([99.0, 0.0], dtype=np.float64)
    )


def test_zero_share_actions_do_not_count_as_trades_and_incur_penalty():
    df = _make_df(stock_dim=2, num_days=5, closes=np.full((5, 2), 100.0))
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=10.0,  # insufficient to buy even 1 share @ 100
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=1 + 4 + 4,
        action_space=2,
        tech_indicator_list=techs,
        min_trade_factor=0.75,
        print_verbosity=0,
    )
    env.reset()
    for _ in range(4):
        _, reward, term, _, _ = env.step(np.array([1.0, 1.0], dtype=np.float32))
        assert reward == pytest.approx(-1.0)
        assert not term
    assert env.trades == 0
    assert env.unique_trades == 0


def test_reward_incremental_stats_match_exact_reference_including_ties_and_losses():
    closes = np.array(
        [
            [100.0, 50.0],
            [110.0, 45.0],
            [105.0, 55.0],
            [120.0, 60.0],
            [115.0, 50.0],
            [130.0, 65.0],
        ],
        dtype=np.float64,
    )
    df = _make_df(stock_dim=2, num_days=6, closes=closes)
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=50,
        initial_amount=100_000.0,
        num_stock_shares=[10, 10],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1.0,
        state_space=1 + 4 + 4,
        action_space=2,
        tech_indicator_list=techs,
        min_trade_factor=0.5,
        print_verbosity=0,
    )
    env.reset()
    # Inject non-zero trade PnL entries directly to verify incremental offset matches full scan
    env.trade_history.extend(
        [
            {"profit": 0.0},
            {"profit": 250.0},
            {"profit": -100.0},
            {"profit": 0.0},
        ]
    )

    actions_seq = [
        np.array([-0.5, 0.5]),
        np.array([0.2, -0.5]),
        np.array([0.0, 0.0]),
        np.array([-1.0, 0.3]),
        np.array([0.0, 0.0]),
    ]
    for act in actions_seq:
        _, reward, term, _, _ = env.step(act)
        # Exact reference calculation
        assets = np.asarray(env.asset_memory, dtype=np.float64)
        rets = np.diff(assets) / assets[:-1]
        sharpe_ref = (
            np.sqrt(252.0) * np.mean(rets) / np.std(rets)
            if len(rets) > 1 and np.std(rets) != 0
            else 0.0
        )
        profits = [t["profit"] for t in env.trade_history if t["profit"] > 0]
        losses = [t["profit"] for t in env.trade_history if t["profit"] < 0]
        pf_ref = (
            sum(profits) / abs(sum(losses))
            if losses
            else (float("inf") if profits else 0.0)
        )
        pen_ref = (
            0.0
            if (env.unique_trades / env.step_count) >= env.min_trade_factor
            else -1.0
        )
        expected = sharpe_ref + pf_ref + pen_ref
        assert reward == pytest.approx(expected, rel=1e-12, abs=1e-12)
        if term:
            break

    # Terminal step must preserve counters instead of zeroing them
    _, _, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert term
    assert env.step_count == 6
    assert env.unique_trades >= 1

    # Verify save_asset_memory & save_action_memory contracts
    df_asset = env.save_asset_memory()
    assert list(df_asset.columns) == ["date", "account_value"]
    assert len(df_asset) == 6

    df_act = env.save_action_memory()
    assert list(df_act.columns) == ["STK0", "STK1"]
    assert len(df_act) == 5


def test_reset_clears_all_state_and_turbulence_zero_price_guard():
    closes = np.array(
        [
            [100.0, 0.0],
            [105.0, 0.0],
            [110.0, 0.0],
            [115.0, 0.0],
        ],
        dtype=np.float64,
    )
    df = _make_df(
        stock_dim=2,
        num_days=4,
        closes=closes,
        turbulence=np.array([0.0, 100.0, 100.0, 100.0]),
    )
    techs = ["macd", "rsi"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=50_000.0,
        num_stock_shares=[10, 20],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=1 + 4 + 4,
        action_space=2,
        tech_indicator_list=techs,
        turbulence_threshold=50.0,
        print_verbosity=0,
    )
    env.reset()
    # Step 0 buys stock 0; step 1 triggers turbulence and liquidates stock 0,
    # while zero-priced stock 1 must NOT be liquidated for zero proceeds.
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert env.state[1 + 2] == 0.0
    assert env.state[1 + 2 + 1] == 20.0
    assert env.turbulence == pytest.approx(100.0)

    # Now reset and confirm zero state leakage
    obs, _ = env.reset(seed=123)
    assert env.reward == 0.0
    assert env.cost == 0.0
    assert env.trades == 0
    assert env.unique_trades == 0
    assert env.step_count == 0
    assert env.turbulence == 0.0
    assert env.terminal is False
    assert len(env.trade_history) == 0
    assert len(env.trade_days) == 0
    assert len(env.actions_memory) == 0
    assert len(env.state_memory) == 0
    assert obs[0] == pytest.approx(50_000.0)


def test_single_ticker_dataframe_supported():
    dates = pd.date_range("2022-01-01", periods=4, freq="B")
    df = pd.DataFrame(
        {
            "date": dates,
            "tic": ["AAPL"] * 4,
            "close": [100.0, 102.0, 101.0, 104.0],
            "macd": [0.1, 0.2, 0.3, 0.4],
        }
    )
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=1,
        hmax=10,
        initial_amount=10_000,
        num_stock_shares=[0],
        buy_cost_pct=[0.001],
        sell_cost_pct=[0.001],
        reward_scaling=1e-4,
        state_space=4,
        action_space=1,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    obs, _ = env.reset()
    assert obs.shape == (4,)
    next_obs, reward, term, _, _ = env.step(np.array([1.0], dtype=np.float32))
    assert not term
    assert np.isfinite(reward)
    assert env.actions_memory[-1][0] == 10
    df_act = env.save_action_memory()
    assert list(df_act.columns) == ["date", "actions"]


def test_nullable_dtypes_na_index_and_float32_action_precision():
    dates = pd.date_range("2022-01-01", periods=3, freq="B")
    day_dates = [d for d in dates for _ in range(2)]
    df = pd.DataFrame(
        {
            "date": day_dates,
            "tic": ["STK0", "STK1"] * 3,
            "close": pd.Series(
                [100.0, 50.0, 102.0, pd.NA, 104.0, 55.0], dtype="Float64"
            ),
            "macd": pd.Series([1, 4, pd.NA, 5, 3, 6], dtype="Int64"),
        }
    )
    df.index = pd.Index([0, 0, 1, 1, 2, 2])
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=100_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=7,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    env.reset()
    # float32(0.29) * 100 == 29.0 in float32 (even when another entry is non-finite);
    # buys 29 shares of STK0 while leaving STK1 at 0 shares, and lands on day 1
    # where STK1 has a pd.NA close.
    s0, r0, term0, _, _ = env.step(np.array([0.29, np.nan], dtype=np.float32))
    assert not term0
    assert env.actions_memory[-1][0] == 29
    assert env.actions_memory[-1][1] == 0
    assert s0[3] == pytest.approx(29.0)
    assert s0[4] == pytest.approx(0.0)
    assert np.isnan(s0[2])
    assert np.isfinite(env.asset_memory[-1])
    assert np.isfinite(r0)

    # Step through day 1 (trading across unheld pd.NA close) into day 2 and
    # terminal step: asset_memory and all subsequent rewards must stay finite.
    _, r1, term1, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not term1
    assert np.isfinite(env.asset_memory[-1])
    assert np.isfinite(r1)
    _, r2, term2, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert term2
    assert all(np.isfinite(v) for v in env.asset_memory)
    assert np.isfinite(r2)

    # Index containing NaN must not corrupt the last day via factorize code == -1
    df_na = pd.DataFrame(
        {
            "date": day_dates,
            "tic": ["STK0", "STK1"] * 3,
            "close": pd.array(
                [100.0, 50.0, 102.0, 55.0, 104.0, 999.0], dtype="Float64"
            ),
            "macd": pd.array([1, 4, pd.NA, 5, 3, 6], dtype="Int64"),
        },
        index=pd.Index([0, 0, 1, 1, 2, np.nan]),
    )
    env_na = StockTradingEnvMinTrades(
        df=df_na,
        stock_dim=2,
        hmax=100,
        initial_amount=100_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=7,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    env_na.reset()
    assert env_na._close_panel[0, 0] == pytest.approx(100.0)
    assert env_na._close_panel[1, 0] == pytest.approx(102.0)
    assert env_na._close_panel[2, 0] == pytest.approx(104.0)
    assert env_na._close_panel[2, 1] != pytest.approx(999.0)
    # Row with index=NaN (close=999.0, factorize code == -1) must be excluded
    assert np.isnan(env_na._close_panel[2, 1])


def test_preindex_panel_rejects_noncontiguous_and_inconsistent_ticker_order():
    dates = pd.date_range("2022-01-01", periods=3, freq="B")
    df_a = pd.DataFrame(
        {
            "date": dates,
            "tic": "AAA",
            "close": [10.0, 11.0, 12.0],
            "macd": [1.0, 2.0, 3.0],
        },
        index=pd.Index([0, 1, 2]),
    )
    df_b = pd.DataFrame(
        {
            "date": dates,
            "tic": "BBB",
            "close": [100.0, 110.0, 120.0],
            "macd": [10.0, 20.0, 30.0],
        },
        index=pd.Index([0, 1, 2]),
    )
    # 1) Sorted by (tic, date): index = [0, 1, 2, 0, 1, 2] has counts == [2, 2, 2]
    df_tic_sorted = pd.concat([df_a, df_b], axis=0)
    env1 = StockTradingEnvMinTrades(
        df=df_tic_sorted,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=7,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    np.testing.assert_allclose(env1._close_panel[:, 0], [10.0, 11.0, 12.0])
    np.testing.assert_allclose(env1._close_panel[:, 1], [100.0, 110.0, 120.0])
    np.testing.assert_allclose(env1._tech_panel[:, 0, 0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(env1._tech_panel[:, 0, 1], [10.0, 20.0, 30.0])

    # 2) Day-contiguous but inconsistent per-day ticker ordering ([AAA, BBB] vs [BBB, AAA])
    df_swapped = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[1], dates[1]],
            "tic": ["AAA", "BBB", "BBB", "AAA"],
            "close": [10.0, 100.0, 110.0, 11.0],
            "macd": [1.0, 10.0, 20.0, 2.0],
        },
        index=pd.Index([0, 0, 1, 1]),
    )
    env2 = StockTradingEnvMinTrades(
        df=df_swapped,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=7,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert env2._close_panel.shape == (2, 2)
    np.testing.assert_allclose(env2._close_panel[0], [10.0, 100.0])
    np.testing.assert_allclose(env2._close_panel[1], [11.0, 110.0])
    np.testing.assert_allclose(env2._tech_panel[1, 0], [2.0, 20.0])


def test_cash_constrained_buys_follow_descending_action_priority():
    df = _make_df(stock_dim=2, num_days=4, closes=np.full((4, 2), 100.0))
    techs = ["macd"]
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=150.0,  # enough for 1 share @ 100.1, not 2
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=techs,
        print_verbosity=0,
    )
    env.reset()
    # Stock 1 has higher action (1.0 > 0.1) so it must receive scarce cash first
    env.step(np.array([0.1, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(env.actions_memory[-1], np.array([0, 1]))
    np.testing.assert_array_equal(env.state[3:5], np.array([0.0, 1.0]))
    assert env.state[0] == pytest.approx(150.0 - 100.1)


def test_vectorized_sells_record_trade_history_and_fallback_tics_length():
    # 1) Normal Phase 1 sell and turbulence liquidation both append {"profit": 0.0}
    df = _make_df(
        stock_dim=2,
        num_days=4,
        closes=np.full((4, 2), 100.0),
        turbulence=np.array([0.0, 100.0, 0.0, 0.0]),
    )
    env = StockTradingEnvMinTrades(
        df=df,
        stock_dim=2,
        hmax=50,
        initial_amount=100_000.0,
        num_stock_shares=[10, 10],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        turbulence_threshold=50.0,
        print_verbosity=0,
    )
    env.reset()
    # Step 0: normal Phase 1 sell of STK0 (1 sell -> 1 trade_history record)
    env.step(np.array([-0.1, 0.0], dtype=np.float32))
    assert len(env.trade_history) == 1
    assert env.trade_history[0] == {"profit": 0.0}
    # Step 1: turbulence triggers at day 1 -> Step 2 liquidates both held stocks
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert len(env.trade_history) == 3
    assert all(rec == {"profit": 0.0} for rec in env.trade_history)

    # 2) Fallback panel where day 0 has fewer rows than stock_dim must pad _tics
    dates = pd.date_range("2022-01-01", periods=3, freq="B")
    df_short = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[1], dates[2], dates[2]],
            "tic": ["AAA", "AAA", "BBB", "AAA", "BBB"],
            "close": [10.0, 11.0, 20.0, 12.0, 21.0],
            "macd": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=pd.Index([0, 1, 1, 2, 2]),
    )
    env_short = StockTradingEnvMinTrades(
        df=df_short,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    env_short.reset()
    env_short.step(np.array([0.5, 0.5], dtype=np.float32))
    df_act = env_short.save_action_memory()
    assert list(df_act.columns) == ["AAA", "BBB"]
    assert len(df_act) == 1
    np.testing.assert_allclose(env_short._close_panel[1], [11.0, 20.0])

    # Single unique ticker in a stock_dim=2 fallback still pads _tics to stock_dim
    df_one_tic = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[2]],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [10.0, 11.0, 12.0],
            "macd": [1.0, 2.0, 3.0],
        },
        index=pd.Index([0, 0, 1]),  # non-contiguous for stock_dim=2 -> fallback
    )
    env_one = StockTradingEnvMinTrades(
        df=df_one_tic,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_one._tics) == ["AAA", "STK1"]


def test_preindex_edge_cases_overflow_nullable_string_and_unsorted_index():
    dates = pd.date_range("2022-01-01", periods=3, freq="B")

    # 1) Nullable StringDtype containing pd.NA must not raise TypeError
    df_str_na = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[1], dates[1]],
            "tic": pd.array(["AAA", "BBB", "AAA", pd.NA], dtype="string"),
            "close": [10.0, 20.0, 11.0, 99.0],
            "macd": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index([0, 0, 1, 1]),
    )
    env_str_na = StockTradingEnvMinTrades(
        df=df_str_na,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    np.testing.assert_allclose(env_str_na._close_panel[0], [10.0, 20.0])
    np.testing.assert_allclose(
        env_str_na._close_panel[1], [11.0, np.nan], equal_nan=True
    )

    # 2) Missing "tic" column in both contiguous multi-ticker and single-ticker fast paths
    df_no_tic = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[1], dates[1]],
            "close": [10.0, 20.0, 11.0, 21.0],
            "macd": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index([0, 0, 1, 1]),
    )
    env_no_tic = StockTradingEnvMinTrades(
        df=df_no_tic,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_no_tic._tics) == ["STK0", "STK1"]

    df_single_no_tic = pd.DataFrame(
        {
            "date": dates,
            "close": [10.0, 11.0, 12.0],
            "macd": [1.0, 2.0, 3.0],
        }
    )
    env_single_no_tic = StockTradingEnvMinTrades(
        df=df_single_no_tic,
        stock_dim=1,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0],
        buy_cost_pct=[0.001],
        sell_cost_pct=[0.001],
        reward_scaling=1e-4,
        state_space=3,
        action_space=1,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_single_no_tic._tics) == ["STK0"]

    # 3) Tiny close price must not overflow int64 in Phase 2 buy sizing or _buy_stock
    df_tiny = _make_df(
        stock_dim=2,
        num_days=3,
        closes=np.array([[1e-14, 100.0], [1e-14, 100.0], [1e-14, 100.0]]),
    )
    env_tiny = StockTradingEnvMinTrades(
        df=df_tiny,
        stock_dim=2,
        hmax=100,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    env_tiny.reset()
    env_tiny.step(np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(env_tiny.state[3:5], [100.0, 99.0])
    assert env_tiny.state[0] == pytest.approx(10_000.0 - 99.0 * 100.1, rel=1e-9)
    # Invalid price on stock 0 must not cancel valid buy on stock 1
    env_tiny.reset()
    env_tiny.state[1] = np.nan
    env_tiny.step(np.array([1.0, 1.0], dtype=np.float32))
    assert env_tiny.state[3] == 0.0
    assert env_tiny.state[4] == 99.0
    # _buy_stock also guards tiny close and NaN unit_cost
    bought_tiny = env_tiny._buy_stock(0, 100.0)
    assert bought_tiny == 100.0
    env_tiny.state[0] = float("inf")
    assert env_tiny._buy_stock(1, 10.0) == 0.0

    # 4) Unsorted numeric index sorts chronologically & 1-based index resolves day=1 to idx 0
    df_unsorted = pd.DataFrame(
        {
            "date": [dates[1], dates[1], dates[0], dates[0], dates[2], dates[2]],
            "tic": ["AAA", "BBB"] * 3,
            "close": [11.0, 21.0, 10.0, 20.0, 12.0, 22.0],
            "macd": [2.0, 4.0, 1.0, 3.0, 3.0, 5.0],
        },
        index=pd.Index([1, 1, 0, 0, 2, 2]),
    )
    env_unsorted = StockTradingEnvMinTrades(
        df=df_unsorted,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_unsorted._unique_days) == [0, 1, 2]
    np.testing.assert_allclose(env_unsorted._close_panel[0], [10.0, 20.0])
    np.testing.assert_allclose(env_unsorted._close_panel[1], [11.0, 21.0])

    df_one_based = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[1], dates[1]],
            "tic": ["AAA", "BBB", "AAA", "BBB"],
            "close": [10.0, 20.0, 11.0, 21.0],
            "macd": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index([1, 1, 2, 2]),
    )
    env_1b = StockTradingEnvMinTrades(
        df=df_one_based,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        day=1,
        print_verbosity=0,
    )
    assert env_1b._day_idx == 0
    np.testing.assert_allclose(env_1b.state[1:3], [10.0, 20.0])

    # 5) Multi-stock sell trade_history entries are distinct dicts (no shared reference)
    df_hist = _make_df(stock_dim=2, num_days=3, closes=np.full((3, 2), 100.0))
    env_hist = StockTradingEnvMinTrades(
        df=df_hist,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[10, 10],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    env_hist.reset()
    env_hist.step(np.array([-1.0, -1.0], dtype=np.float32))
    assert len(env_hist.trade_history) == 2
    assert env_hist.trade_history[0] is not env_hist.trade_history[1]


def test_unsorted_single_ticker_and_chronological_fallback_tic_order():
    dates = pd.date_range("2022-01-01", periods=3, freq="B")

    # 1) Unsorted single-ticker DataFrame must fall through to sorted fallback
    df_single_unsorted = pd.DataFrame(
        {
            "date": [dates[1], dates[0], dates[2]],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [11.0, 10.0, 12.0],
            "macd": [2.0, 1.0, 3.0],
        },
        index=pd.Index([1, 0, 2]),
    )
    env_single = StockTradingEnvMinTrades(
        df=df_single_unsorted,
        stock_dim=1,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0],
        buy_cost_pct=[0.001],
        sell_cost_pct=[0.001],
        reward_scaling=1e-4,
        state_space=3,
        action_space=1,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_single._unique_days) == [0, 1, 2]
    assert list(env_single._tics) == ["AAA"]
    np.testing.assert_allclose(env_single._close_panel[:, 0], [10.0, 11.0, 12.0])
    np.testing.assert_allclose(env_single._tech_panel[:, 0, 0], [1.0, 2.0, 3.0])
    assert env_single.state[1] == pytest.approx(10.0)
    assert env_single.data["close"] == pytest.approx(10.0)

    # 2) General fallback factorizes tickers in chronological day-0-first order
    df_reordered = pd.DataFrame(
        {
            "date": [dates[1], dates[1], dates[0], dates[0]],
            "tic": ["BBB", "AAA", "AAA", "BBB"],
            "close": [21.0, 11.0, 10.0, 20.0],
            "macd": [4.0, 2.0, 1.0, 3.0],
        },
        index=pd.Index([1, 1, 0, 0]),
    )
    env_reordered = StockTradingEnvMinTrades(
        df=df_reordered,
        stock_dim=2,
        hmax=10,
        initial_amount=10_000.0,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1e-4,
        state_space=5,
        action_space=2,
        tech_indicator_list=["macd"],
        print_verbosity=0,
    )
    assert list(env_reordered._tics) == ["AAA", "BBB"]
    np.testing.assert_allclose(env_reordered._close_panel[0], [10.0, 20.0])
    np.testing.assert_allclose(env_reordered._close_panel[1], [11.0, 21.0])
    np.testing.assert_allclose(env_reordered._tech_panel[0, 0], [1.0, 3.0])
    np.testing.assert_allclose(env_reordered._tech_panel[1, 0], [2.0, 4.0])
