import json

import numpy as np
import pandas as pd
import pytest

from meta.env_fx_trading.env_fx import tgym


def _make_fx_df(lows=None, highs=None, closes=None, num_bars=6):
    times = [f"2023-01-02 00:0{i}:00" for i in range(num_bars)]
    return pd.DataFrame(
        {
            "time": times,
            "symbol": ["EURUSD"] * num_bars,
            "Open": [1.1000] * num_bars,
            "High": highs if highs is not None else [1.1005] * num_bars,
            "Low": lows if lows is not None else [1.0995] * num_bars,
            "Close": closes if closes is not None else [1.1000] * num_bars,
            "weekday": [0] * num_bars,
        }
    )


def _make_config(tmp_path, limit_order=False, limit_order_expiration=3):
    cfg = {
        "env": {
            "observation_list": ["Open", "High", "Low", "Close"],
            "over_night_cash_penalty": 0,
            "balance": 10000,
            "asset_col": "symbol",
            "time_col": "time",
            "random_start": False,
            "log_filename": str(tmp_path / "log_"),
        },
        "symbol": {
            "EURUSD": {
                "point": 100000,
                "max_spread": 50,
                "transaction_fee": 0,
                "over_night_penalty": 0,
                "stop_loss_max": 300,
                "profit_taken_max": 2500,
                "max_current_holding": 10,
                "limit_order": limit_order,
                "limit_order_expiration": limit_order_expiration,
            }
        },
    }
    cfg_path = tmp_path / "fx_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(cfg_path)


@pytest.mark.parametrize("side", [0, 1])
def test_done_closes_all_live_positions_and_decrements_holding(tmp_path, side):
    cfg_path = _make_config(tmp_path, limit_order=False)
    df = _make_fx_df(num_bars=5)
    env = tgym(df, env_config_file=cfg_path)
    env.reset()

    # Open two positions in the same direction on steps 1 and 2
    env.step(np.array([float(side)]))
    env.step(np.array([float(side)]))
    assert len(env.transaction_live) == 2
    assert env.current_holding == [2]

    # Step until episode ends; both live positions must close and holding must reach 0
    done = False
    while not done:
        _, _, done, _ = env.step(np.array([2.0]))

    assert done is True
    assert env.transaction_live == []
    assert env.current_holding == [0]
    assert len(env.transaction_history) == 2


def test_max_drawdown_tracks_worst_negative_drawdown_for_buy_and_sell(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=False)

    # Buy drawdown (SL is 300 pts = 0.0030): open at 1.1000, Low drops to 1.0980 (-200) then 1.0975 (-250)
    df_buy = _make_fx_df(
        lows=[1.1000, 1.1000, 1.0980, 1.0975, 1.0990, 1.1000],
        highs=[1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000],
        num_bars=6,
    )
    env_buy = tgym(df_buy, env_config_file=cfg_path)
    env_buy.reset()
    env_buy.step(np.array([0.0]))  # step 1: open buy at 1.1000
    env_buy.step(np.array([2.0]))  # step 2: Low=1.0980 -> -200
    assert env_buy.max_draw_downs == [-200.0]
    assert env_buy.max_draw_down_pct == pytest.approx(200.0 / 10000.0 * 100.0)
    env_buy.step(np.array([2.0]))  # step 3: Low=1.0975 -> -250
    assert env_buy.max_draw_downs == [-250.0]
    assert env_buy.max_draw_down_pct == pytest.approx(250.0 / 10000.0 * 100.0)
    env_buy.step(np.array([2.0]))  # step 4: Low=1.0990 -> -100 (worst DD remains -250)
    assert env_buy.max_draw_downs == [-250.0]

    # Sell drawdown (SL is 300 pts = 0.0030): open at 1.1000, High rises to 1.1020 (-200) then 1.1025 (-250)
    df_sell = _make_fx_df(
        lows=[1.1000] * 6,
        highs=[1.1000, 1.1000, 1.1020, 1.1025, 1.1010, 1.1000],
        num_bars=6,
    )
    env_sell = tgym(df_sell, env_config_file=cfg_path)
    env_sell.reset()
    env_sell.step(np.array([1.0]))  # step 1: open sell at 1.1000
    env_sell.step(np.array([2.0]))  # step 2: High=1.1020 -> -200
    assert env_sell.max_draw_downs == [-200.0]
    env_sell.step(np.array([2.0]))  # step 3: High=1.1025 -> ~-250
    assert env_sell.max_draw_downs[0] == pytest.approx(-250.0, abs=1)
    assert env_sell.max_draw_down_pct == pytest.approx(250.0 / 10000.0 * 100.0, abs=0.1)


def test_stop_loss_closes_all_live_positions_on_same_bar(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=False)
    # Open two buys at 1.1000, then drop to SL (1.0970) on bar 3 -> both must close
    df = _make_fx_df(
        lows=[1.1000, 1.1000, 1.1000, 1.0970, 1.1000],
        num_bars=5,
    )
    env = tgym(df, env_config_file=cfg_path)
    env.reset()
    env.step(np.array([0.0]))  # step 1: buy #1
    env.step(np.array([0.0]))  # step 2: buy #2
    _, reward, done, _ = env.step(np.array([2.0]))  # step 3: SL triggers for both

    assert done is False
    assert env.transaction_live == []
    assert env.current_holding == [0]
    assert len(env.transaction_history) == 2
    assert reward == pytest.approx(-600.0)


def test_limit_order_triggers_when_price_crosses(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=True, limit_order_expiration=3)
    # Bar 1 places buy limit at Low=1.0995; Bar 2 dips to 1.0994 -> triggers fill
    df = _make_fx_df(
        lows=[1.0995, 1.0995, 1.0994, 1.1000, 1.1000],
        num_bars=5,
    )
    env = tgym(df, env_config_file=cfg_path)
    env.reset()
    env.step(np.array([0.0]))  # step 1: place buy limit at 1.0995
    assert len(env.transaction_limit_order) == 1
    env.step(
        np.array([0.0])
    )  # step 2: Low=1.0994 <= 1.0995 -> fills Ticket 1 and queues Ticket 2
    assert len(env.transaction_live) == 1
    assert env.transaction_live[0]["Ticket"] == 1
    assert env.current_holding == [1]
    assert len(env.transaction_limit_order) == 1
    assert env.transaction_limit_order[0]["Ticket"] == 2


def test_limit_order_expiration_lasts_configured_bars(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=True, limit_order_expiration=3)
    # Bar 1 places buy limit at Low=1.0995; subsequent bars have Low=1.0998 (unfilled)
    df = _make_fx_df(
        lows=[1.0995, 1.0995, 1.0998, 1.0998, 1.0998, 1.0998],
        num_bars=6,
    )
    env = tgym(df, env_config_file=cfg_path)
    env.reset()

    env.step(np.array([0.0]))  # step 1: place buy limit at 1.0995 (LimitStep=1, exp=3)
    assert len(env.transaction_limit_order) == 1

    env.step(np.array([0.0]))  # step 2 (age 1): must NOT expire yet
    env.step(np.array([0.0]))  # step 3 (age 2): must NOT expire yet
    expired = [tr for tr in env.transaction_history if tr["Status"] == 4]
    assert expired == []

    env.step(np.array([0.0]))  # step 4 (age 3 == expiration): expires unfilled order
    expired = [tr for tr in env.transaction_history if tr["Status"] == 4]
    assert len(expired) == 1
    assert expired[0]["LimitStep"] == 1
    assert expired[0]["CloseStep"] == 4


def test_limit_order_process_handles_multiple_orders_same_bar(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=True, limit_order_expiration=3)
    df = _make_fx_df(lows=[1.0998] * 6, num_bars=6)
    env = tgym(df, env_config_file=cfg_path)
    env.reset()

    # Seed two pending buy limit orders at the same price and cancel both on one bar
    env.transaction_limit_order = [
        {
            "Ticket": 1,
            "Symbol": "EURUSD",
            "Type": 0,
            "ActionPrice": 1.0995,
            "LimitStep": 1,
            "Status": 0,
            "CloseStep": -1,
        },
        {
            "Ticket": 2,
            "Symbol": "EURUSD",
            "Type": 0,
            "ActionPrice": 1.0995,
            "LimitStep": 1,
            "Status": 0,
            "CloseStep": -1,
        },
    ]
    env._o, env._h, env._l, env._c = 1.1000, 1.1005, 1.0998, 1.1000
    env._limit_order_process(0, 1, False)

    assert env.transaction_limit_order == []
    assert len(env.transaction_history) == 2
    assert all(tr["Status"] == 3 for tr in env.transaction_history)


def test_reset_increments_episode_counter(tmp_path):
    cfg_path = _make_config(tmp_path, limit_order=False)
    df = _make_fx_df(num_bars=4)
    env = tgym(df, env_config_file=cfg_path)

    env.reset()
    assert env.episode == 0
    env.step(np.array([0.0]))
    assert env.max_draw_downs == [0.0]

    env.reset()
    assert env.episode == 1

    env.reset()
    assert env.episode == 2
