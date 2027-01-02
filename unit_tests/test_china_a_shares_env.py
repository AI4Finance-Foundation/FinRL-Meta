import numpy as np
import pandas as pd
import pytest

from meta.env_stock_trading.env_stocktrading_China_A_shares import StockTradingEnv


def _make_df(tics, num_days=4, date_col="date", with_turbulence=False):
    dates = (
        pd.date_range("2023-01-03", periods=num_days, freq="B")
        .strftime("%Y-%m-%d")
        .tolist()
    )
    rows = []
    for day_idx, dt in enumerate(dates):
        for tic_idx, tic in enumerate(tics):
            price = 100.0 + 10.0 * tic_idx + day_idx
            row = {
                date_col: dt,
                "tic": tic,
                "open": price,
                "high": price + 1.0,
                "low": price - 1.0,
                "close": price,
                "macd": 0.1 * (tic_idx + 1),
            }
            if with_turbulence:
                row["turbulence"] = 0.0
            rows.append(row)
    df = pd.DataFrame(rows)
    df.index = df[date_col].factorize()[0]
    return df


def test_china_a_shares_env_supports_time_column():
    df = _make_df(["600000.XSHG", "000612.XSHE"], num_days=4, date_col="time")
    stock_dim = 2
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=100000,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        print_verbosity=10,
    )
    assert env.date_memory == ["2023-01-03"]
    state, reward, done, _ = env.step(np.array([1.0, 1.0]))
    assert env.date_memory[-1] == "2023-01-03"
    assert done is False


def test_china_a_shares_env_single_stock_time_column():
    df = _make_df(["600000.XSHG"], num_days=3, date_col="time")
    stock_dim = 1
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=100000,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        print_verbosity=10,
    )
    assert env.date_memory == ["2023-01-03"]


@pytest.mark.parametrize("hundred_each_trade", [False, True])
def test_buy_stock_never_makes_cash_negative(hundred_each_trade):
    df = _make_df(["600000.XSHG", "000612.XSHE"], num_days=4, date_col="date")
    stock_dim = 2
    # Cash=20000, price[0]=100, fee=0.001:
    # 200 shares would cost 20020 > 20000 (previously drove cash to -20.0)
    initial_amount = 20000.0 if hundred_each_trade else 10000.0
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=200,
        initial_amount=initial_amount,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        hundred_each_trade=hundred_each_trade,
        print_verbosity=10,
    )
    env.step(np.array([1.0, 0.0]))
    assert env.state[0] >= 0.0
    expected_shares = 100 if hundred_each_trade else 99
    assert env.state[1 + stock_dim] == expected_shares


def test_buy_stock_with_non_positive_cash_does_not_sell():
    df = _make_df(["600000.XSHG", "000612.XSHE"], num_days=3, date_col="date")
    stock_dim = 2
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=10000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        hundred_each_trade=False,
        print_verbosity=10,
    )
    env.state[0] = -5.0
    env.state[1 + stock_dim] = 50
    bought = env._buy_stock(0, 10)
    assert bought == 0
    assert env.state[1 + stock_dim] == 50


def test_sell_stock_odd_lot_does_not_increment_trades():
    df = _make_df(["600000.XSHG", "000612.XSHE"], num_days=3, date_col="date")
    stock_dim = 2
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=10000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        hundred_each_trade=True,
        print_verbosity=10,
    )
    # Hold 50 shares (less than 1 lot of 100)
    env.state[1 + stock_dim] = 50
    initial_cash = env.state[0]
    sold = env._sell_stock(0, -50)
    assert sold == 0
    assert env.trades == 0
    assert env.cost == 0
    assert env.state[0] == initial_cash
    assert env.state[1 + stock_dim] == 50


def test_initial_buy_with_hundred_each_trade_rounds_lots_cleanly():
    df = _make_df(["600000.XSHG", "000612.XSHE"], num_days=3, date_col="date")
    stock_dim = 2
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=100000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        initial_buy=True,
        hundred_each_trade=True,
        print_verbosity=10,
    )
    # 0.5 * 100,000 // 2 = 25,000 per stock at prices 100 and 110 -> 250 and 227 -> 200 and 200
    holdings = env.state[1 + stock_dim : 1 + 2 * stock_dim]
    assert holdings == [200, 200]
    assert env.state[0] == pytest.approx(100000.0 - (200 * 100.0 + 200 * 110.0))


def test_initial_buy_works_for_single_stock():
    df = _make_df(["600000.XSHG"], num_days=3, date_col="time")
    stock_dim = 1
    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=100000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        reward_scaling=1e-4,
        state_space=1 + 2 * stock_dim + 1,
        action_space=stock_dim,
        tech_indicator_list=["macd"],
        initial_buy=True,
        hundred_each_trade=True,
        print_verbosity=10,
    )
    # 50,000 at price 100 -> 500 shares
    assert env.state[1 + stock_dim] == 500
    assert env.state[0] == pytest.approx(50000.0)
