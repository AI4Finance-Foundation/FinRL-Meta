import warnings

import numpy as np
import pytest

from meta.env_stock_trading.env_stock_trading import StockTradingEnv


def _make_config(
    prices,
    turbulence=None,
    tech_dim=2,
    if_train=False,
):
    price_array = np.asarray(prices, dtype=np.float32)
    if turbulence is None:
        turbulence = np.zeros(price_array.shape[0], dtype=np.float32)
    else:
        turbulence = np.asarray(turbulence, dtype=np.float32)
    tech_array = np.ones((price_array.shape[0], tech_dim), dtype=np.float32)
    return {
        "price_array": price_array,
        "tech_array": tech_array,
        "turbulence_array": turbulence,
        "if_train": if_train,
    }


def test_buy_accounts_for_transaction_fee_and_keeps_cash_non_negative():
    cfg = _make_config([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]])
    # Cash=10000, price=100, buy_cost_pct=1e-3 -> 100 shares cost 10010 > 10000;
    # max fee-aware affordable shares per stock is 99 (9909.9).
    env = StockTradingEnv(
        cfg,
        initial_capital=10000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        max_stock=100,
    )
    env.reset()
    env.step(np.array([1.0, 1.0], dtype=np.float32))

    assert env.cash >= 0.0
    assert env.cash == pytest.approx(10000.0 - 99.0 * 100.0 * 1.001)
    np.testing.assert_array_equal(env.stocks, np.array([99.0, 0.0], dtype=np.float32))
    # Stock 1 had 0 affordable shares, so its cooldown must not be reset
    assert env.stocks_cool_down[0] == 0
    assert env.stocks_cool_down[1] == 1


def test_zero_share_sell_does_not_reset_cooldown():
    cfg = _make_config([[100.0], [100.0], [100.0]])
    env = StockTradingEnv(
        cfg,
        initial_capital=10000.0,
        max_stock=100,
        initial_stocks=np.array([0.0], dtype=np.float32),
    )
    env.reset()
    env.step(np.array([-1.0], dtype=np.float32))
    assert env.stocks[0] == 0.0
    assert env.stocks_cool_down[0] == 1


def test_turbulence_liquidation_skips_non_positive_prices():
    cfg = _make_config(
        prices=[[100.0, 50.0, 25.0], [100.0, 0.0, -5.0], [100.0, 50.0, 25.0]],
        turbulence=[0.0, 200.0, 0.0],
    )
    env = StockTradingEnv(
        cfg,
        initial_capital=1000.0,
        buy_cost_pct=0.0,
        sell_cost_pct=1e-3,
        turbulence_thresh=99.0,
        initial_stocks=np.array([10.0, 20.0, 40.0], dtype=np.float32),
    )
    env.reset()
    env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))

    # Only stock 0 (price=100) is liquidated; stocks 1 (price=0) and 2 (price=-5) are preserved
    assert env.cash == pytest.approx(1000.0 + 10.0 * 100.0 * (1.0 - 1e-3))
    np.testing.assert_array_equal(
        env.stocks, np.array([0.0, 20.0, 40.0], dtype=np.float32)
    )
    assert env.stocks_cool_down[0] == 0
    np.testing.assert_array_equal(env.stocks_cool_down[1:], np.array([1, 1]))


def test_sigmoid_sign_handles_zero_threshold_without_error_or_nan():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert StockTradingEnv.sigmoid_sign(5.0, 0.0) == 0.0
        assert StockTradingEnv.sigmoid_sign(0, 0.0) == 0.0
        arr_res = StockTradingEnv.sigmoid_sign(np.array([1.0, 0.0, -2.0]), 0.0)
        np.testing.assert_array_equal(arr_res, np.zeros(3, dtype=np.float64))

    assert caught == []

    # Full environment construction with turbulence_thresh=0 must stay finite
    cfg = _make_config([[100.0], [101.0]], turbulence=[0.0, 10.0])
    env = StockTradingEnv(cfg, turbulence_thresh=0.0)
    obs = env.reset()
    assert np.all(np.isfinite(obs))
    assert env.turbulence_bool[1] == 1.0


def test_sigmoid_sign_numerically_stable_for_extreme_inputs():
    with np.errstate(over="raise", invalid="raise"), warnings.catch_warnings(
        record=True
    ) as caught:
        warnings.simplefilter("always")
        extreme = np.array([1e4, -1e4, 0.0, 1.0, -1.0, np.nan, np.inf, -np.inf])
        res = StockTradingEnv.sigmoid_sign(extreme, 1.0)

        assert res[0] == pytest.approx(0.5)
        assert res[1] == pytest.approx(-0.5)
        assert res[2] == pytest.approx(0.0)
        assert res[3] == pytest.approx(1.0 / (1.0 + np.exp(-np.e)) - 0.5)
        assert res[4] == pytest.approx(np.exp(-np.e) / (1.0 + np.exp(-np.e)) - 0.5)
        assert np.isnan(res[5])
        assert res[6] == pytest.approx(0.5)
        assert res[7] == pytest.approx(-0.5)

        assert StockTradingEnv.sigmoid_sign(1e4, 1.0) == pytest.approx(0.5)
        assert StockTradingEnv.sigmoid_sign(-1e4, 1.0) == pytest.approx(-0.5)

    assert caught == []
