import numpy as np
import pytest

from meta.env_crypto_trading.env_multiple_crypto import CryptoEnv


def _make_config(num_steps=20, num_cryptos=2, tech_dim=4, initial_prices=None):
    prices = np.full((num_steps, num_cryptos), 100.0, dtype=np.float32)
    if initial_prices is not None:
        prices[0] = initial_prices
    tech = np.ones((num_steps, tech_dim), dtype=np.float32)
    return {"price_array": prices, "tech_array": tech}


@pytest.mark.parametrize("lookback", [1, 3, 5])
def test_state_dim_matches_reset_and_step_observations(lookback):
    config = _make_config(num_steps=20, num_cryptos=3, tech_dim=4)
    env = CryptoEnv(config=config, lookback=lookback)
    obs = env.reset()
    assert obs.shape == (env.state_dim,)
    next_obs, _, _, _ = env.step(np.zeros(env.action_dim))
    assert next_obs.shape == (env.state_dim,)


def test_max_step_reaches_end_of_data_without_index_error():
    # With num_steps=10 and lookback=5, previously max_step = 10 - 5 - 1 = 4,
    # while time started at 4 and incremented to 5, 6, ..., causing IndexError
    # without ever setting done=True.
    config = _make_config(num_steps=10, num_cryptos=2, tech_dim=3)
    env = CryptoEnv(config=config, lookback=5)
    env.reset()
    steps = 0
    done = False
    while not done and steps < 20:
        _, _, done, _ = env.step(np.zeros(env.action_dim))
        steps += 1
    assert done is True
    assert env.time == len(config["price_array"]) - 1
    assert steps == 10 - 5


def test_buy_respects_transaction_fee_and_keeps_cash_non_negative():
    config = _make_config(
        num_steps=10, num_cryptos=2, tech_dim=2, initial_prices=[100.0, 100.0]
    )
    env = CryptoEnv(
        config=config,
        lookback=1,
        initial_capital=1000.0,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
    )
    env.reset()
    # action_norm_vector for price=100 is (1 / 10**2) * 10000 = 100.0 -> action=10 requests 1000 shares
    # 10 shares at 100 with 0.1% fee costs 1001.0 > 1000.0
    env.step(np.array([10.0, 0.0]))
    assert env.cash >= 0.0
    assert env.stocks[0] * 100.0 * (1 + env.buy_cost_pct) <= 1000.0 + 1e-9
    assert env.stocks[0] > 0.0


def test_step_does_not_mutate_caller_actions_in_place():
    config = _make_config(
        num_steps=10, num_cryptos=2, tech_dim=2, initial_prices=[100.0, 10.0]
    )
    env = CryptoEnv(config=config, lookback=1)
    env.reset()
    actions = np.array([1.0, -2.0], dtype=np.float64)
    original = actions.copy()
    env.step(actions)
    np.testing.assert_array_equal(actions, original)


def test_reset_clears_returns_between_episodes():
    config = _make_config(
        num_steps=6, num_cryptos=1, tech_dim=2, initial_prices=[100.0]
    )
    env = CryptoEnv(config=config, lookback=1, initial_capital=10000.0)
    env.reset()

    # Run full episode 1
    done = False
    while not done:
        _, reward_ep1, done, _ = env.step(np.array([1.0]))
    assert env.episode_return > 0.0
    assert env.gamma_return != 0.0

    # Reset for episode 2 and run identical actions; reward and gamma_return must match episode 1
    env.reset()
    assert env.episode_return == 0.0
    assert env.gamma_return == 0.0
    assert env.cumu_return == 1.0

    done = False
    while not done:
        _, reward_ep2, done, _ = env.step(np.array([1.0]))
    assert env.gamma_return == pytest.approx(reward_ep1)
    assert reward_ep2 == pytest.approx(reward_ep1)


def test_zero_initial_price_does_not_crash_action_normalizer():
    config = _make_config(
        num_steps=6, num_cryptos=2, tech_dim=2, initial_prices=[0.0, 100.0]
    )
    env = CryptoEnv(config=config, lookback=1)
    env.reset()
    assert np.isfinite(env.action_norm_vector).all()
    assert (env.action_norm_vector > 0).all()
