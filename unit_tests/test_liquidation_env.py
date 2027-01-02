import numpy as np
import pytest

from meta.env_execution_optimizing.liquidation.env_execution_optimizing import (
    MarketEnvironment,
)


def test_stop_transactions_halts_both_agents():
    env = MarketEnvironment(randomSeed=0)
    env.reset(seed=0, liquid_time=10, num_trades=10)
    env.start_transactions()
    assert env.transacting1 is True
    assert env.transacting2 is True

    env.stop_transactions()
    assert env.transacting1 is False
    assert env.transacting2 is False

    shares_before = (env.shares_remaining1, env.shares_remaining2)
    horizon_before = env.timeHorizon
    _, r1, r2, _, _, info = env.step(0.5, 0.5)

    assert env.shares_remaining1 == shares_before[0]
    assert env.shares_remaining2 == shares_before[1]
    assert env.timeHorizon == horizon_before
    assert not hasattr(info, "share_to_sell_now1")
    assert not hasattr(info, "share_to_sell_now2")
    assert r1[0] == 0.0
    assert r2[0] == 0.0


@pytest.mark.parametrize("as_array", [False, True])
def test_action_above_one_does_not_oversell_or_short(as_array):
    env = MarketEnvironment(randomSeed=0)
    env.reset(seed=0, liquid_time=10, num_trades=10)
    env.start_transactions()

    a1 = np.array([1.5]) if as_array else 1.5
    a2 = np.array([2.0]) if as_array else 2.0
    _, _, _, done1, done2, info = env.step(a1, a2)

    assert info.share_to_sell_now1 == env.total_shares1
    assert info.share_to_sell_now2 == env.total_shares2
    assert env.shares_remaining1 == 0.0
    assert env.shares_remaining2 == 0.0
    assert done1 is True
    assert done2 is True


def test_negative_action_does_not_buy_back_shares():
    env = MarketEnvironment(randomSeed=0)
    env.reset(seed=0, liquid_time=10, num_trades=10)
    env.start_transactions()

    _, _, _, done1, done2, info = env.step(-0.5, -0.25)

    assert info.share_to_sell_now1 == 0.0
    assert info.share_to_sell_now2 == 0.0
    assert env.shares_remaining1 == env.total_shares1
    assert env.shares_remaining2 == env.total_shares2
    assert done1 is False
    assert done2 is False


def test_normal_liquidation_trajectory_completes_cleanly():
    env = MarketEnvironment(randomSeed=42)
    init_state = env.reset(seed=42, liquid_time=10, num_trades=5)
    env.start_transactions()

    done1 = False
    done2 = False
    for step_idx in range(5):
        frac = 0.25 if step_idx < 4 else 1.0
        state, _, _, done1, done2, info = env.step(frac, frac)
        assert state.shape == init_state.shape
        assert 0.0 <= env.shares_remaining1 <= env.total_shares1
        assert 0.0 <= env.shares_remaining2 <= env.total_shares2
        assert info.share_to_sell_now1 >= 0.0
        assert info.share_to_sell_now2 >= 0.0

    assert done1 is True
    assert done2 is True
    assert env.shares_remaining1 == 0.0
    assert env.shares_remaining2 == 0.0
