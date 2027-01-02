import ast
import math
import os

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from meta.env_mean_variance import theory
from meta.env_mean_variance.emv_agent import EMVAgent
from meta.env_mean_variance.emv_agent import EMVConfig
from meta.env_mean_variance.env_mean_variance import MeanVarianceEnv


def test_mean_variance_env_validation_and_step_clipping():
    with pytest.raises(ValueError):
        MeanVarianceEnv(max_position=-1.0)

    env = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=0.25, max_position=5.0)
    env.reset(seed=7)
    with pytest.raises(ValueError):
        env.step([])

    # Verify clipping and exact Euler update
    env2 = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=0.25, max_position=5.0)
    env2.reset(seed=7)
    env2.np_random.standard_normal()  # burn same draw as empty-action check
    env2.reset(seed=7)

    obs, reward, terminated, truncated, info = env2.step(np.array([100.0]))
    assert obs[0] == pytest.approx(0.25)
    assert not terminated and not truncated
    assert reward == 0.0
    assert info["wealth"] == obs[1]


def test_rollout_affine_policy_matches_step_by_step_unclipped_and_clipped():
    # 1) Unclipped path: Hillis-Steele prefix scan matches sequential Euler rollout
    env = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=1.0 / 252, max_position=1e3)
    n_steps = env.n_steps
    times = np.arange(n_steps + 1, dtype=np.float64) * env.dt
    agent_rng = np.random.default_rng(99)

    gain = -4.5
    target = 1.4
    std_scale = 0.15
    phi2 = 0.8
    noise_std = std_scale * np.exp(-phi2 * times[:-1])
    noises = agent_rng.standard_normal(n_steps)

    env.reset(seed=42, options={"w": target})
    x_scan, sig_scan = env.rollout_affine_policy(gain, target, noise_std, noises)

    # Reconstruct exact step-by-step rollout using identical market & policy shocks
    env_ref = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=1.0 / 252, max_position=1e3)
    env_ref.reset(seed=42, options={"w": target})
    market_z = env_ref.np_random.standard_normal(n_steps)
    x_ref = np.empty(n_steps + 1, dtype=np.float64)
    x_ref[0] = env_ref.x0
    sig_ref = 0.0
    for i in range(n_steps):
        u = float(
            np.clip(gain * (x_ref[i] - target) + noise_std[i] * noises[i], -1e3, 1e3)
        )
        x_ref[i + 1] = x_ref[i] + env_ref.sigma * u * (
            env_ref.rho * env_ref.dt + math.sqrt(env_ref.dt) * market_z[i]
        )
        sig_ref += u * (x_ref[i + 1] - x_ref[i])

    np.testing.assert_allclose(x_scan, x_ref, rtol=1e-12, atol=1e-12)
    assert sig_scan == pytest.approx(sig_ref, rel=1e-12, abs=1e-12)
    assert env._x == pytest.approx(x_ref[-1], rel=1e-12)
    assert env._step == n_steps

    # 2) Tight max_position forces exact clipped sequential fallback
    env_clip = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=1.0 / 100, max_position=0.5)
    n_c = env_clip.n_steps
    t_c = np.arange(n_c + 1, dtype=np.float64) * env_clip.dt
    ns_c = 0.2 * np.exp(-0.5 * t_c[:-1])
    z_c = np.random.default_rng(11).standard_normal(n_c) * 3.0  # triggers clipping

    env_clip.reset(seed=5, options={"w": 1.4})
    x_c, sig_c = env_clip.rollout_affine_policy(-5.0, 1.4, ns_c, z_c)

    env_clip_ref = MeanVarianceEnv(mu=0.3, sigma=0.2, dt=1.0 / 100, max_position=0.5)
    env_clip_ref.reset(seed=5, options={"w": 1.4})
    mz_c = env_clip_ref.np_random.standard_normal(n_c)
    x_cr = np.empty(n_c + 1, dtype=np.float64)
    x_cr[0] = env_clip_ref.x0
    sig_cr = 0.0
    for i in range(n_c):
        u = float(np.clip(-5.0 * (x_cr[i] - 1.4) + ns_c[i] * z_c[i], -0.5, 0.5))
        x_cr[i + 1] = x_cr[i] + env_clip_ref.sigma * u * (
            env_clip_ref.rho * env_clip_ref.dt + math.sqrt(env_clip_ref.dt) * mz_c[i]
        )
        sig_cr += u * (x_cr[i + 1] - x_cr[i])

    np.testing.assert_allclose(x_c, x_cr, rtol=1e-14, atol=1e-14)
    assert sig_c == pytest.approx(sig_cr, rel=1e-14, abs=1e-14)

    # 3) Extreme volatility / ill-conditioned scan falls back cleanly without NaN/overflow
    env_ext = MeanVarianceEnv(mu=2.0, sigma=5.0, dt=1.0 / 100, max_position=1e3)
    n_e = env_ext.n_steps
    env_ext.reset(seed=9, options={"w": 1.4})
    x_e, sig_e = env_ext.rollout_affine_policy(
        -30.0, 1.4, np.full(n_e, 0.5), np.zeros(n_e)
    )
    assert np.all(np.isfinite(x_e))
    assert np.isfinite(sig_e)

    # 4) Mismatched noise lengths raise ValueError
    with pytest.raises(ValueError):
        env.reset(seed=0)
        env.rollout_affine_policy(-1.0, 1.4, np.ones(n_steps - 1), np.ones(n_steps))


def test_custom_env_subclass_step_is_never_bypassed():
    class CountingEnv(MeanVarianceEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.step_calls = 0

        def step(self, action):
            self.step_calls += 1
            return super().step(action)

    env = CountingEnv(mu=0.3, sigma=0.2, dt=0.1)
    agent = EMVAgent(env, EMVConfig(sign_aware=True))
    rng = np.random.default_rng(3)
    for _ in range(4):
        agent.run_episode(rng, seed=0)
        agent.update(np.ones(env.n_steps + 1))
    assert env.step_calls == 4 * env.n_steps


def test_emv_config_validation_and_policy_scalar_vs_array_parity():
    with pytest.raises(ValueError):
        EMVConfig(lam=0.0)
    with pytest.raises(ValueError):
        EMVConfig(N=0)
    with pytest.raises(ValueError):
        EMVConfig(min_phi2=0.0)
    with pytest.raises(ValueError):
        EMVConfig(grad_clip=-1.0)

    agent = EMVAgent(MeanVarianceEnv())
    agent.phi1, agent.phi2, agent.w = 0.2, 0.7, 1.3
    t_arr = np.linspace(0.0, 1.0, 11)
    x_arr = np.linspace(0.8, 1.5, 11)
    m_arr, v_arr = agent.policy(t_arr, x_arr)
    for i in range(len(t_arr)):
        m_s, v_s = agent.policy(float(t_arr[i]), float(x_arr[i]))
        assert m_s == pytest.approx(float(m_arr[i]), rel=1e-14)
        assert v_s == pytest.approx(float(v_arr[i]), rel=1e-14)


def test_emv_agent_source_never_accesses_market_parameters():
    repo_or_wt = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    agent_path = os.path.join(repo_or_wt, "meta", "env_mean_variance", "emv_agent.py")
    with open(agent_path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    forbidden_attrs = {"mu", "sigma", "r", "rho"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            pytest.fail(f"EMVAgent must never access market parameter '.{node.attr}'")


@pytest.mark.parametrize(
    ("mu", "sigma"),
    [(0.3, 0.1), (0.1, 0.2), (-0.3, 0.1)],
)
def test_emv_fast_training_converges_and_is_reproducible(mu, sigma):
    def _run():
        env = MeanVarianceEnv(mu=mu, sigma=sigma)
        agent = EMVAgent(env, EMVConfig(sign_aware=True, grad_clip=10.0))
        return agent.train(2000, seed=0)

    t1 = _run()
    t2 = _run()
    np.testing.assert_array_equal(t1, t2)

    env = MeanVarianceEnv(mu=mu, sigma=sigma)
    m_star, v_star = theory.optimal_terminal_moments(env.z, env.x0, env.rho, env.T)
    tail = t1[-500:]
    assert abs(tail.mean() - m_star) < 0.25
    assert tail.var(ddof=1) < max(v_star * 3.0, 0.5)
