"""Continuous-time mean-variance portfolio selection environment.

Setting of H. Wang and X. Y. Zhou, "Continuous-time mean-variance portfolio selection:
a reinforcement learning framework", Mathematical Finance 30(4), 2020
(https://arxiv.org/abs/1904.11392).

The market has one risky asset following a geometric Brownian motion with drift ``mu``
and volatility ``sigma``, and a riskless asset with rate ``r``. At each step the agent
chooses ``u``, the discounted dollar amount held in the risky asset, and its discounted
wealth evolves as (eq. 2 of the paper, with an Euler step of length ``dt``)

    x_{t + dt} = x_t + sigma * u * (rho * dt + sqrt(dt) * Z),   rho = (mu - r) / sigma.

The goal is the mean-variance problem: minimize Var[x_T] subject to E[x_T] = z.
Its Lagrangian form is to minimize E[(x_T - w)^2] - (w - z)^2 over policies, for a
Lagrange multiplier ``w``, so the reward is -(x_T - w)^2 at the final step and 0
otherwise. ``w`` can be set in the constructor or with ``reset(options={"w": w})``.

Since the market is a GBM, the optimal policy is known in closed form (see
``theory.py``), which makes this environment a benchmark for checking how close an RL
agent gets to the true optimum.
"""

from __future__ import annotations

import math
from typing import Optional
from typing import Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MeanVarianceEnv(gym.Env):
    """Mean-variance portfolio selection in a geometric Brownian motion market.

    Observation: ``[t, x]``, the current time and discounted wealth. The market
    parameters ``mu``, ``sigma`` and ``r`` are not observed.

    Action: ``[u]``, the discounted dollar amount held in the risky asset (negative
    values are short positions), clipped to ``[-max_position, max_position]``.

    Reward: ``-(x_T - w)^2`` at the final step, 0 otherwise.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mu: float = 0.3,
        sigma: float = 0.2,
        r: float = 0.02,
        x0: float = 1.0,
        z: float = 1.4,
        T: float = 1.0,
        dt: float = 1.0 / 252,
        w: Optional[float] = None,
        max_position: float = 1e3,
    ):
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if T <= 0 or dt <= 0 or dt > T:
            raise ValueError("T and dt must be positive with dt <= T")
        if max_position < 0:
            raise ValueError("max_position must be non-negative")
        self.mu = mu
        self.sigma = sigma
        self.r = r
        self.x0 = x0
        self.z = z
        self.T = T
        self.dt = dt
        self._sqrt_dt = math.sqrt(dt)
        self.w = z if w is None else w
        self.max_position = max_position
        self.n_steps = int(round(T / dt))
        self.observation_space = spaces.Box(
            low=np.array([0.0, -np.inf]),
            high=np.array([T, np.inf]),
            dtype=np.float64,
        )
        self.action_space = spaces.Box(
            low=-max_position, high=max_position, shape=(1,), dtype=np.float64
        )
        self._step = 0
        self._x = x0
        # Preallocated scratch buffers for zero-aliasing O(log n) affine policy rollouts
        self._scan_a = np.empty(self.n_steps, dtype=np.float64)
        self._scan_b = np.empty(self.n_steps, dtype=np.float64)
        self._scan_tmp = np.empty(self.n_steps, dtype=np.float64)

    @property
    def rho(self) -> float:
        """Market price of risk (Sharpe ratio) (mu - r) / sigma."""
        return (self.mu - self.r) / self.sigma

    @property
    def t(self) -> float:
        return self._step * self.dt

    def _obs(self) -> np.ndarray:
        return np.array([self.t, self._x], dtype=np.float64)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if options is not None and "w" in options:
            self.w = float(options["w"])
        self._step = 0
        self._x = self.x0
        return self._obs(), {"wealth": self._x}

    def step(self, action):
        arr = np.asarray(action)
        if arr.size == 0:
            raise ValueError("action must contain at least one element")
        raw_u = float(arr.reshape(-1)[0])
        max_pos = self.max_position
        if raw_u > max_pos:
            u = max_pos
        elif raw_u < -max_pos:
            u = -max_pos
        else:
            u = raw_u

        noise = self.np_random.standard_normal()
        self._x = self._x + self.sigma * u * (
            self.rho * self.dt + self._sqrt_dt * noise
        )
        self._step += 1
        terminated = self._step >= self.n_steps
        reward = -((self._x - self.w) ** 2) if terminated else 0.0
        return self._obs(), float(reward), terminated, False, {"wealth": self._x}

    def rollout_affine_policy(
        self,
        gain: float,
        target: float,
        noise_std: np.ndarray,
        noises: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Simulate one full episode under an affine Gaussian feedback policy.

        At each step ``i = 0, ..., n_steps - 1``, the action is
        ``u_i = clip(gain * (x_i - target) + noise_std[i] * noises[i], -max_position, max_position)``.

        Uses an O(log n) associative prefix scan over the linear recurrence
        ``x_{i+1} = a_i x_i + b_i`` when well-conditioned and unclipped, with exact
        sequential fallback whenever any step hits ``max_position`` or the scan
        condition number exceeds float64 safety bounds.

        Returns ``(wealth_path, trade_signal)`` where ``trade_signal = sum_i u_i * (x_{i+1} - x_i)``.
        """
        n = self.n_steps
        if noise_std.shape[0] != n or noises.shape[0] != n:
            raise ValueError(
                f"noise_std and noises must have length {n}, got "
                f"{noise_std.shape[0]} and {noises.shape[0]}."
            )

        market_z = self.np_random.standard_normal(n)
        r = self.sigma * (self.rho * self.dt + self._sqrt_dt * market_z)
        nu = noise_std * noises

        # Linear recurrence: x_{i+1} = a_i * x_i + b_i
        a = self._scan_a
        b = self._scan_b
        tmp = self._scan_tmp
        np.multiply(r, gain, out=a)
        a += 1.0
        np.subtract(nu, gain * target, out=b)
        b *= r

        # Hillis-Steele parallel prefix composition using disjoint scratch buffer `tmp`
        s = 1
        while s < n:
            np.multiply(a[s:], b[:-s], out=tmp[s:])
            b[s:] += tmp[s:]
            np.multiply(a[s:], a[:-s], out=tmp[s:])
            a[s:] = tmp[s:]
            s <<= 1

        x = np.empty(n + 1, dtype=np.float64)
        x0 = float(self.x0)
        x[0] = x0
        np.multiply(a, x0, out=x[1:])
        x[1:] += b

        max_pos = self.max_position
        if n == 0 or (
            np.isfinite(a[-1])
            and float(np.max(np.abs(a))) < 1e6
            and bool(np.all(np.isfinite(x)))
        ):
            u = gain * (x[:-1] - target) + nu
            if bool(np.all((u >= -max_pos) & (u <= max_pos))):
                self._x = float(x[-1])
                self._step = n
                return x, float(np.dot(u, x[1:] - x[:-1]))

        # Exact sequential fallback when any step clips or prefix scan is ill-conditioned
        r_list = r.tolist()
        nu_list = nu.tolist()
        x_cur = x0
        x[0] = x_cur
        signal = 0.0
        for i in range(n):
            ui = gain * (x_cur - target) + nu_list[i]
            if ui > max_pos:
                ui = max_pos
            elif ui < -max_pos:
                ui = -max_pos
            dx = ui * r_list[i]
            x_cur += dx
            x[i + 1] = x_cur
            signal += ui * dx

        self._x = x_cur
        self._step = n
        return x, signal
