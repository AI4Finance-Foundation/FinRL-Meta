import multiprocessing as mp
import time
from collections import OrderedDict

import gym
import numpy as np
import pytest

from meta.env_execution_optimizing.order_execution_qlib.trade.vecenv import (
    ShArray,
    ShmemVectorEnv,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _copy_obs,
    _decode_obs,
    _encode_obs,
    _setup_buf,
)


class _DummyOrderEnv(gym.Env):
    """Deterministic lightweight order-execution test environment."""

    def __init__(self, obs_shape=(16, 8), step_delay=0.0, new_gym_api=False):
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self._obs_shape = obs_shape
        self._step_delay = step_delay
        self._new_gym_api = new_gym_api
        self._step_count = 0
        self._seed = 0
        self._log_enabled = False
        self.closed = False

    def reset(self, sample=None):
        self._step_count = 0
        base = float(sample) if sample is not None else float(self._seed)
        obs = np.full(self._obs_shape, base, dtype=np.float32)
        if self._new_gym_api:
            return obs, {"reset": True}
        return obs

    def step(self, action):
        if self._step_delay > 0:
            time.sleep(self._step_delay)
        self._step_count += 1
        obs = np.full(
            self._obs_shape,
            float(self._step_count) + float(np.sum(action)),
            dtype=np.float32,
        )
        reward = float(self._step_count)
        if self._new_gym_api:
            return obs, reward, False, False, {"step": self._step_count}
        return obs, reward, False, {"step": self._step_count}

    def seed(self, seed=None):
        self._seed = 0 if seed is None else int(seed)
        return [self._seed]

    def toggle_log(self, log):
        self._log_enabled = bool(log)

    def close(self):
        self.closed = True


class _FixedSizeSampler:
    def __init__(self, samples):
        self._iter = iter(samples)

    def sample(self):
        return next(self._iter)

    def reset(self):
        pass


def _spawn_worker_write(sh_arr, value):
    arr = np.full(sh_arr.shape, value, dtype=sh_arr.dtype)
    sh_arr.save(arr)


def test_sharray_cached_views_dtypes_and_spawn_ipc():
    # Cached view identity and safe dtype casting
    sh = ShArray(np.float32, (8, 4))
    src_f64 = np.arange(32, dtype=np.float64).reshape(8, 4)
    sh.save(src_f64)
    v1 = sh.get()
    v2 = sh.get()
    assert v1 is v2
    assert v1.dtype == np.float32
    assert v1.shape == (8, 4)
    np.testing.assert_allclose(v1, src_f64.astype(np.float32))

    # Non-contiguous Fortran-order source array
    src_f_order = np.asfortranarray(src_f64)
    sh.save(src_f_order)
    np.testing.assert_allclose(sh.get(), src_f_order.astype(np.float32))

    # Bool dtype (no removed np.bool) and 0-D scalar shape
    sh_bool = ShArray(np.bool_, (4,))
    sh_bool.save(np.array([True, False, True, False]))
    np.testing.assert_array_equal(sh_bool.get(), [True, False, True, False])

    sh_scalar = ShArray(np.float64, ())
    sh_scalar.save(np.array(3.5, dtype=np.float64))
    assert float(sh_scalar.get()) == 3.5

    # Unsupported dtype / wrong type rejected
    with pytest.raises(TypeError):
        ShArray(np.complex128, (2,))
    with pytest.raises(TypeError):
        sh.save([[1.0]])

    # Cross-process shared memory works under spawn start method
    ctx = mp.get_context("spawn")
    sh_ipc = ShArray(np.float32, (4, 3), ctx=ctx)
    proc = ctx.Process(target=_spawn_worker_write, args=(sh_ipc, 7.25))
    proc.start()
    proc.join(timeout=15.0)
    assert proc.exitcode == 0
    np.testing.assert_allclose(sh_ipc.get(), np.full((4, 3), 7.25, dtype=np.float32))
    proc.close()


def test_setup_encode_decode_dict_tuple_and_copy_isolation():
    space = gym.spaces.Dict(
        OrderedDict(
            [
                (
                    "x",
                    gym.spaces.Box(low=0.0, high=1.0, shape=(4, 2), dtype=np.float32),
                ),
                (
                    "nested",
                    gym.spaces.Tuple(
                        (
                            gym.spaces.Box(low=-1, high=1, shape=(3,), dtype=np.int64),
                            gym.spaces.Box(
                                low=0, high=1, shape=(2, 2), dtype=np.float64
                            ),
                        )
                    ),
                ),
            ]
        )
    )
    bufs = _setup_buf(space)
    sample = {
        "x": np.full((4, 2), 0.5, dtype=np.float32),
        "nested": (
            np.array([1, 2, 3], dtype=np.int64),
            np.full((2, 2), 0.25, dtype=np.float64),
        ),
    }
    _encode_obs(sample, bufs)
    decoded = _decode_obs(bufs)
    np.testing.assert_allclose(decoded["x"], sample["x"])
    np.testing.assert_array_equal(decoded["nested"][0], sample["nested"][0])
    np.testing.assert_allclose(decoded["nested"][1], sample["nested"][1])

    # _copy_obs must isolate sample_obs from subsequent shared-memory writes
    copied = _copy_obs(decoded)
    _encode_obs(
        {
            "x": np.full((4, 2), 9.0, dtype=np.float32),
            "nested": (
                np.array([9, 9, 9], dtype=np.int64),
                np.full((2, 2), 9.0, dtype=np.float64),
            ),
        },
        bufs,
    )
    np.testing.assert_allclose(copied["x"], 0.5)
    np.testing.assert_array_equal(copied["nested"][0], [1, 2, 3])


@pytest.mark.parametrize("env_cls", [SubprocVectorEnv, ShmemVectorEnv])
def test_vecenv_sync_async_stop_id_and_np_seed(env_cls):
    sampler = _FixedSizeSampler([1.0, 2.0, 3.0, 4.0])
    envs = env_cls(
        [lambda: _DummyOrderEnv(obs_shape=(8, 4)) for _ in range(4)],
        sampler=sampler,
    )
    try:
        # NumPy integer seed must work cleanly
        seeds = envs.seed(np.int64(10))
        assert seeds == [[10], [11], [12], [13]]

        obs, stop_id = envs.reset()
        assert stop_id == []
        assert obs.shape == (4, 8, 4)
        np.testing.assert_allclose(obs[0], 1.0)
        np.testing.assert_allclose(obs[3], 4.0)

        actions = np.ones((4, 4), dtype=np.float32) * 0.5
        b_obs, b_rew, b_done, b_info = envs.step(actions)
        assert b_obs.shape == (4, 8, 4)
        np.testing.assert_allclose(b_rew, [1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(b_done, [False, False, False, False])
        assert [d["env_id"] for d in b_info] == [0, 1, 2, 3]

        # Partial reset with stop_id must reuse isolated sample_obs
        envs.sampler = _FixedSizeSampler([None, 10.0, None, 20.0])
        obs2, stop2 = envs.reset([0, 1, 2, 3])
        assert stop2 == [0, 2]
        np.testing.assert_allclose(obs2[1], 10.0)
        np.testing.assert_allclose(obs2[3], 20.0)
        # Step only active workers [1, 3]; stop_id sample_obs must not be corrupted
        _, rew_sub, _, info_sub = envs.step(
            np.zeros((2, 4), dtype=np.float32), id=[1, 3]
        )
        np.testing.assert_allclose(rew_sub, [1.0, 1.0])
        assert [d["env_id"] for d in info_sub] == [1, 3]
        np.testing.assert_allclose(envs.sample_obs, 1.0)

        # toggle_log must succeed cleanly across workers
        envs.toggle_log(True)
    finally:
        envs.close()

    with pytest.raises(AssertionError):
        envs.step(np.zeros((4, 4), dtype=np.float32))


def test_vecenv_async_mode_gymnasium_api_and_timeout_zero():
    # Async mode with wait_num < env_num + Gymnasium 5-tuple step / 2-tuple reset
    sampler = _FixedSizeSampler(list(range(1, 9)))
    envs = ShmemVectorEnv(
        [
            lambda idx=i: _DummyOrderEnv(
                obs_shape=(4, 2), step_delay=0.005 * idx, new_gym_api=True
            )
            for i in range(4)
        ],
        sampler=sampler,
        testing=True,
        wait_num=2,
        timeout=2.0,
    )
    try:
        obs, stop_id = envs.reset()
        assert stop_id == []
        assert obs.shape == (4, 4, 2)

        _, rew, done, info = envs.step(np.zeros((4, 4), dtype=np.float32))
        assert len(rew) >= 2
        assert all(not d for d in done)

        # Wait for remaining workers
        if len(rew) < 4:
            _, rew2, _, _ = envs.step(None)
            assert len(rew) + len(rew2) == 4
        assert len(envs.ready_id) == 4
        assert len(envs.waiting_id) == 0
    finally:
        envs.close()

    # SubprocEnvWorker.wait with timeout=0.0 must return immediately (not hang forever)
    w_slow = SubprocEnvWorker(lambda: _DummyOrderEnv(step_delay=0.2), share_memory=True)
    try:
        w_slow.send_action(np.zeros(4, dtype=np.float32))
        t0 = time.monotonic()
        ready = SubprocEnvWorker.wait([w_slow], wait_num=1, timeout=0.0)
        elapsed = time.monotonic() - t0
        assert ready == []
        assert elapsed < 0.1
        # Wait with sufficient timeout collects the result cleanly
        ready2 = SubprocEnvWorker.wait([w_slow], wait_num=1, timeout=2.0)
        assert ready2 == [w_slow]
        w_slow.get_result()
    finally:
        w_slow.close()


def test_worker_cleanup_on_invalid_init():
    # wait_num out of range must not spawn or leak worker subprocesses
    with pytest.raises(AssertionError):
        ShmemVectorEnv(
            [lambda: _DummyOrderEnv() for _ in range(2)],
            wait_num=5,
        )


def test_wait_zero_timeout_polls_once_and_returns_all_ready():
    workers = [
        SubprocEnvWorker(lambda: _DummyOrderEnv(), share_memory=False) for _ in range(3)
    ]
    try:
        # None ready yet -> timeout=0.0 returns [] immediately
        assert SubprocEnvWorker.wait(workers, wait_num=1, timeout=0.0) == []

        # Make workers 0 and 1 ready before calling wait(timeout=0.0) with wait_num=1
        for w in workers[:2]:
            w.reset(0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if workers[0].parent_remote.poll(0) and workers[1].parent_remote.poll(0):
                break
            time.sleep(0.005)

        ready = SubprocEnvWorker.wait(workers, wait_num=1, timeout=0.0)
        assert len(ready) == 2
        assert set(ready) == {workers[0], workers[1]}
        for w in ready:
            w.get_reset_result()
    finally:
        for w in workers:
            w.close()


def test_seed_short_list_does_not_deadlock():
    envs = SubprocVectorEnv([lambda: _DummyOrderEnv() for _ in range(4)])
    try:
        t0 = time.monotonic()
        res = envs.seed([10, 20])
        assert time.monotonic() - t0 < 2.0
        assert res == [[10], [20]]
    finally:
        envs.close()


def test_init_closes_spawned_workers_on_midway_failure():
    from meta.env_execution_optimizing.order_execution_qlib.trade.vecenv import (
        BaseVectorEnv,
        EnvWorker,
    )

    created = []

    class _TrackedWorker(EnvWorker):
        def __init__(self, env_fn):
            super().__init__(env_fn)
            self.closed_called = 0
            created.append(self)

        def close_env(self):
            self.closed_called += 1

    call_idx = {"n": 0}

    def _flaky_worker_fn(fn):
        call_idx["n"] += 1
        if call_idx["n"] == 3:
            raise RuntimeError("boom on 3rd worker")
        return _TrackedWorker(fn)

    with pytest.raises(RuntimeError, match="boom on 3rd worker"):
        BaseVectorEnv([lambda: _DummyOrderEnv() for _ in range(3)], _flaky_worker_fn)

    assert len(created) == 2
    assert all(w.closed_called == 1 and w.is_closed for w in created)


def test_worker_tuple_obs_space_reset_and_single_close():
    close_counts_subproc = mp.Array("i", 2, lock=False)
    close_counts_shmem = mp.Array("i", 2, lock=False)

    class _TupleObsEnv(gym.Env):
        def __init__(self, idx, counter_arr, new_api=True):
            self.idx = idx
            self._counter_arr = counter_arr
            self.new_api = new_api
            self.observation_space = gym.spaces.Tuple(
                (
                    gym.spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
                    gym.spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32),
                )
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def reset(self, sample=None):
            obs = (
                np.array([1.0, 2.0], dtype=np.float32),
                np.array([3.0, 4.0, 5.0], dtype=np.float32),
            )
            if self.new_api:
                return obs, {"info": 1}
            return obs

        def step(self, action):
            obs = (
                np.array([2.0, 3.0], dtype=np.float32),
                np.array([4.0, 5.0, 6.0], dtype=np.float32),
            )
            if self.new_api:
                return obs, 1.0, False, False, {}
            return obs, 1.0, False, {}

        def close(self):
            self._counter_arr[self.idx] += 1

    class _DummySampler:
        def sample(self):
            return 0

        def reset(self):
            pass

    # 1) ShmemVectorEnv with Gym 0.26+ Tuple observation space
    shmem = ShmemVectorEnv(
        [
            lambda: _TupleObsEnv(0, close_counts_shmem, new_api=True),
            lambda: _TupleObsEnv(1, close_counts_shmem, new_api=True),
        ],
        sampler=_DummySampler(),
    )
    try:
        obs_batch, _ = shmem.reset()
        assert isinstance(obs_batch, tuple) and len(obs_batch) == 2
        np.testing.assert_allclose(obs_batch[0], [[1.0, 2.0], [1.0, 2.0]])
        np.testing.assert_allclose(obs_batch[1], [[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]])
        next_obs, rew, done, _ = shmem.step(np.zeros((2, 1), dtype=np.float32))
        assert isinstance(next_obs, tuple) and len(next_obs) == 2
        np.testing.assert_allclose(next_obs[0], [[2.0, 3.0], [2.0, 3.0]])
        np.testing.assert_allclose(next_obs[1], [[4.0, 5.0, 6.0], [4.0, 5.0, 6.0]])
    finally:
        shmem.close()

    # ShmemVectorEnv: 1 close for parent dummy space probe + 1 single close in child worker (not 3)
    assert list(close_counts_shmem[:]) == [2, 2]

    # 2) SubprocVectorEnv with Gym 0.26+ Tuple observation space closes worker env exactly once
    subproc_tuple = SubprocVectorEnv(
        [
            lambda: _TupleObsEnv(0, close_counts_subproc, new_api=True),
            lambda: _TupleObsEnv(1, close_counts_subproc, new_api=True),
        ],
        sampler=_DummySampler(),
    )
    try:
        obs_batch, _ = subproc_tuple.reset()
        assert isinstance(obs_batch, tuple) and len(obs_batch) == 2
        np.testing.assert_allclose(obs_batch[0], [[1.0, 2.0], [1.0, 2.0]])
        np.testing.assert_allclose(obs_batch[1], [[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]])
    finally:
        subproc_tuple.close()

    assert list(close_counts_subproc[:]) == [1, 1]

    # 3) SubprocVectorEnv with old-Gym Tuple((Box, Dict)) must NOT unwrap (arr, dict)
    class _TupleBoxDictEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Tuple(
                (
                    gym.spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
                    gym.spaces.Dict(
                        {"a": gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)}
                    ),
                )
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def reset(self, sample=None):
            return (
                np.array([1.0, 2.0], dtype=np.float32),
                {"a": np.array([3.0], dtype=np.float32)},
            )

        def step(self, action):
            return (
                (
                    np.array([1.0, 2.0], dtype=np.float32),
                    {"a": np.array([3.0], dtype=np.float32)},
                ),
                0.0,
                False,
                {},
            )

    subproc = SubprocVectorEnv([lambda: _TupleBoxDictEnv()], sampler=_DummySampler())
    try:
        obs_batch, _ = subproc.reset()
        assert isinstance(obs_batch, tuple) and len(obs_batch) == 2
        np.testing.assert_allclose(obs_batch[0], [[1.0, 2.0]])
        np.testing.assert_allclose(obs_batch[1]["a"], [[3.0]])
    finally:
        subproc.close()
