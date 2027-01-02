import copy
import ctypes
import time
from collections import OrderedDict
from multiprocessing import Pipe
from multiprocessing import connection
from multiprocessing import get_context
from multiprocessing.context import Process
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import gym
import numpy as np

try:
    from tianshou.env.utils import CloudpickleWrapper
    from tianshou.env.worker import EnvWorker
except ImportError:

    class CloudpickleWrapper:  # type: ignore[no-redef]
        """Minimal fallback wrapper when tianshou is not installed."""

        def __init__(self, data: Any) -> None:
            self.data = data

    class EnvWorker:  # type: ignore[no-redef]
        """Minimal fallback worker base when tianshou is not installed."""

        def __init__(self, env_fn: Callable[[], gym.Env]) -> None:
            self.env_fn = env_fn
            self.is_closed = False

        def close(self) -> None:
            if not self.is_closed:
                self.is_closed = True
                self.close_env()

        def close_env(self) -> None:
            raise NotImplementedError

        def __del__(self) -> None:
            if hasattr(self, "is_closed") and not self.is_closed:
                self.close()


_NP_TO_CT = {
    np.bool_: ctypes.c_bool,
    np.uint8: ctypes.c_uint8,
    np.uint16: ctypes.c_uint16,
    np.uint32: ctypes.c_uint32,
    np.uint64: ctypes.c_uint64,
    np.int8: ctypes.c_int8,
    np.int16: ctypes.c_int16,
    np.int32: ctypes.c_int32,
    np.int64: ctypes.c_int64,
    np.float32: ctypes.c_float,
    np.float64: ctypes.c_double,
}


class ShArray:
    """Zero-reallocation wrapper around multiprocessing.Array with a cached NumPy view."""

    def __init__(self, dtype: Any, shape: Tuple[int, ...], ctx: Any = None) -> None:
        np_dtype = np.dtype(dtype)
        if np_dtype.type not in _NP_TO_CT:
            raise TypeError(f"Unsupported dtype for ShArray: {np_dtype}")
        self.shape = tuple(shape)
        self.dtype = np_dtype.type
        mp_ctx = ctx if ctx is not None else get_context()
        self.arr = mp_ctx.Array(_NP_TO_CT[self.dtype], int(np.prod(self.shape)))
        self._bind_view()

    def _bind_view(self) -> None:
        raw_view = memoryview(self.arr.get_obj()).cast("B")
        self._np_view = np.frombuffer(raw_view, dtype=self.dtype).reshape(self.shape)

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "arr": self.arr,
            "dtype": self.dtype,
            "shape": self.shape,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.arr = state["arr"]
        self.dtype = state["dtype"]
        self.shape = state["shape"]
        self._bind_view()

    def save(self, ndarray: np.ndarray) -> None:
        """Copy ndarray into the shared memory buffer."""
        if not isinstance(ndarray, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(ndarray).__name__}")
        np.copyto(self._np_view, ndarray)

    def get(self) -> np.ndarray:
        """Return the cached NumPy view backed by shared memory."""
        return self._np_view


def _setup_buf(space: gym.Space) -> Union[dict, tuple, ShArray]:
    """Allocate shared-memory observation buffers matching a Gym/Gymnasium space."""
    if isinstance(space, gym.spaces.Dict):
        assert isinstance(space.spaces, (OrderedDict, dict))
        return {k: _setup_buf(v) for k, v in space.spaces.items()}
    elif isinstance(space, gym.spaces.Tuple):
        assert isinstance(space.spaces, tuple)
        return tuple(_setup_buf(t) for t in space.spaces)
    else:
        return ShArray(space.dtype, space.shape)


def _encode_obs(
    obs: Union[dict, tuple, np.ndarray],
    buffer: Union[dict, tuple, ShArray],
) -> None:
    """Write an observation into its preallocated shared-memory buffer tree."""
    if isinstance(buffer, ShArray) and isinstance(obs, np.ndarray):
        buffer.save(obs)
    elif isinstance(buffer, tuple) and isinstance(obs, tuple):
        for o, b in zip(obs, buffer):
            _encode_obs(o, b)
    elif isinstance(buffer, dict) and isinstance(obs, dict):
        for k, v in obs.items():
            _encode_obs(v, buffer[k])
    else:
        raise TypeError(
            f"Incompatible observation type {type(obs).__name__} "
            f"for buffer type {type(buffer).__name__}"
        )


def _decode_obs(
    buffer: Union[dict, tuple, ShArray],
) -> Union[dict, tuple, np.ndarray]:
    """Decode a preallocated shared-memory buffer tree into NumPy view(s)."""
    if isinstance(buffer, ShArray):
        return buffer.get()
    elif isinstance(buffer, tuple):
        return tuple(_decode_obs(b) for b in buffer)
    elif isinstance(buffer, dict):
        return {k: _decode_obs(v) for k, v in buffer.items()}
    else:
        raise NotImplementedError(
            f"Unsupported shared buffer type: {type(buffer).__name__}"
        )


def _copy_obs(obs: Any) -> Any:
    """Create an isolated copy of an observation tree (NumPy, dict, or tuple)."""
    if isinstance(obs, np.ndarray):
        return obs.copy()
    if isinstance(obs, dict):
        return {k: _copy_obs(v) for k, v in obs.items()}
    if isinstance(obs, tuple):
        return tuple(_copy_obs(v) for v in obs)
    return copy.deepcopy(obs)


def _stack_obs(obs_list: List[Any]) -> Any:
    """Stack a list of observations, supporting Box arrays as well as Tuple/Dict spaces."""
    if not obs_list:
        return np.stack(obs_list)
    first = obs_list[0]
    if isinstance(first, np.ndarray):
        return np.stack(obs_list)
    if isinstance(first, tuple):
        return tuple(_stack_obs([o[i] for o in obs_list]) for i in range(len(first)))
    if isinstance(first, dict):
        return {k: _stack_obs([o[k] for o in obs_list]) for k in first}
    return np.stack(obs_list)


def _worker(
    parent: connection.Connection,
    p: connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
    obs_bufs: Optional[Union[dict, tuple, ShArray]] = None,
) -> None:
    """Subprocess event loop executing environment commands over a duplex pipe."""
    parent.close()
    env = env_fn_wrapper.data()
    obs_space = getattr(env, "observation_space", None)
    is_tuple_space = isinstance(obs_space, gym.spaces.Tuple)
    env_closed = False
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                break
            if cmd == "step":
                step_out = env.step(data)
                if len(step_out) == 5:
                    obs, reward, terminated, truncated, info = step_out
                    done = bool(terminated or truncated)
                else:
                    obs, reward, done, info = step_out
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                p.send((obs, reward, done, info))
            elif cmd == "reset":
                reset_out = env.reset(data)
                if (
                    isinstance(reset_out, tuple)
                    and len(reset_out) == 2
                    and isinstance(reset_out[1], dict)
                ):
                    if not is_tuple_space or (
                        isinstance(reset_out[0], tuple)
                        and (
                            len(obs_space.spaces) != 2
                            or not isinstance(obs_space.spaces[1], gym.spaces.Dict)
                        )
                    ):
                        obs = reset_out[0]
                    else:
                        obs = reset_out
                else:
                    obs = reset_out
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                p.send(obs)
            elif cmd == "close":
                env_closed = True
                p.send(env.close())
                break
            elif cmd == "render":
                p.send(env.render(**data) if hasattr(env, "render") else None)
            elif cmd == "seed":
                p.send(env.seed(data) if hasattr(env, "seed") else None)
            elif cmd == "getattr":
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == "toggle_log":
                if hasattr(env, "toggle_log"):
                    env.toggle_log(data)
            else:
                raise NotImplementedError(f"Unknown worker command: {cmd!r}")
    except KeyboardInterrupt:
        pass
    finally:
        if not env_closed:
            try:
                env.close()
            except Exception:
                pass
        p.close()


class SubprocEnvWorker(EnvWorker):
    """Subprocess worker used in SubprocVectorEnv and ShmemVectorEnv."""

    def __init__(
        self, env_fn: Callable[[], gym.Env], share_memory: bool = False
    ) -> None:
        super().__init__(env_fn)
        self.parent_remote, self.child_remote = Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            dummy = env_fn()
            try:
                obs_space = dummy.observation_space
            finally:
                dummy.close()
                del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
        )
        self.process = Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()

    def __getattr__(self, key: str) -> Any:
        self.parent_remote.send(["getattr", key])
        return self.parent_remote.recv()

    def _decode_obs(self) -> Union[dict, tuple, np.ndarray]:
        return _decode_obs(self.buffer)

    def reset(self, sample: Any) -> None:
        self.parent_remote.send(["reset", sample])

    def get_reset_result(self) -> Any:
        obs = self.parent_remote.recv()
        if self.share_memory:
            obs = _decode_obs(self.buffer)
        return obs

    @staticmethod
    def wait(
        workers: List["SubprocEnvWorker"],
        wait_num: int,
        timeout: Optional[float] = None,
    ) -> List["SubprocEnvWorker"]:
        """Wait until at least `wait_num` workers have results ready (O(W))."""
        n_workers = len(workers)
        if n_workers == 0 or wait_num <= 0:
            return []

        conn_to_worker = {w.parent_remote: w for w in workers}
        remain_conns: Dict[connection.Connection, None] = {
            w.parent_remote: None for w in workers
        }
        ready_workers: List[SubprocEnvWorker] = []

        if timeout is not None:
            deadline = time.monotonic() + timeout
        else:
            deadline = None

        first_poll = True
        while remain_conns and len(ready_workers) < wait_num:
            wait_timeout: Optional[float] = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if first_poll:
                    wait_timeout = max(0.0, remaining)
                else:
                    if remaining <= 0.0:
                        break
                    wait_timeout = remaining
            first_poll = False
            new_ready = connection.wait(list(remain_conns), timeout=wait_timeout)
            if not new_ready:
                break
            for conn in new_ready:
                if conn in remain_conns:
                    del remain_conns[conn]
                    ready_workers.append(conn_to_worker[conn])
        return ready_workers

    def send_action(self, action: np.ndarray) -> None:
        self.parent_remote.send(["step", action])

    def toggle_log(self, log: Any) -> None:
        self.parent_remote.send(["toggle_log", log])

    def get_result(self) -> Tuple[Any, Any, Any, Any]:
        obs, rew, done, info = self.parent_remote.recv()
        if self.share_memory:
            obs = _decode_obs(self.buffer)
        return obs, rew, done, info

    def seed(self, seed: Optional[int] = None) -> Optional[List[int]]:
        self.parent_remote.send(["seed", seed])
        return self.parent_remote.recv()

    def render(self, **kwargs: Any) -> Any:
        self.parent_remote.send(["render", kwargs])
        return self.parent_remote.recv()

    def close_env(self) -> None:
        try:
            self.parent_remote.send(["close", None])
            self.parent_remote.recv()
            self.process.join(timeout=5.0)
        except (BrokenPipeError, EOFError, AttributeError):
            pass
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        try:
            self.parent_remote.close()
        except OSError:
            pass


class BaseVectorEnv(gym.Env):
    """Base class for vectorized environments wrapper.

    Usage:
    ::
        env_num = 8
        envs = DummyVectorEnv([lambda: gym.make(task) for _ in range(env_num)])
        assert len(envs) == env_num
    """

    _RESERVED_ENV_KEYS = frozenset(
        {
            "metadata",
            "reward_range",
            "spec",
            "action_space",
            "observation_space",
        }
    )

    def __init__(
        self,
        env_fns: List[Callable[[], gym.Env]],
        worker_fn: Callable[[Callable[[], gym.Env]], EnvWorker],
        sampler: Any = None,
        testing: Optional[bool] = False,
        wait_num: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.is_closed = True
        self.workers: List[EnvWorker] = []
        self._env_fns = env_fns
        env_num = len(env_fns)
        resolved_wait_num = wait_num or env_num
        assert (
            1 <= resolved_wait_num <= env_num
        ), f"wait_num should be in [1, {env_num}], but got {wait_num}"
        assert (
            timeout is None or timeout > 0
        ), f"timeout is {timeout}, it should be positive if provided!"

        self.env_num = env_num
        self.wait_num = resolved_wait_num
        self.timeout = timeout
        self.is_async = (
            self.wait_num != len(env_fns) or timeout is not None or bool(testing)
        )
        self.waiting_conn: List[EnvWorker] = []
        self.waiting_id: List[int] = []
        self.ready_id = list(range(self.env_num))
        self._waiting_id_set: set = set()
        self._ready_id_set: set = set(self.ready_id)
        self.sampler = sampler
        self.sample_obs = None

        try:
            for fn in env_fns:
                self.workers.append(worker_fn(fn))
            self.worker_class = type(self.workers[0])
            assert issubclass(self.worker_class, EnvWorker)
            assert all(isinstance(w, self.worker_class) for w in self.workers)
        except BaseException:
            for w in self.workers:
                try:
                    w.close()
                except Exception:
                    pass
            raise
        self.is_closed = False

    def _assert_is_not_closed(self) -> None:
        assert (
            not self.is_closed
        ), f"Methods of {self.__class__.__name__} cannot be called after close."

    def __len__(self) -> int:
        """Return len(self), which is the number of environments."""
        return self.env_num

    def __getattribute__(self, key: str) -> Any:
        """Switch the attribute getter depending on the key."""
        if key in BaseVectorEnv._RESERVED_ENV_KEYS:
            return self.__getattr__(key)
        return super().__getattribute__(key)

    def __getattr__(self, key: str) -> List[Any]:
        """Fetch a list of env attributes from each wrapped environment."""
        return [getattr(worker, key) for worker in self.workers]

    def _wrap_id(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> Union[List[int], np.ndarray]:
        if id is None:
            return list(range(self.env_num))
        elif np.isscalar(id):
            return [id]
        return id

    def _assert_id(self, id: Union[List[int], np.ndarray]) -> None:
        for i in id:
            assert (
                i not in self._waiting_id_set
            ), f"Cannot interact with environment {i} which is stepping now."
            assert (
                i in self._ready_id_set
            ), f"Can only interact with ready environments {self.ready_id}."

    def reset(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> Tuple[Any, List[int]]:
        """Reset specified environments and return stacked initial observations."""
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        obs: List[Any] = []
        stop_id: List[int] = []
        stop_id_set: set = set()
        for i in id:
            sample = self.sampler.sample()
            if sample is None:
                stop_id.append(i)
                stop_id_set.add(i)
            else:
                self.workers[i].reset(sample)
        for i in id:
            if i in stop_id_set:
                obs.append(self.sample_obs)
            else:
                this_obs = self.workers[i].get_reset_result()
                if self.sample_obs is None:
                    self.sample_obs = _copy_obs(this_obs)
                    for j in range(len(obs)):
                        if obs[j] is None:
                            obs[j] = self.sample_obs
                obs.append(this_obs)

        if len(obs) > 0:
            obs = _stack_obs(obs)

        return obs, stop_id

    def toggle_log(self, log: Any) -> None:
        for worker in self.workers:
            worker.toggle_log(log)

    def reset_sampler(self) -> None:
        self.sampler.reset()

    def step(
        self,
        action: np.ndarray,
        id: Optional[Union[int, List[int], np.ndarray]] = None,
    ) -> List[Any]:
        """Run one timestep of some environments' dynamics."""
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if not self.is_async:
            assert len(action) == len(id)
            workers = self.workers
            for act, env_id in zip(action, id):
                workers[env_id].send_action(act)
            result = []
            for env_id in id:
                obs, rew, done, info = workers[env_id].get_result()
                info["env_id"] = env_id
                result.append((obs, rew, done, info))
        else:
            if action is not None:
                self._assert_id(id)
                assert len(action) == len(id)
                workers = self.workers
                for act, env_id in zip(action, id):
                    worker = workers[env_id]
                    worker.send_action(act)
                    self.waiting_conn.append(worker)
                    self.waiting_id.append(env_id)
                    self._waiting_id_set.add(env_id)
                    self._ready_id_set.discard(env_id)
                self.ready_id = [x for x in self.ready_id if x in self._ready_id_set]
            ready_workers: List[EnvWorker] = []
            while not ready_workers:
                ready_workers = self.worker_class.wait(
                    self.waiting_conn, self.wait_num, self.timeout
                )
            conn_to_pos = {worker: idx for idx, worker in enumerate(self.waiting_conn)}
            # Pop finished workers in descending index order to preserve indices
            ready_pairs = [
                (worker, conn_to_pos[worker], self.waiting_id[conn_to_pos[worker]])
                for worker in ready_workers
            ]
            for _, pos, env_id in sorted(ready_pairs, key=lambda x: x[1], reverse=True):
                self.waiting_conn.pop(pos)
                self.waiting_id.pop(pos)
                self._waiting_id_set.discard(env_id)
                self.ready_id.append(env_id)
                self._ready_id_set.add(env_id)
            result = []
            for worker, _, env_id in ready_pairs:
                obs, rew, done, info = worker.get_result()
                info["env_id"] = env_id
                result.append((obs, rew, done, info))
        if not result:
            return []
        if isinstance(result[0][0], np.ndarray):
            return list(map(np.stack, zip(*result)))
        obs_stacked = _stack_obs([r[0] for r in result])
        rew_stacked, done_stacked, info_stacked = map(
            np.stack, zip(*((r[1], r[2], r[3]) for r in result))
        )
        return [obs_stacked, rew_stacked, done_stacked, info_stacked]

    def seed(
        self, seed: Optional[Union[int, List[int]]] = None
    ) -> List[Optional[List[int]]]:
        """Set the seed for all environments in parallel."""
        self._assert_is_not_closed()
        seed_list: Union[List[None], List[int]]
        if seed is None:
            seed_list = [None] * self.env_num
        elif isinstance(seed, (int, np.integer)):
            base = int(seed)
            seed_list = [base + i for i in range(self.env_num)]
        else:
            seed_list = seed
        if all(hasattr(w, "parent_remote") for w in self.workers):
            sent_workers: List[SubprocEnvWorker] = []
            for w, s in zip(self.workers, seed_list):
                w.parent_remote.send(["seed", s])
                sent_workers.append(w)
            return [w.parent_remote.recv() for w in sent_workers]
        return [w.seed(s) for w, s in zip(self.workers, seed_list)]

    def render(self, **kwargs: Any) -> List[Any]:
        """Render all of the environments."""
        self._assert_is_not_closed()
        if self.is_async and len(self.waiting_id) > 0:
            raise RuntimeError(
                f"Environments {self.waiting_id} are still stepping, cannot "
                "render them now."
            )
        return [w.render(**kwargs) for w in self.workers]

    def close(self) -> None:
        """Close all of the environments."""
        self._assert_is_not_closed()
        self.is_closed = True
        for w in self.workers:
            w.close()

    def __del__(self) -> None:
        """Redirect to self.close()."""
        if hasattr(self, "is_closed") and not self.is_closed:
            self.close()


class SubprocVectorEnv(BaseVectorEnv):
    """Vectorized environment wrapper based on subprocess pipes."""

    def __init__(
        self,
        env_fns: List[Callable[[], gym.Env]],
        sampler: Any = None,
        testing: bool = False,
        wait_num: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> SubprocEnvWorker:
            return SubprocEnvWorker(fn, share_memory=False)

        super().__init__(
            env_fns,
            worker_fn,
            sampler,
            testing,
            wait_num=wait_num,
            timeout=timeout,
        )


class ShmemVectorEnv(BaseVectorEnv):
    """Optimized SubprocVectorEnv with shared buffers to exchange observations."""

    def __init__(
        self,
        env_fns: List[Callable[[], gym.Env]],
        sampler: Any = None,
        testing: bool = False,
        wait_num: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> SubprocEnvWorker:
            return SubprocEnvWorker(fn, share_memory=True)

        super().__init__(
            env_fns,
            worker_fn,
            sampler,
            testing,
            wait_num=wait_num,
            timeout=timeout,
        )
