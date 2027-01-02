from __future__ import annotations

import copy
import json
import math
import os
import random
from collections import deque
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import torch

try:
    import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

try:
    import tianshou as ts
    from tianshou.utils import MovAvg
    from tianshou.utils import tqdm_config

    _HAS_TIANSHOU = True
except ImportError:  # pragma: no cover - optional dependency
    ts = None
    _HAS_TIANSHOU = False

    class MovAvg:
        """O(1) amortized deque-backed moving-average fallback when ``tianshou`` is absent."""

        def __init__(self, size: int = 100) -> None:
            self.size = max(int(size), 1)
            self._buf: deque = deque(maxlen=self.size)
            self._sum: float = 0.0
            self._adds: int = 0

        def add(self, value: Any) -> None:
            if isinstance(value, (str, bytes)):
                vals = [float(value)]
            else:
                try:
                    vals = [float(v) for v in value]
                except TypeError:
                    vals = [float(value)]
            if not vals:
                return

            need_recompute = not math.isfinite(self._sum)
            evicted_vals: deque = deque()
            n_new = len(vals)
            overflow = len(self._buf) + n_new - self.size
            if overflow > 0:
                for _ in range(min(overflow, len(self._buf))):
                    ev = self._buf.popleft()
                    evicted_vals.append(ev)
                    if not math.isfinite(ev):
                        need_recompute = True
            for v in vals:
                if not math.isfinite(v):
                    need_recompute = True
                self._buf.append(v)

            self._adds += n_new
            if need_recompute or self._adds >= self.size:
                self._sum = math.fsum(self._buf)
                self._adds = 0
                return

            for ev in evicted_vals:
                if abs(ev) > 1e8 * max(abs(self._sum - ev), abs(vals[-1]), 1.0):
                    self._sum = math.fsum(self._buf)
                    self._adds = 0
                    return
            if evicted_vals:
                for ev in evicted_vals:
                    self._sum -= ev
            for v in vals:
                self._sum += v

        def get(self) -> float:
            return self._sum / len(self._buf) if self._buf else 0.0

        def reset(self) -> None:
            self._buf.clear()
            self._sum = 0.0
            self._adds = 0

    tqdm_config: Dict[str, Any] = {}

try:
    from torch.utils.tensorboard import SummaryWriter

    _HAS_TENSORBOARD = True
except ImportError:  # pragma: no cover - optional dependency
    _HAS_TENSORBOARD = False

    class SummaryWriter:  # type: ignore[no-redef]
        """No-op SummaryWriter fallback when ``tensorboard`` is unavailable."""

        def __init__(self, log_dir: str = "") -> None:
            self.log_dir = log_dir

        def add_scalar(
            self, tag: str, scalar_value: float, global_step: int = 0
        ) -> None:
            pass

        def close(self) -> None:
            pass


def _merge_dicts_fallback(d1: Dict[str, Any], d2: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge ``d2`` into a copy of ``d1`` without mutating either input."""
    merged = copy.deepcopy(d1)
    for k, v in d2.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _merge_dicts_fallback(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


class _NullTqdm:
    """Minimal tqdm context-manager fallback when ``tqdm`` is unavailable."""

    def __init__(self, total: int = 0, desc: str = "", **kwargs: Any) -> None:
        self.total = total
        self.desc = desc
        self.n = 0

    def __enter__(self) -> "_NullTqdm":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def update(self, n: int = 1) -> None:
        self.n += n


agent: Any = None
env_mod: Any = None
logger: Any = None
network: Any = None
policy: Any = None
sampler: Any = None
Collector: Any = None
ShmemVectorEnv: Any = None
SubprocVectorEnv: Any = None
merge_dicts = _merge_dicts_fallback

if _HAS_TIANSHOU:
    try:
        if __package__:
            from . import agent as _agent
            from . import env as _env_mod
            from . import logger as _logger
            from . import network as _network
            from . import policy as _policy
            from . import sampler as _sampler
            from .collector import Collector as _Collector
            from .util import merge_dicts as _merge_dicts
            from .vecenv import ShmemVectorEnv as _ShmemVectorEnv
            from .vecenv import SubprocVectorEnv as _SubprocVectorEnv
        else:  # pragma: no cover - script execution fallback
            import agent as _agent  # type: ignore[no-redef]
            import env as _env_mod  # type: ignore[no-redef]
            import logger as _logger  # type: ignore[no-redef]
            import network as _network  # type: ignore[no-redef]
            import policy as _policy  # type: ignore[no-redef]
            import sampler as _sampler  # type: ignore[no-redef]
            from collector import Collector as _Collector  # type: ignore[no-redef]
            from util import merge_dicts as _merge_dicts  # type: ignore[no-redef]
            from vecenv import ShmemVectorEnv as _ShmemVectorEnv  # type: ignore[no-redef]
            from vecenv import SubprocVectorEnv as _SubprocVectorEnv  # type: ignore[no-redef]

        agent = _agent
        env_mod = _env_mod
        logger = _logger
        network = _network
        policy = _policy
        sampler = _sampler
        Collector = _Collector
        ShmemVectorEnv = _ShmemVectorEnv
        SubprocVectorEnv = _SubprocVectorEnv
        merge_dicts = _merge_dicts
    except ImportError:
        pass


def _atomic_torch_save(obj: Any, path: str) -> None:
    """Atomically persist a PyTorch checkpoint via temp file + os.replace."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_json_dump(payload: Any, path: str) -> None:
    """Atomically write formatted JSON via temp file + os.replace."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True, indent=4)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _load_policy(path: str, device: torch.device) -> Any:
    """Load a serialized policy module across PyTorch <2.6 and >=2.6."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _clone_state_dict(policy_obj: Any) -> Dict[str, Any]:
    """Return an isolated CPU clone of ``policy.state_dict()`` immune to optimizer updates."""
    raw = policy_obj.state_dict()
    cloned: Dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor):
            cloned[k] = v.detach().cpu().clone()
        else:
            cloned[k] = v
    return cloned


def get_best_gpu(force: Optional[int] = None, verbose: bool = True) -> int:
    if force is not None:
        return int(force)
    free_memories: List[int] = []
    try:
        with os.popen(
            "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits"
        ) as s:
            for raw_line in s.read().splitlines():
                token = raw_line.strip()
                if not token:
                    continue
                try:
                    free_memories.append(int(float(token)))
                except ValueError:
                    # Preserve CUDA device index if an individual GPU reports [N/A]
                    free_memories.append(-1)
    except OSError:
        return 0
    if not free_memories:
        return 0
    best = max(range(len(free_memories)), key=free_memories.__getitem__)
    if free_memories[best] < 0:
        return 0
    if verbose:
        print("the best GPU is ", best, " with free memories of ", free_memories[best])
    return best


def setup_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True


class BaseExecutor(object):
    def __init__(
        self,
        log_dir,
        resources,
        env_conf,
        optim=None,
        policy_conf=None,
        network_conf=None,
        policy_path=None,
        seed=None,
    ):
        """A base class for executor

        :param log_dir: The directory to write all the logs.
        :type log_dir: string
        :param resources: A dict which describes available computational resources.
        :type resources: dict
        :param env_conf: Configurations for the envionments.
        :type env_conf: dict
        :param optim: Optimization configuration, defaults to None
        :type optim: dict, optional
        :param policy_conf: Configurations for the RL algorithm, defaults to None
        :type policy_conf: dict, optional
        :param network_conf: Configurations for policy network_conf, defaults to None
        :type network_conf: dict, optional
        :param policy_path: If is not None, would load the policy from this path, defaults to None
        :type policy_path: string, optional
        :param seed: Random seed, defaults to None
        :type seed: int, optional
        """
        self.log_dir = log_dir
        if log_dir:
            print(self.log_dir)
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)

        resolved_resources = dict(resources)
        device_str = resolved_resources["device"]
        if device_str == "cuda":
            device_str = "cuda:" + str(get_best_gpu())
            resolved_resources["device"] = device_str
        self.device = torch.device(device_str)
        if seed is not None:
            setup_seed(seed)

        assert (
            policy_path is not None or policy_conf is not None
        ), "Policy must be defined"
        if policy_path:
            self.policy = _load_policy(policy_path, self.device)
            actor = getattr(self.policy, "actor", None)
            extractor = getattr(actor, "extractor", None) if actor is not None else None
            if extractor is not None and hasattr(extractor, "device"):
                extractor.device = self.device
        elif agent is not None and hasattr(agent, policy_conf["name"]):
            merged_cfg = merge_dicts(policy_conf.get("config", {}), resolved_resources)
            self.policy = getattr(agent, policy_conf["name"])(merged_cfg)
        else:
            assert network_conf is not None
            net_kwargs = network_conf.get("config", {})
            if "extractor" in network_conf:
                ext_cfg = network_conf["extractor"]
                ext_kwargs = ext_cfg.get("config", net_kwargs)
                ext_cls = getattr(network, ext_cfg["name"] + "_Extractor")
                net = ext_cls(device=self.device, **ext_kwargs)
            else:
                net = getattr(network, network_conf["name"] + "_Extractor")(
                    device=self.device, **net_kwargs
                )
            net.to(self.device)
            actor = getattr(network, network_conf["name"] + "_Actor")(
                extractor=net, device=self.device, **net_kwargs
            )
            actor.to(self.device)
            critic = getattr(network, network_conf["name"] + "_Critic")(
                extractor=net, device=self.device, **net_kwargs
            )
            critic.to(self.device)
            lr = optim["lr"] if optim and "lr" in optim else 1e-3
            weight_decay = optim.get("weight_decay", 0.0) if optim else 0.0
            self.optim = torch.optim.Adam(
                list(actor.parameters()) + list(critic.parameters()),
                lr=lr,
                weight_decay=weight_decay,
            )
            self.dist = torch.distributions.Categorical
            policy_name = policy_conf["name"]
            policy_cfg = policy_conf.get("config", {})
            if _HAS_TIANSHOU and hasattr(ts.policy, policy_name):
                self.policy = getattr(ts.policy, policy_name)(
                    actor,
                    critic,
                    self.optim,
                    self.dist,
                    **policy_cfg,
                )
            else:
                self.policy = getattr(policy, policy_name)(
                    actor,
                    critic,
                    self.optim,
                    self.dist,
                    **policy_cfg,
                )
        self.writer = SummaryWriter(self.log_dir) if self.log_dir else SummaryWriter("")

    def train(
        self,
        max_epoch,
        step_per_epoch,
        repeat_per_collect,
        collect_per_step,
        batch_size,
        iteration=0,
        global_step=0,
        early_stopping=5,
        *args,
        **kargs,
    ):
        raise NotImplementedError

    def train_round(
        self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs
    ):
        raise NotImplementedError

    def eval(self, order_dir, save_res=False, logdir=None, *args, **kargs):
        raise NotImplementedError


class Executor(BaseExecutor):
    def __init__(
        self,
        log_dir,
        resources,
        env_conf,
        train_paths,
        valid_paths,
        test_paths,
        io_conf,
        optim=None,
        policy_conf=None,
        network_conf=None,
        policy_path=None,
        seed=None,
        share_memory=False,
        buffer_size=200000,
        q_learning=False,
        *args,
        **kargs,
    ):
        super().__init__(
            log_dir,
            resources,
            env_conf,
            optim,
            policy_conf,
            network_conf,
            policy_path,
            seed,
        )
        single_env = getattr(env_mod, env_conf["name"])
        merged_env_conf = merge_dicts(env_conf, train_paths)
        merged_env_conf["log"] = True
        num_cpus = int(resources["num_cpus"])
        print("CPU_COUNT:", num_cpus)
        env_fns = [
            (lambda cls=single_env, cfg=merged_env_conf: cls(cfg))
            for _ in range(num_cpus)
        ]
        if share_memory:
            self.env = ShmemVectorEnv(env_fns)
        else:
            self.env = SubprocVectorEnv(env_fns)
        self.test_collector = Collector(
            policy=self.policy,
            env=self.env,
            testing=True,
            reward_metric=np.sum,
        )
        replay_buf = (
            ts.data.ReplayBuffer(buffer_size)
            if _HAS_TIANSHOU
            else _FallbackReplayBuffer(buffer_size)
        )
        self.train_collector = Collector(
            self.policy,
            self.env,
            buffer=replay_buf,
            reward_metric=np.sum,
        )
        self.train_paths = train_paths
        self.test_paths = test_paths
        self.valid_paths = valid_paths
        train_sampler_conf = dict(train_paths)
        train_sampler_conf["features"] = merged_env_conf["features"]
        test_sampler_conf = dict(test_paths)
        test_sampler_conf["features"] = merged_env_conf["features"]
        self.train_sampler = getattr(sampler, io_conf["train_sampler"])(
            train_sampler_conf
        )
        self.test_sampler = getattr(sampler, io_conf["test_sampler"])(test_sampler_conf)
        self.train_logger = logger.InfoLogger()
        self.test_logger = getattr(logger, io_conf["test_logger"])

        self.q_learning = q_learning

        # Cached metric bindings to eliminate per-step string allocation & dict lookups
        self._train_metric_keys: Dict[str, str] = {}
        self._loss_mov_avgs: Dict[str, Any] = {}
        self._loss_metric_keys: Dict[str, str] = {}

    def _log_train_metrics(
        self, result: Dict[str, Any], losses: Dict[str, Any], global_step: int
    ) -> None:
        writer = self.writer
        res_key_map = self._train_metric_keys
        for k, v in result.items():
            tag = res_key_map.get(k)
            if tag is None:
                tag = "Train/" + k
                res_key_map[k] = tag
            writer.add_scalar(tag, v, global_step=global_step)

        loss_avgs = self._loss_mov_avgs
        loss_key_map = self._loss_metric_keys
        for k, v in losses.items():
            avg = loss_avgs.get(k)
            if avg is None:
                avg = MovAvg()
                loss_avgs[k] = avg
                loss_key_map[k] = "Train/" + k
            avg.add(v)
            writer.add_scalar(loss_key_map[k], avg.get(), global_step=global_step)

    def train(
        self,
        max_epoch,
        step_per_epoch,
        repeat_per_collect,
        collect_per_step,
        batch_size,
        iteration=0,
        global_step=0,
        early_stopping=5,
        train_step_min=0,
        log_valid=True,
        save_checkpoints=True,
        save_all_epochs=True,
        *args,
        **kargs,
    ):
        best_epoch, best_reward = -1, float("-inf")
        best_state: Optional[Dict[str, Any]] = None
        early_stop_round = 0
        result: Dict[str, Any] = {}
        pbar_cls = tqdm.tqdm if tqdm is not None else _NullTqdm
        self._loss_mov_avgs.clear()

        for epoch in range(1, 1 + max_epoch):
            with pbar_cls(
                total=step_per_epoch, desc=f"Epoch #{epoch}", **tqdm_config
            ) as t:
                while t.n < t.total:
                    result, losses = self.train_round(
                        repeat_per_collect,
                        collect_per_step,
                        batch_size,
                        iteration,
                    )
                    global_step += result["n/st"]
                    iteration += 1
                    self._log_train_metrics(result, losses, global_step)
                    t.update(1)
            result = self.eval(
                self.valid_paths["order_dir"],
                logdir=f"{self.log_dir}/valid/{iteration}/" if log_valid else None,
            )
            if result:
                for k, v in result.items():
                    self.writer.add_scalar("Valid/" + k, v, global_step=global_step)
            if best_epoch == -1 or best_reward < result["rew"]:
                best_reward = result["rew"]
                best_epoch = epoch
                best_state = _clone_state_dict(self.policy)
                early_stop_round = 0
                if save_checkpoints:
                    _atomic_torch_save(self.policy, f"{self.log_dir}/policy_best")
            elif global_step >= train_step_min:
                early_stop_round += 1
            if save_checkpoints and save_all_epochs:
                _atomic_torch_save(self.policy, f"{self.log_dir}/policy_{epoch}")
            print(
                f'Epoch #{epoch}: test_reward: {result["rew"]:.4f}, '
                f"best_reward: {best_reward:.4f} in #{best_epoch}"
            )
            if early_stop_round >= early_stopping:
                print("Early stopped")
                break

        print("Testing...")
        if best_state is not None:
            self.policy.load_state_dict(best_state)
        result = self.eval(
            self.test_paths["order_dir"],
            logdir=f"{self.log_dir}/test/",
            save_res=True,
        )
        for k, v in result.items():
            self.writer.add_scalar("Test/" + k, v, global_step=global_step)
        return result

    def train_round(
        self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs
    ):
        self.policy.train()
        self.env.toggle_log(False)
        self.env.sampler = self.train_sampler
        if not self.q_learning:
            self.train_collector.reset()
        result = self.train_collector.collect(
            n_episode=collect_per_step, log_fn=self.train_logger
        )
        summary = self.train_logger.summary()
        if summary:
            result = dict(result)
            result.update(summary)
        if not self.q_learning:
            losses = self.policy.update(
                0,
                self.train_collector.buffer,
                batch_size=batch_size,
                repeat=repeat_per_collect,
            )
        else:
            losses = self.policy.update(
                batch_size,
                self.train_collector.buffer,
            )
        return result, losses

    def eval(
        self, order_dir, save_res=False, logdir=None, verbose=True, *args, **kargs
    ):
        if verbose:
            print(f"start evaluating on {order_dir}")
        self.policy.eval()
        self.env.toggle_log(True)
        self.test_sampler.reset(order_dir)
        self.env.sampler = self.test_sampler
        self.test_collector.reset()
        if logdir is not None:
            if not os.path.exists(logdir):
                os.makedirs(logdir)
            eval_logger = self.test_logger(logdir, order_dir)
            eval_logger.reset()
        else:
            self.train_logger.reset()
            eval_logger = self.train_logger
        result = self.test_collector.collect(log_fn=eval_logger)
        summary = eval_logger.summary()
        if summary:
            merged = dict(result)
            merged.update(summary)
            result = merged
        if save_res:
            _atomic_json_dump(result, os.path.join(self.log_dir, "res.json"))
        if verbose:
            print(f"finish evaluating on {order_dir}")
        return result


class _FallbackReplayBuffer:
    """Minimal replay buffer fallback when optional ``tianshou`` is unavailable."""

    def __init__(self, size: int = 200000) -> None:
        self.maxsize = max(int(size), 1)
        self._storage: List[Any] = []

    def add(self, item: Any) -> None:
        if len(self._storage) >= self.maxsize:
            self._storage.pop(0)
        self._storage.append(item)

    def reset(self) -> None:
        self._storage.clear()

    def __len__(self) -> int:
        return len(self._storage)
