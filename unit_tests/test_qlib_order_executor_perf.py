from __future__ import annotations

import io
import json
import os
import random
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

import meta.env_execution_optimizing.order_execution_qlib.trade.executor as exec_mod
from meta.env_execution_optimizing.order_execution_qlib.trade.executor import (
    BaseExecutor,
    Executor,
    MovAvg,
    _clone_state_dict,
    get_best_gpu,
    setup_seed,
)


class _DummyPolicy(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.net = nn.Linear(dim, dim)
        self.update_calls = 0

    def update(self, *args, **kwargs):
        self.update_calls += 1
        with torch.no_grad():
            for p in self.parameters():
                p.add_(0.01)
        return {"loss/total": 1.0 / self.update_calls, "loss/actor": 0.5}


class _DummyExtractor(nn.Module):
    def __init__(self, device, hidden=8, **kwargs):
        super().__init__()
        self.device = device
        self.hidden = hidden
        self.extra = kwargs


class _DummyActor(nn.Module):
    def __init__(self, extractor, device, hidden=None, **kwargs):
        super().__init__()
        self.extractor = extractor
        in_dim = extractor.hidden if hidden is None else hidden
        self.head = nn.Linear(in_dim, 2)

    def forward(self, x):
        return self.head(x)


class _DummyCritic(nn.Module):
    def __init__(self, extractor, device, hidden=None, **kwargs):
        super().__init__()
        self.extractor = extractor
        in_dim = extractor.hidden if hidden is None else hidden
        self.head = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.head(x)


class _DummyCustomPolicy(nn.Module):
    def __init__(self, actor, critic, optim, dist, **kwargs):
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.optim = optim
        self.dist = dist
        self.kwargs = kwargs

    def update(self, *args, **kwargs):
        return {"loss": 0.25}


class _DummyNetNamespace:
    Mock_Extractor = _DummyExtractor
    Mock_Actor = _DummyActor
    Mock_Critic = _DummyCritic


class _DummyPolicyNamespace:
    CustomPPO = _DummyCustomPolicy
    MockPolicy = _DummyCustomPolicy


class _DummyVectorEnv:
    def __init__(self, fns):
        self.fns = fns
        self.sampler = None
        self.log_enabled = True

    def toggle_log(self, flag: bool):
        self.log_enabled = flag


class _DummyCollector:
    def __init__(self, policy, env, testing=False, buffer=None, reward_metric=None):
        self.policy = policy
        self.env = env
        self.testing = testing
        self.buffer = buffer if buffer is not None else []
        self.reward_metric = reward_metric
        self.resets = 0

    def reset(self):
        self.resets += 1

    def collect(self, n_episode=1, log_fn=None):
        if log_fn is not None:
            log_fn({"stale": 999.0})
        return {"n/st": 2, "rew": 1.5, "stale": 0.1}


class _DummyLogger:
    def __init__(self, logdir=None, order_dir=None):
        self.logdir = logdir
        self.order_dir = order_dir
        self._entries = []

    def reset(self):
        self._entries.clear()

    def __call__(self, entry):
        self._entries.append(entry)

    def summary(self):
        if not self._entries:
            return {}
        return {"logged_count": float(len(self._entries))}


class _DummySampler:
    def __init__(self, conf):
        self.conf = dict(conf)
        self.order_dir = None

    def reset(self, order_dir):
        self.order_dir = order_dir


class _DummySamplerNamespace:
    TrainSampler = _DummySampler
    TestSampler = _DummySampler


class _DummyLoggerNamespace:
    InfoLogger = _DummyLogger
    FileLogger = _DummyLogger


class _DummyEnvNamespace:
    DummyEnv = object


def test_get_best_gpu_parsing_and_fallback():
    assert get_best_gpu(force=2, verbose=False) == 2

    # Missing/empty nvidia-smi output falls back safely to 0
    with patch("os.popen", return_value=io.StringIO("")):
        assert get_best_gpu(verbose=False) == 0

    # Multi-GPU output with trailing blank lines and [N/A] entries picks max free memory
    fake_out = "8192\n[N/A]\n24576\n16384\n\n"
    with patch("os.popen", return_value=io.StringIO(fake_out)):
        assert get_best_gpu(verbose=False) == 2


def test_setup_seed_zero_is_deterministic():
    setup_seed(0)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    setup_seed(0)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert a == b


def test_movavg_o1_sliding_window():
    ma = MovAvg(size=3)
    assert ma.get() == 0.0
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        ma.add(v)
    assert ma.get() == pytest.approx(4.0)
    ma.reset()
    assert ma.get() == 0.0

    # Sequence inputs (matching Tianshou MovAvg.add semantics)
    ma_seq = MovAvg(size=4)
    ma_seq.add([0.4, 0.2])
    assert ma_seq.get() == pytest.approx(0.3)
    ma_seq.add([0.6, 0.8, 1.0])
    assert ma_seq.get() == pytest.approx(0.65)

    # Evicting inf/nan or extreme outlier must not poison subsequent averages
    ma_inf = MovAvg(size=2)
    ma_inf.add(float("inf"))
    ma_inf.add(1.0)
    ma_inf.add(2.0)
    assert ma_inf.get() == pytest.approx(1.5)

    ma_nan = MovAvg(size=2)
    ma_nan.add(float("nan"))
    ma_nan.add(3.0)
    ma_nan.add(5.0)
    assert ma_nan.get() == pytest.approx(4.0)

    ma_out = MovAvg(size=2)
    ma_out.add(1e16)
    ma_out.add(1.0)
    ma_out.add(1.0)
    assert ma_out.get() == pytest.approx(1.0)


def test_base_executor_non_mutating_and_network_extractor_config(tmp_path, monkeypatch):
    monkeypatch.setattr(exec_mod, "network", _DummyNetNamespace)
    monkeypatch.setattr(exec_mod, "policy", _DummyPolicyNamespace)
    monkeypatch.setattr(exec_mod, "agent", object())

    # 1) seed=0 must be honored (not skipped as falsy) and caller dicts must not be mutated
    resources = {"device": "cpu", "num_cpus": 1}
    policy_conf = {"name": "CustomPPO", "config": {"gamma": 0.99}}
    net_conf = {
        "name": "Mock",
        "config": {"hidden": 16},
        "extractor": {"name": "Mock", "config": {"tag": "ext_only"}},
    }
    base = BaseExecutor(
        log_dir=str(tmp_path / "logs"),
        resources=resources,
        env_conf={},
        optim=None,
        policy_conf=policy_conf,
        network_conf=net_conf,
        seed=0,
    )
    assert resources == {"device": "cpu", "num_cpus": 1}
    assert policy_conf == {"name": "CustomPPO", "config": {"gamma": 0.99}}
    assert base.policy.actor.extractor.extra == {"tag": "ext_only"}
    assert base.policy.actor.head.in_features == 16

    # 2) Loading policy_path without .actor.extractor must not crash
    p_path = str(tmp_path / "plain_policy.pt")
    torch.save(_DummyPolicy(), p_path)
    base_loaded = BaseExecutor(
        log_dir=str(tmp_path / "logs2"),
        resources={"device": "cpu"},
        env_conf={},
        policy_path=p_path,
        seed=0,
    )
    assert isinstance(base_loaded.policy, _DummyPolicy)

    # 3) Multi-GPU resolution must propagate resolved cuda:<id> into merged_cfg
    #    for agent.* policies without mutating caller's resources dict.
    captured_agent_cfg = {}

    class _DummyAgentModule:
        @staticmethod
        def AgentPolicy(cfg):
            captured_agent_cfg.update(cfg)
            return _DummyPolicy()

    monkeypatch.setattr(exec_mod, "agent", _DummyAgentModule)
    monkeypatch.setattr(exec_mod, "get_best_gpu", lambda *args, **kwargs: 2)
    cuda_resources = {"device": "cuda", "num_cpus": 1}
    base_gpu = BaseExecutor(
        log_dir=str(tmp_path / "logs_gpu"),
        resources=cuda_resources,
        env_conf={},
        policy_conf={"name": "AgentPolicy", "config": {"lr": 1e-3}},
    )
    assert cuda_resources["device"] == "cuda"
    assert str(base_gpu.device) == "cuda:2"
    assert captured_agent_cfg["device"] == "cuda:2"
    assert captured_agent_cfg["lr"] == 1e-3


def test_executor_train_eval_state_isolation_early_stop_and_json(tmp_path, monkeypatch):
    monkeypatch.setattr(exec_mod, "network", _DummyNetNamespace)
    monkeypatch.setattr(exec_mod, "policy", _DummyPolicyNamespace)
    monkeypatch.setattr(exec_mod, "agent", object())
    monkeypatch.setattr(exec_mod, "env_mod", _DummyEnvNamespace)
    monkeypatch.setattr(exec_mod, "sampler", _DummySamplerNamespace)
    monkeypatch.setattr(exec_mod, "logger", _DummyLoggerNamespace)
    monkeypatch.setattr(exec_mod, "SubprocVectorEnv", _DummyVectorEnv)
    monkeypatch.setattr(exec_mod, "ShmemVectorEnv", _DummyVectorEnv)
    monkeypatch.setattr(exec_mod, "Collector", _DummyCollector)

    train_paths = {"order_dir": "/train"}
    valid_paths = {"order_dir": "/valid"}
    test_paths = {"order_dir": "/test"}
    env_conf = {"name": "DummyEnv", "features": ["f1", "f2"]}
    io_conf = {
        "train_sampler": "TrainSampler",
        "test_sampler": "TestSampler",
        "test_logger": "FileLogger",
    }

    pol = _DummyPolicy()
    ex = Executor(
        log_dir=str(tmp_path / "run"),
        resources={"device": "cpu", "num_cpus": 1},
        env_conf=env_conf,
        train_paths=train_paths,
        valid_paths=valid_paths,
        test_paths=test_paths,
        io_conf=io_conf,
        policy_path=str(tmp_path / "init.pt") if False else None,
        policy_conf={"name": "MockPolicy"},
        network_conf={
            "name": "Mock",
            "config": {"hidden": 4},
            "extractor": {"name": "Mock"},
        },
        seed=0,
    )
    # Caller dicts must remain untouched (no leaked "features" key)
    assert "features" not in train_paths
    assert "features" not in test_paths
    assert ex.train_sampler.conf["features"] == ["f1", "f2"]
    assert ex.test_sampler.conf["features"] == ["f1", "f2"]

    # max_epoch=0 must not raise UnboundLocalError
    res0 = ex.train(
        max_epoch=0,
        step_per_epoch=1,
        repeat_per_collect=1,
        collect_per_step=1,
        batch_size=4,
    )
    assert "rew" in res0

    # eval(..., logdir=None) must reset train_logger so stale entries do not accumulate
    r_ev1 = ex.eval("/valid", save_res=False, logdir=None, verbose=False)
    r_ev2 = ex.eval("/valid", save_res=False, logdir=None, verbose=False)
    assert r_ev1["logged_count"] == 1.0
    assert r_ev2["logged_count"] == 1.0

    # Verify best_state is isolated from subsequent in-place parameter updates
    snap = _clone_state_dict(ex.policy)
    snap_w = snap["actor.head.weight"].clone()
    with torch.no_grad():
        for p in ex.policy.parameters():
            p.add_(10.0)
    assert torch.equal(snap["actor.head.weight"], snap_w)
    assert not torch.equal(ex.policy.actor.head.weight, snap_w)

    # Full multi-epoch training with early stopping & atomic checkpoint/res.json save
    pol2 = _DummyPolicy()
    p_file = str(tmp_path / "pol2.pt")
    torch.save(pol2, p_file)
    ex2 = Executor(
        log_dir=str(tmp_path / "run2"),
        resources={"device": "cpu", "num_cpus": 1},
        env_conf=env_conf,
        train_paths=train_paths,
        valid_paths=valid_paths,
        test_paths=test_paths,
        io_conf=io_conf,
        policy_path=p_file,
        seed=0,
    )
    # Mock train_round & eval to test early_stopping and cached metric logging
    eval_scores = iter([10.0, 5.0, 4.0, 3.0])

    def fake_round(*args, **kwargs):
        return {"n/st": 2, "rew": 1.0}, {"loss": 0.5, "kl": 0.01}

    def fake_eval(
        order_dir, save_res=False, logdir=None, verbose=True, *args, **kwargs
    ):
        score = next(eval_scores)
        out = {"rew": score}
        if save_res:
            exec_mod._atomic_json_dump(out, os.path.join(ex2.log_dir, "res.json"))
        return out

    ex2.train_round = fake_round
    ex2.eval = fake_eval

    test_res = ex2.train(
        max_epoch=10,
        step_per_epoch=2,
        repeat_per_collect=1,
        collect_per_step=1,
        batch_size=4,
        early_stopping=2,
        save_checkpoints=True,
        save_all_epochs=True,
    )
    assert test_res["rew"] == 3.0
    assert os.path.exists(os.path.join(ex2.log_dir, "policy_best"))
    assert os.path.exists(os.path.join(ex2.log_dir, "policy_1"))
    with open(os.path.join(ex2.log_dir, "res.json"), encoding="utf-8") as f:
        assert json.load(f)["rew"] == 3.0
    assert ex2._loss_mov_avgs["loss"].get() == pytest.approx(0.5)
    assert ex2._train_metric_keys["rew"] == "Train/rew"

    # Repeated train() calls must clear stale _loss_mov_avgs instead of carrying over history
    eval_scores_2 = iter([8.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    round_losses = iter([100.0, 100.0, 0.5, 0.5, 0.5, 0.5])

    def fake_round_2(*args, **kwargs):
        return {"n/st": 2, "rew": 1.0}, {"loss": next(round_losses)}

    def fake_eval_2(
        order_dir, save_res=False, logdir=None, verbose=True, *args, **kwargs
    ):
        return {"rew": next(eval_scores_2)}

    ex2.train_round = fake_round_2
    ex2.eval = fake_eval_2
    ex2.train(
        max_epoch=1,
        step_per_epoch=2,
        repeat_per_collect=1,
        collect_per_step=1,
        batch_size=4,
        early_stopping=5,
        save_checkpoints=False,
    )
    assert ex2._loss_mov_avgs["loss"].get() == pytest.approx(100.0)

    ex2.train(
        max_epoch=1,
        step_per_epoch=2,
        repeat_per_collect=1,
        collect_per_step=1,
        batch_size=4,
        early_stopping=5,
        save_checkpoints=False,
    )
    assert ex2._loss_mov_avgs["loss"].get() == pytest.approx(0.5)
