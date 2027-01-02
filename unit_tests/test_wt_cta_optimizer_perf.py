import importlib.util
import json
import os
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest


def _load_optimizer_module(wtpy_mod=None, wtpy_apps_mod=None):
    repo_or_wt = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mod_path = os.path.join(
        repo_or_wt,
        "meta",
        "env_future_trading",
        "wt4elegantrl",
        "wtpy",
        "apps",
        "WtCtaOptimizer.py",
    )

    saved = {}
    stub_names = ("wtpy", "wtpy.apps")
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]

    if wtpy_mod is None:
        wtpy_mod = types.ModuleType("wtpy")
        wtpy_mod.EngineType = types.SimpleNamespace(ET_CTA=1)
        wtpy_mod.WtBtEngine = object
    if wtpy_apps_mod is None:
        wtpy_apps_mod = types.ModuleType("wtpy.apps")
        wtpy_apps_mod.WtBtAnalyst = object

    sys.modules["wtpy"] = wtpy_mod
    sys.modules["wtpy.apps"] = wtpy_apps_mod
    try:
        spec = importlib.util.spec_from_file_location("wt_cta_opt_under_test", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in stub_names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)


OPT_MOD = _load_optimizer_module()
ParamInfo = OPT_MOD.ParamInfo
WtCtaOptimizer = OPT_MOD.WtCtaOptimizer
fmtNAN = OPT_MOD.fmtNAN


def _reference_gen_array(start_val, end_val, step_val, ndigits=1):
    values = []
    cur = round(start_val, ndigits)
    while cur < end_val:
        values.append(cur)
        cur += step_val
        cur = round(cur, ndigits)
        if cur >= end_val:
            cur = end_val
            break
    values.append(round(cur, ndigits))
    return values


def _reference_analyze(folder, str_name, time_range, params):
    df_closes = pd.read_csv(os.path.join(folder, "closes.csv"))
    df_funds = pd.read_csv(os.path.join(folder, "funds.csv"))

    df_wins = df_closes[df_closes["profit"] > 0]
    df_loses = df_closes[df_closes["profit"] <= 0]

    total_winbarcnts = (df_wins["closebarno"] - df_wins["openbarno"]).sum()
    total_losebarcnts = (df_loses["closebarno"] - df_loses["openbarno"]).sum()
    total_fee = df_funds.iloc[-1]["fee"]

    totaltimes = len(df_closes)
    wintimes = len(df_wins)
    losetimes = len(df_loses)
    winamout = df_wins["profit"].sum()
    loseamount = df_loses["profit"].sum()
    trdnetprofit = winamout + loseamount
    accnetprofit = trdnetprofit - total_fee
    winrate = wintimes / totaltimes if totaltimes > 0 else 0
    avgprof = trdnetprofit / totaltimes if totaltimes > 0 else 0
    avgprof_win = winamout / wintimes if wintimes > 0 else 0
    avgprof_lose = loseamount / losetimes if losetimes > 0 else 0
    winloseratio = abs(avgprof_win / avgprof_lose) if avgprof_lose != 0 else "N/A"
    avg_bars_in_winner = total_winbarcnts / wintimes if wintimes > 0 else "N/A"
    avg_bars_in_loser = total_losebarcnts / losetimes if losetimes > 0 else "N/A"

    max_w = 0
    max_l = 0
    cw = 0
    cl = 0
    for _, row in df_closes.iterrows():
        if row["profit"] > 0:
            cw += 1
            cl = 0
        else:
            cw = 0
            cl += 1
        max_w = max(max_w, cw)
        max_l = max(max_l, cl)

    summary = params.copy()
    summary["开始时间"] = time_range[0]
    summary["结束时间"] = time_range[1]
    summary["总交易次数"] = totaltimes
    summary["盈利次数"] = wintimes
    summary["亏损次数"] = losetimes
    summary["毛盈利"] = float(winamout)
    summary["毛亏损"] = float(loseamount)
    summary["交易净盈亏"] = float(trdnetprofit)
    summary["胜率"] = winrate * 100
    summary["单次平均盈亏"] = avgprof
    summary["单次盈利均值"] = avgprof_win
    summary["单次亏损均值"] = avgprof_lose
    summary["单次盈亏均值比"] = winloseratio
    summary["最大连续盈利次数"] = max_w
    summary["最大连续亏损次数"] = max_l
    summary["平均盈利周期"] = avg_bars_in_winner
    summary["平均亏损周期"] = avg_bars_in_loser
    summary["平均账户收益率"] = accnetprofit / totaltimes
    return summary


def _write_synthetic_bt_outputs(folder, n_trades, n_extra_cols=22, seed=42):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    profits = rng.normal(loc=5.0, scale=50.0, size=n_trades)
    open_bars = np.arange(n_trades, dtype=np.int64) * 10
    hold_bars = rng.integers(1, 50, size=n_trades, dtype=np.int64)
    close_bars = open_bars + hold_bars

    closes_data = {
        "openid": np.arange(n_trades),
        "closeid": np.arange(n_trades) + 1,
        "profit": profits,
        "openbarno": open_bars,
        "closebarno": close_bars,
    }
    for k in range(n_extra_cols):
        closes_data[f"extra_c_{k}"] = rng.normal(size=n_trades)
    pd.DataFrame(closes_data).to_csv(os.path.join(folder, "closes.csv"), index=False)

    n_funds = max(10, n_trades // 2)
    funds_data = {
        "date": np.arange(n_funds),
        "money": 500000.0 + np.cumsum(rng.normal(scale=100.0, size=n_funds)),
        "fee": np.linspace(1.0, 123.45, n_funds),
    }
    for k in range(18):
        funds_data[f"extra_f_{k}"] = rng.normal(size=n_funds)
    pd.DataFrame(funds_data).to_csv(os.path.join(folder, "funds.csv"), index=False)


def test_fmtnan_and_param_info_gen_array():
    assert fmtNAN(float("nan"), -1) == -1
    assert fmtNAN(float("inf"), 0) == float("inf")
    assert fmtNAN(3.5) == 3.5
    assert fmtNAN(None, -1) is None
    assert fmtNAN("N/A", -1) == "N/A"

    # val_list defensive copy
    src = [2, 4, 8]
    p_list = ParamInfo("x", val_list=src)
    out = p_list.gen_array()
    assert out == [2, 4, 8]
    out.append(16)
    assert p_list.gen_array() == [2, 4, 8]

    # Integer sweep preserves int dtype and inclusive end_val
    p_int = ParamInfo("n", 5, 20, 5)
    int_vals = p_int.gen_array()
    assert int_vals == [5, 10, 15, 20]
    assert all(type(v) is int for v in int_vals)

    assert ParamInfo("n_partial", 5, 18, 5).gen_array() == [5, 10, 15, 18]
    assert ParamInfo("n_single", 7, 7, 2).gen_array() == [7]

    # Standard float sweeps match reference with zero drift
    assert ParamInfo(
        "f1", 0.1, 0.5, 0.1, ndigits=1
    ).gen_array() == _reference_gen_array(0.1, 0.5, 0.1, 1)
    assert ParamInfo(
        "f2", 0.0, 1.0, 0.3, ndigits=1
    ).gen_array() == _reference_gen_array(0.0, 1.0, 0.3, 1)

    # Finer step than default ndigits=1 does not infinite-loop or mangle values
    assert ParamInfo("f_quarter", 0.0, 1.0, 0.25, ndigits=1).gen_array() == [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ]
    fine_vals = ParamInfo("f_fine", 0.0, 0.3, 0.04, ndigits=1).gen_array()
    assert fine_vals[-1] == 0.3
    assert len(fine_vals) == 9

    # Floating-point noise in step_val (0.1 + 0.2) is rounded cleanly to ndigits=1
    noisy_step = ParamInfo("f_noisy", 0.0, 0.9, 0.1 + 0.2, ndigits=1).gen_array()
    assert noisy_step == [0.0, 0.3, 0.6, 0.9]

    # Invalid inputs raise ValueError instead of hanging forever
    with pytest.raises(ValueError):
        ParamInfo("bad_zero", 0.0, 1.0, 0.0).gen_array()
    with pytest.raises(ValueError):
        ParamInfo("bad_neg", 0.0, 1.0, -0.1).gen_array()
    with pytest.raises(ValueError):
        ParamInfo("bad_order", 2.0, 1.0, 0.5).gen_array()
    with pytest.raises(ValueError):
        ParamInfo("bad_nan", 0.0, float("nan"), 0.1).gen_array()
    with pytest.raises(ValueError):
        ParamInfo("bad_none", None, 1.0, 0.1).gen_array()


def test_gen_tasks_exact_order_and_multiple_time_ranges(tmp_path):
    opt = WtCtaOptimizer(worker_num=2, outputs_dir=str(tmp_path / "out"))
    opt.fixed_params = {"code": "SHFE.cu.2305", "period": 15}
    opt.name_prefix = "cta_"
    opt.add_mutable_param("fast", 5, 15, 5)
    opt.add_mutable_param("slow", 20, 30, 10)
    opt.add_listed_param("levels", [[1, 2], [3, 4]])
    opt.config_backtest_time(20230101, 20230601)
    opt.config_backtest_time(20230601, 20231201)

    marker_path = tmp_path / "nested" / "strategies.json"
    tasks = opt.__gen_tasks__(str(marker_path))

    # 3 * 2 * 2 = 12 combos * 2 time ranges = 24 tasks
    assert len(tasks) == 24
    assert len(list(tmp_path.glob("nested/.tmp_*"))) == 0

    with open(marker_path, "r", encoding="utf-8") as f:
        marker = json.load(f)
    assert len(marker) == 24

    # Verify exact first-combo little-endian ordering matches original algorithm
    assert (
        tasks[0]["fast"] == 5
        and tasks[0]["slow"] == 20
        and tasks[0]["levels"] == [1, 2]
    )
    assert tasks[0]["name"] == "cta_fast_5_slow_20_levels_1_2_20230101_20230601"
    assert (
        tasks[1]["fast"] == 10
        and tasks[1]["slow"] == 20
        and tasks[1]["levels"] == [1, 2]
    )
    assert (
        tasks[3]["fast"] == 5
        and tasks[3]["slow"] == 30
        and tasks[3]["levels"] == [1, 2]
    )
    assert tasks[12]["name"] == "cta_fast_5_slow_20_levels_1_2_20230601_20231201"
    assert tasks[0]["code"] == "SHFE.cu.2305" and tasks[0]["period"] == 15

    # Empty val_list produces zero tasks cleanly
    opt_empty = WtCtaOptimizer(worker_num=1, outputs_dir=str(tmp_path / "out2"))
    opt_empty.name_prefix = "empty_"
    opt_empty.add_listed_param("k", [])
    opt_empty.config_backtest_time(20230101, 20230601)
    assert opt_empty.__gen_tasks__(str(tmp_path / "empty.json")) == []


def test_analyze_result_exact_parity_and_zero_trade_safety(tmp_path):
    outputs_dir = tmp_path / "outputs_bt"
    opt = WtCtaOptimizer(worker_num=2, outputs_dir=str(outputs_dir))

    # 1) Mixed trades (wide 27-column closes.csv + 21-column funds.csv)
    stra_name = "stra_mixed"
    folder = outputs_dir / stra_name
    _write_synthetic_bt_outputs(str(folder), n_trades=500, seed=123)
    params = {"fast": 5, "slow": 20}

    ret = opt.__ayalyze_result__(stra_name, (20230101, 20230601), params)
    with open(folder / "summary.json", "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert ret == saved

    ref = _reference_analyze(str(folder), stra_name, (20230101, 20230601), params)
    for key, ref_val in ref.items():
        if isinstance(ref_val, float):
            assert ret[key] == pytest.approx(ref_val, rel=1e-12, abs=1e-12), key
        else:
            assert ret[key] == ref_val, key

    # Ensure no stray temporary files left behind
    assert [p.name for p in folder.iterdir() if p.name.startswith(".tmp_")] == []

    # 2) All wins / all losses / single trade
    for case_name, profits in [
        ("all_win", [10.0, 20.0, 30.0]),
        ("all_lose", [-5.0, 0.0, -15.0]),
        ("single_win", [42.0]),
        ("single_lose", [-7.0]),
    ]:
        cdir = outputs_dir / case_name
        cdir.mkdir(parents=True, exist_ok=True)
        n = len(profits)
        pd.DataFrame(
            {
                "profit": profits,
                "openbarno": np.arange(n),
                "closebarno": np.arange(n) + 3,
            }
        ).to_csv(cdir / "closes.csv", index=False)
        pd.DataFrame({"fee": [12.5]}).to_csv(cdir / "funds.csv", index=False)

        got = opt.__ayalyze_result__(
            case_name, (20230101, 20230131), {"case": case_name}
        )
        exp = _reference_analyze(
            str(cdir), case_name, (20230101, 20230131), {"case": case_name}
        )
        for key, ref_val in exp.items():
            if isinstance(ref_val, float):
                assert got[key] == pytest.approx(ref_val, rel=1e-12, abs=1e-12), (
                    case_name,
                    key,
                )
            else:
                assert got[key] == ref_val, (case_name, key)

    # 3) Zero trades + empty funds.csv MUST NOT raise ZeroDivisionError or IndexError
    zero_dir = outputs_dir / "zero_trades"
    zero_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["profit", "openbarno", "closebarno"]).to_csv(
        zero_dir / "closes.csv", index=False
    )
    pd.DataFrame(columns=["date", "fee"]).to_csv(zero_dir / "funds.csv", index=False)

    zero_res = opt.__ayalyze_result__("zero_trades", (20230101, 20230131), {"k": 1})
    assert zero_res["总交易次数"] == 0
    assert zero_res["盈利次数"] == 0
    assert zero_res["亏损次数"] == 0
    assert zero_res["最大连续盈利次数"] == 0
    assert zero_res["最大连续亏损次数"] == 0
    assert zero_res["胜率"] == 0.0
    assert zero_res["平均账户收益率"] == 0.0
    assert zero_res["单次盈亏均值比"] == "N/A"
    assert zero_res["平均盈利周期"] == "N/A"
    assert zero_res["平均亏损周期"] == "N/A"


def test_analyze_handles_cpp_missing_name_and_analyzer_propagates_keyboard_interrupt(
    tmp_path, monkeypatch
):
    outputs_dir = tmp_path / "outputs_bt"
    opt = WtCtaOptimizer(worker_num=1, outputs_dir=str(outputs_dir))

    # C++ strategy already popped "name" from params before writing strategies/summary
    sdir = outputs_dir / "cpp_stra_1"
    sdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"profit": [100.0, -20.0], "openbarno": [0, 5], "closebarno": [4, 9]}
    ).to_csv(sdir / "closes.csv", index=False)
    pd.DataFrame({"fee": [5.0]}).to_csv(sdir / "funds.csv", index=False)
    (sdir / "summary.json").write_text("{}", encoding="utf-8")

    marker = {
        "cpp_stra_1": {
            "start_time": 20230101,
            "end_time": 20230201,
            "k": 10,
        }
    }
    marker_file = tmp_path / "strategies.json"
    marker_file.write_text(json.dumps(marker), encoding="utf-8")
    out_csv = tmp_path / "total_summary.csv"

    opt.analyze(str(marker_file), str(out_csv))
    df_sum = pd.read_csv(out_csv)
    assert len(df_sum) == 1
    assert "name" not in df_sum.columns
    assert df_sum["总交易次数"].iloc[0] == 2
    assert df_sum["最大连续盈利次数"].iloc[0] == 1

    # analyzer() must NOT swallow KeyboardInterrupt (unlike bare except:)
    def _raise_kb():
        raise KeyboardInterrupt()

    class _FakeAnalyst:
        def add_strategy(self, *args, **kwargs):
            pass

        def run(self):
            _raise_kb()

    monkeypatch.setattr(OPT_MOD, "WtBtAnalyst", _FakeAnalyst)
    with pytest.raises(KeyboardInterrupt):
        opt.analyzer(str(marker_file))


def test_go_multiprocess_scheduler_end_to_end(tmp_path):
    """Run WtCtaOptimizer.go() with real subprocesses using a lightweight fake wtpy."""
    fake_wtpy_root = tmp_path / "fake_wtpy"
    (fake_wtpy_root / "wtpy" / "apps").mkdir(parents=True, exist_ok=True)
    (fake_wtpy_root / "wtpy" / "__init__.py").write_text(
        """
import json, os

class EngineType:
    ET_CTA = 1

class WtBtEngine:
    def __init__(self, eType=None, logCfg="", isFile=False):
        self.log_cfg = logCfg
        self.stra_name = None
    def init(self, deps_dir, cfgfile):
        self.deps_dir = deps_dir
    def configBacktest(self, start_time, end_time):
        self.start_time = start_time
        self.end_time = end_time
    def configBTStorage(self, mode=None, path=None, dbcfg=None):
        pass
    def set_cta_strategy(self, stra):
        self.stra_name = stra["name"]
    def commitBTConfig(self):
        pass
    def run_backtest(self):
        self.out_dir = os.path.join(self.deps_dir, self.stra_name)
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "closes.csv"), "w", encoding="utf-8") as f:
            f.write("profit,openbarno,closebarno\\n10.0,0,5\\n-2.0,5,8\\n20.0,8,12\\n")
        with open(os.path.join(self.out_dir, "funds.csv"), "w", encoding="utf-8") as f:
            f.write("fee\\n3.0\\n")
    def release_backtest(self):
        pass
""",
        encoding="utf-8",
    )
    (fake_wtpy_root / "wtpy" / "apps" / "__init__.py").write_text(
        "class WtBtAnalyst: pass\n", encoding="utf-8"
    )

    repo_or_wt = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mod_path = os.path.join(
        repo_or_wt,
        "meta",
        "env_future_trading",
        "wt4elegantrl",
        "wtpy",
        "apps",
        "WtCtaOptimizer.py",
    )

    work_dir = tmp_path / "run_dir"
    work_dir.mkdir()
    (work_dir / "logcfg_tpl.json").write_text('{"name": "$NAME$"}', encoding="utf-8")
    outputs_dir = work_dir / "outputs_bt"
    marker_file = work_dir / "strategies.json"
    summary_file = work_dir / "total_summary.csv"

    script = f"""
import importlib.util, os
spec = importlib.util.spec_from_file_location("opt", {mod_path!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

opt = mod.WtCtaOptimizer(worker_num=2, outputs_dir={str(outputs_dir)!r})
opt.set_strategy(dict, "demo_")
opt.add_fixed_param("alpha", 1)
opt.add_mutable_param("k", 1, 4, 1)
opt.config_backtest_env(deps_dir={str(outputs_dir)!r}, cfgfile="cfg.json", storage_path=".")
opt.config_backtest_time(20230101, 20230201)
opt.config_backtest_time(20230201, 20230301)
opt.go(interval=0.2, out_marker_file={str(marker_file)!r}, out_summary_file={str(summary_file)!r})
assert opt.running_worker == 0
assert opt.failed_tasks == []
assert len(opt.tasks) == 8
# Verify self.tasks dicts were NOT mutated by __execute_task__
assert all("start_time" in t and "end_time" in t and "name" in t for t in opt.tasks)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(fake_wtpy_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    df_sum = pd.read_csv(summary_file)
    assert len(df_sum) == 8
    assert (df_sum["总交易次数"] == 3).all()
    assert (df_sum["最大连续盈利次数"] == 1).all()
    assert (df_sum["最大连续亏损次数"] == 1).all()
