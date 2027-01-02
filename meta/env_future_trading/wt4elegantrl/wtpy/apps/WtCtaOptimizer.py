from decimal import Decimal
import itertools
import json
import math
import multiprocessing
from multiprocessing.connection import wait as wait_sentinels
import os
import tempfile

import numpy as np
import pandas as pd
from pandas import DataFrame as df
from wtpy import EngineType
from wtpy import WtBtEngine
from wtpy.apps import WtBtAnalyst


def _atomic_write_text(path: str, content: str, encoding: str = "utf-8") -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent or ".", prefix=".tmp_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _format_param_value(val) -> str:
    if isinstance(val, list):
        return "_".join(str(item) for item in val)
    return str(val)


def fmtNAN(val, defVal=0):
    try:
        if math.isnan(val):
            return defVal
    except TypeError:
        pass
    return val


class ParamInfo:
    """
    参数信息类
    """

    def __init__(
        self,
        name: str,
        start_val=None,
        end_val=None,
        step_val=None,
        ndigits=1,
        val_list: list = None,
    ):
        self.name = name  # 参数名
        self.start_val = start_val  # 起始值
        self.end_val = end_val  # 结束值
        self.step_val = step_val  # 变化步长
        self.ndigits = ndigits  # 小数位
        self.val_list = val_list  # 指定参数

    def gen_array(self):
        if self.val_list is not None:
            return list(self.val_list)

        if self.start_val is None or self.end_val is None or self.step_val is None:
            raise ValueError(
                f"Parameter '{self.name}' requires start_val, end_val, and step_val."
            )

        start_val = self.start_val
        end_val = self.end_val
        step_val = self.step_val

        if not (
            math.isfinite(start_val)
            and math.isfinite(end_val)
            and math.isfinite(step_val)
        ):
            raise ValueError(
                f"Parameter '{self.name}' bounds and step must be finite numbers."
            )
        if step_val <= 0:
            raise ValueError(
                f"Parameter '{self.name}' step_val must be positive, got {step_val}."
            )
        if start_val > end_val:
            raise ValueError(
                f"Parameter '{self.name}' start_val ({start_val}) must be <= end_val ({end_val})."
            )

        if (
            isinstance(start_val, int)
            and isinstance(end_val, int)
            and isinstance(step_val, int)
            and not isinstance(start_val, bool)
            and not isinstance(end_val, bool)
            and not isinstance(step_val, bool)
        ):
            values = list(range(start_val, end_val, step_val))
            values.append(end_val)
            return values

        digits = int(self.ndigits)
        step_exp = Decimal(str(step_val)).as_tuple().exponent
        step_digits = -step_exp if isinstance(step_exp, int) and step_exp < 0 else 0
        if step_digits > digits and abs(step_val - round(step_val, digits)) > 1e-12:
            digits = max(digits, min(step_digits, 12))

        span = end_val - start_val
        tol = min(
            1e-12 * max(1.0, abs(span), abs(step_val), abs(end_val)),
            0.25 * step_val,
        )
        n_steps = int(math.floor((span + tol) / step_val))

        values = []
        for i in range(n_steps + 1):
            raw = start_val + i * step_val
            if raw >= end_val + tol:
                break
            values.append(round(raw, digits))

        end_rounded = round(end_val, digits)
        if not values or values[-1] < end_rounded:
            values.append(end_rounded)
        return values


class WtCtaOptimizer:
    """
    参数优化器\n
    主要用于做策略参数优化的
    """

    def __init__(self, worker_num: int = 8, outputs_dir: str = "./outputs_bt"):
        """
        构造函数\n

        @worker_num 工作进程个数，默认为8，可以根据CPU核心数设置
        @outputs_dir 回测输出根目录，默认为 "./outputs_bt"
        """
        self.worker_num = worker_num
        self.outputs_dir = outputs_dir
        self.running_worker = 0
        self.mutable_params = dict()
        self.fixed_params = dict()
        self.env_params = dict()

        self.cpp_stra_module = None
        return

    def _strategy_output_dir(self, str_name: str) -> str:
        return os.path.join(self.outputs_dir, str_name)

    def add_mutable_param(self, name: str, start_val, end_val, step_val, ndigits=1):
        """
        添加可变参数\n

        @name       参数名\n
        @start_val  起始值\n
        @end_val    结束值\n
        @step_val   步长\n
        @ndigits    小数位
        """
        self.mutable_params[name] = ParamInfo(
            name=name,
            start_val=start_val,
            end_val=end_val,
            step_val=step_val,
            ndigits=ndigits,
        )

    def add_listed_param(self, name: str, val_list: list):
        """
        添加限定范围的可变参数\n

        @name       参数名\n
        @val_list   参数值列表
        """
        self.mutable_params[name] = ParamInfo(name=name, val_list=val_list)

    def add_fixed_param(self, name: str, val):
        """
        添加固定参数\n

        @name       参数名\n
        @val        值\n
        """
        self.fixed_params[name] = val
        return

    def set_strategy(self, typeName: type, name_prefix: str):
        """
        设置策略\n

        @typeName       策略类名\n
        @name_prefix    命名前缀，用于自动命名用，一般为格式为"前缀_参数1名_参数1值_参数2名_参数2值"
        """
        self.strategy_type = typeName
        self.name_prefix = name_prefix
        return

    def set_cpp_strategy(self, module: str, type_name: type, name_prefix: str):
        """
        设置CPP策略\n

        @module         模块文件\n
        @typeName       策略类名\n
        @name_prefix    命名前缀，用于自动命名用，一般为格式为"前缀_参数1名_参数1值_参数2名_参数2值"
        """
        self.cpp_stra_module = module
        self.cpp_stra_type = type_name
        self.name_prefix = name_prefix
        return

    def config_backtest_env(
        self,
        deps_dir: str,
        cfgfile: str = "configbt.json",
        storage_type: str = "csv",
        storage_path: str = None,
        db_config: dict = None,
    ):
        """
        配置回测环境\n

        @deps_dir   依赖文件目录\n
        @cfgfile    配置文件名\n
        @storage_type   存储类型，csv/bin等\n
        @storage_path   存储路径
        """
        self.env_params["deps_dir"] = deps_dir
        self.env_params["cfgfile"] = cfgfile
        self.env_params["storage_type"] = storage_type

        if storage_path is None and db_config is None:
            raise Exception("storage_path and db_config cannot be both None!")

        if storage_type == "db" and db_config is None:
            raise Exception("db_config cannot be None while storage_type is db!")

        self.env_params["storage_path"] = storage_path
        self.env_params["db_config"] = db_config

    def config_backtest_time(self, start_time: int, end_time: int):
        """
        配置回测时间，可多次调用配置多个回测时间区间\n

        @start_time 开始时间，精确到分钟，格式如201909100930\n
        @end_time   结束时间，精确到分钟，格式如201909100930
        """
        if "time_ranges" not in self.env_params:
            self.env_params["time_ranges"] = []

        self.env_params["time_ranges"].append([start_time, end_time])

    def __gen_tasks__(self, markerfile: str = "strategies.json"):
        """
        生成回测任务
        """
        param_names = list(self.mutable_params.keys())
        param_token_lists = []
        for name in param_names:
            values = self.mutable_params[name].gen_array()
            if not values:
                return []
            param_token_lists.append(
                [(val, f"{name}_{_format_param_value(val)}") for val in values]
            )

        # Build each parameter combination and strategy suffix once, then stamp
        # every configured time_range onto that template.
        if param_token_lists:
            base_combos = []
            for combo in itertools.product(*reversed(param_token_lists)):
                ordered = combo[::-1]
                grp = self.fixed_params.copy()
                tokens = []
                for name, (val, tok) in zip(param_names, ordered):
                    grp[name] = val
                    tokens.append(tok)
                base_combos.append(("_".join(tokens), grp))
        else:
            base_combos = [("", self.fixed_params.copy())]

        time_ranges = self.env_params.get("time_ranges", [])
        param_groups = []
        stra_names = dict()
        prefix = getattr(self, "name_prefix", "")

        for time_range in time_ranges:
            start_time, end_time = time_range[0], time_range[1]
            suffix = "_%d_%d" % (start_time, end_time)
            for endix, base_grp in base_combos:
                stra_name = prefix + endix + suffix
                this_grp = base_grp.copy()
                this_grp["name"] = stra_name
                this_grp["start_time"] = start_time
                this_grp["end_time"] = end_time
                stra_names[stra_name] = this_grp
                param_groups.append(this_grp)

        _atomic_write_text(
            markerfile, json.dumps(obj=stra_names, sort_keys=True, indent=4)
        )
        return param_groups

    def __ayalyze_result__(self, strName: str, time_range: tuple, params: dict):
        folder = self._strategy_output_dir(strName)
        df_closes = pd.read_csv(
            os.path.join(folder, "closes.csv"),
            usecols=["profit", "closebarno", "openbarno"],
        )
        df_funds = pd.read_csv(
            os.path.join(folder, "funds.csv"),
            usecols=["fee"],
        )

        profits = df_closes["profit"].to_numpy(dtype=np.float64, copy=False)
        bar_diffs = df_closes["closebarno"].to_numpy(
            dtype=np.float64, copy=False
        ) - df_closes["openbarno"].to_numpy(dtype=np.float64, copy=False)
        fee_col = df_funds["fee"].to_numpy(dtype=np.float64, copy=False)
        total_fee = float(fee_col[-1]) if fee_col.size > 0 else 0.0

        totaltimes = int(profits.size)
        is_win = profits > 0
        wintimes = int(np.count_nonzero(is_win))
        losetimes = totaltimes - wintimes

        if wintimes > 0:
            win_profits = profits[is_win]
            winamout = float(win_profits.sum())
            total_winbarcnts = float(bar_diffs[is_win].sum())
        else:
            winamout = 0.0
            total_winbarcnts = 0.0

        if losetimes > 0:
            lose_mask = ~is_win
            loseamount = float(profits[lose_mask].sum())
            total_losebarcnts = float(bar_diffs[lose_mask].sum())
        else:
            loseamount = 0.0
            total_losebarcnts = 0.0

        trdnetprofit = winamout + loseamount  # 交易净盈亏
        accnetprofit = trdnetprofit - total_fee  # 账户净盈亏
        winrate = wintimes / totaltimes if totaltimes > 0 else 0.0  # 胜率
        avgprof = trdnetprofit / totaltimes if totaltimes > 0 else 0.0  # 单次平均盈亏
        avgprof_win = winamout / wintimes if wintimes > 0 else 0.0  # 单次盈利均值
        avgprof_lose = loseamount / losetimes if losetimes > 0 else 0.0  # 单次亏损均值
        winloseratio = (
            abs(avgprof_win / avgprof_lose) if avgprof_lose != 0 else "N/A"
        )  # 单次盈亏均值比

        avg_bars_in_winner = total_winbarcnts / wintimes if wintimes > 0 else "N/A"
        avg_bars_in_loser = total_losebarcnts / losetimes if losetimes > 0 else "N/A"

        # Vectorized O(T) run-length encoding for consecutive wins and losses
        max_consecutive_wins = 0
        max_consecutive_loses = 0
        if totaltimes > 0:
            changes = np.flatnonzero(is_win[1:] != is_win[:-1]) + 1
            starts = np.empty(changes.size + 1, dtype=np.intp)
            starts[0] = 0
            starts[1:] = changes
            ends = np.empty(changes.size + 1, dtype=np.intp)
            ends[:-1] = changes
            ends[-1] = totaltimes
            run_lengths = ends - starts
            run_is_win = is_win[starts]
            if np.any(run_is_win):
                max_consecutive_wins = int(run_lengths[run_is_win].max())
            if not np.all(run_is_win):
                max_consecutive_loses = int(run_lengths[~run_is_win].max())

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
        summary["最大连续盈利次数"] = max_consecutive_wins
        summary["最大连续亏损次数"] = max_consecutive_loses
        summary["平均盈利周期"] = avg_bars_in_winner
        summary["平均亏损周期"] = avg_bars_in_loser
        summary["平均账户收益率"] = (
            float(accnetprofit / totaltimes) if totaltimes > 0 else 0.0
        )

        _atomic_write_text(
            os.path.join(folder, "summary.json"),
            json.dumps(obj=summary, indent=4),
        )
        return summary

    def __execute_task__(self, params: dict):
        """
        执行单个回测任务\n

        @params kv形式的参数
        """
        task_params = params.copy()
        name = task_params["name"]
        with open("logcfg_tpl.json", "r", encoding="utf-8") as f:
            content = f.read()
        content = content.replace("$NAME$", name)
        engine = WtBtEngine(eType=EngineType.ET_CTA, logCfg=content, isFile=False)
        engine.init(self.env_params["deps_dir"], self.env_params["cfgfile"])
        engine.configBacktest(task_params["start_time"], task_params["end_time"])
        engine.configBTStorage(
            mode=self.env_params["storage_type"],
            path=self.env_params["storage_path"],
            dbcfg=self.env_params["db_config"],
        )

        time_range = (task_params["start_time"], task_params["end_time"])

        # 去掉多余的参数
        task_params.pop("start_time")
        task_params.pop("end_time")

        if self.cpp_stra_module is not None:
            task_params.pop("name")
            engine.setExternalCtaStrategy(
                name, self.cpp_stra_module, self.cpp_stra_type, task_params
            )
        else:
            straInfo = self.strategy_type(**task_params)
            engine.set_cta_strategy(straInfo)

        engine.commitBTConfig()
        engine.run_backtest()
        engine.release_backtest()

        self.__ayalyze_result__(name, time_range, task_params)

    def __start_task__(self, params: dict):
        """
        启动单个回测任务\n
        这里用线程启动子进程的目的是为了可以控制总的工作进程个数\n
        可以在线程中join等待子进程结束，再更新running_worker变量\n
        如果在__execute_task__中修改running_worker，因为在不同进程中，数据并不同步\n

        @params kv形式的参数
        """
        p = multiprocessing.Process(target=self.__execute_task__, args=(params,))
        p.start()
        p.join()
        self.running_worker = max(0, self.running_worker - 1)
        print("工作进程%d个" % (self.running_worker))

    def go(
        self,
        interval: float = 0.2,
        out_marker_file: str = "strategies.json",
        out_summary_file: str = "total_summary.csv",
    ):
        """
        启动优化器\n
        @interval   时间间隔，单位秒（保留用于兼容旧签名）
        @out_marker_file 标记文件名，回测完成以后分析会用到
        @out_summary_file 汇总结果CSV路径
        """
        self.tasks = self.__gen_tasks__(out_marker_file)
        self.failed_tasks = []
        max_workers = max(1, int(self.worker_num))
        total_task = len(self.tasks)
        left_task = total_task
        active_procs = {}  # sentinel -> (proc, task_name)
        self.running_worker = 0

        while left_task > 0:
            # Reap any finished workers before checking concurrency slots
            finished = [s for s, (p, _) in active_procs.items() if not p.is_alive()]
            for sentinel in finished:
                proc, task_name = active_procs.pop(sentinel)
                proc.join()
                if proc.exitcode != 0:
                    self.failed_tasks.append((task_name, proc.exitcode))
            self.running_worker = len(active_procs)

            while left_task > 0 and len(active_procs) < max_workers:
                params = self.tasks[total_task - left_task]
                left_task -= 1
                print("剩余任务%d个" % (left_task))
                proc = multiprocessing.Process(
                    target=self.__execute_task__, args=(params,)
                )
                proc.start()
                active_procs[proc.sentinel] = (proc, params.get("name", ""))
                self.running_worker = len(active_procs)
                print("工作进程%d个" % (self.running_worker))

            if left_task > 0 and active_procs:
                # Block in OS kernel until any active worker finishes
                ready = wait_sentinels(list(active_procs.keys()))
                for sentinel in ready:
                    proc, task_name = active_procs.pop(sentinel)
                    proc.join()
                    if proc.exitcode != 0:
                        self.failed_tasks.append((task_name, proc.exitcode))
                self.running_worker = len(active_procs)

        for sentinel, (proc, task_name) in list(active_procs.items()):
            proc.join()
            if proc.exitcode != 0:
                self.failed_tasks.append((task_name, proc.exitcode))
        active_procs.clear()
        self.running_worker = 0

        # 开始汇总回测结果
        with open(out_marker_file, "r", encoding="utf-8") as f:
            obj_stras = json.load(f)

        total_summary = []
        for straName in obj_stras:
            filename = os.path.join(self._strategy_output_dir(straName), "summary.json")
            if not os.path.exists(filename):
                print("%s不存在，请检查数据" % (filename))
                continue

            with open(filename, "r", encoding="utf-8") as f:
                obj_summary = json.load(f)
            total_summary.append(obj_summary)

        df_summary = df(total_summary)
        # df_summary = df_summary.drop(labels=["name"], axis='columns')
        csv_text = df_summary.to_csv(index=True)
        _atomic_write_text(out_summary_file, csv_text, encoding="utf-8-sig")

    def analyze(
        self,
        out_marker_file: str = "strategies.json",
        out_summary_file: str = "total_summary.csv",
    ):
        with open(out_marker_file, "r", encoding="utf-8") as f:
            obj_stras = json.load(f)

        total_summary = []
        for straName in obj_stras:
            params = obj_stras[straName]
            filename = os.path.join(self._strategy_output_dir(straName), "summary.json")
            if not os.path.exists(filename):
                print("%s不存在，请检查数据" % (filename))
                continue

            time_range = (params["start_time"], params["end_time"])
            ret = self.__ayalyze_result__(straName, time_range, params)
            if isinstance(ret, dict):
                obj_summary = ret
            else:
                with open(filename, "r", encoding="utf-8") as f:
                    obj_summary = json.load(f)
            total_summary.append(obj_summary)

        df_summary = df(total_summary)
        df_summary = df_summary.drop(labels=["name"], axis="columns", errors="ignore")
        _atomic_write_text(out_summary_file, df_summary.to_csv(index=True))

    def analyzer(
        self,
        out_marker_file: str = "strategies.json",
        init_capital=500000,
        rf=0.02,
        annual_trading_days=240,
    ):
        with open(out_marker_file, "r", encoding="utf-8") as f:
            stras = json.load(f)

        for straname in stras.keys():
            try:
                analyst = WtBtAnalyst()
                analyst.add_strategy(
                    straname,
                    folder=self._strategy_output_dir(straname) + os.sep,
                    init_capital=init_capital,
                    rf=rf,
                    annual_trading_days=annual_trading_days,
                )
                analyst.run()
            except Exception as exc:
                print("WtBtAnalyst failed for %s: %s" % (straname, exc))
