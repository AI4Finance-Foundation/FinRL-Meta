from __future__ import annotations

import importlib.util
import json
import pathlib
from collections import Counter

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_WTBT_REL = _REPO_ROOT / "meta/env_future_trading/wt4elegantrl/wtpy/apps/WtBtAnalyst.py"


def _import_wtbt():
    spec = importlib.util.spec_from_file_location("wtbt_analyst_test_mod", _WTBT_REL)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wtbt = _import_wtbt()


def _make_closes(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profits = rng.normal(loc=120.0, scale=800.0, size=n)
    totalprofit = np.cumsum(profits)
    open_bars = np.arange(0, n * 12, 12, dtype=np.int64)
    close_bars = open_bars + rng.integers(2, 9, size=n)
    base_ts = pd.Timestamp("2022-01-03 09:30:00")
    open_times = [base_ts + pd.Timedelta(hours=int(i * 5)) for i in range(n)]
    close_times = [t + pd.Timedelta(minutes=35) for t in open_times]
    open_int = [int(t.strftime("%Y%m%d%H%M")) for t in open_times]
    close_int = [int(t.strftime("%Y%m%d%H%M")) for t in close_times]
    directs = ["LONG" if i % 2 == 0 else "SHORT" for i in range(n)]
    return pd.DataFrame(
        {
            "code": ["IF2201"] * n,
            "direct": directs,
            "opentime": open_int,
            "openprice": rng.uniform(4000, 5000, size=n),
            "openbarno": open_bars,
            "entertag": ["open_sig"] * n,
            "closetime": close_int,
            "closeprice": rng.uniform(4000, 5000, size=n),
            "closebarno": close_bars,
            "exittag": ["close_sig"] * n,
            "profit": profits,
            "totalprofit": totalprofit,
            "maxprofit": np.maximum(profits, 0.0) + 100.0,
            "maxloss": np.minimum(profits, 0.0) - 50.0,
        }
    )


def _make_funds(n_days: int = 250, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    daily_pnl = rng.normal(loc=1500.0, scale=18000.0, size=n_days)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    date_ints = [int(d.strftime("%Y%m%d")) for d in dates]
    return pd.DataFrame({"date": date_ints, "dynbalance": np.cumsum(daily_pnl)})


def test_importable_without_xlsxwriter_and_calculate_accuracy():
    # Module imported cleanly even when xlsxwriter is absent in environment
    assert hasattr(wtbt, "Calculate")

    rng = np.random.default_rng(123)
    ret = pd.Series(rng.normal(0.001, 0.02, size=300))
    calc = wtbt.Calculate(ret, mar=0.0, rf=0.02, period=240, trade=len(ret))

    # Compare against exact reference formulas
    neg = ret[ret < 0]
    expected_upside = np.sum(ret) / neg.std()
    expected_sharpe = (ret.mean() - calc.daily_rf) / ret.std()
    expected_sortino = (ret.mean() - calc.daily_rf) / neg.std()

    nv = (ret + 1.0).cumprod().to_numpy()
    peaks = np.maximum.accumulate(nv)
    i = int(np.argmax((peaks - nv) / peaks))
    j = int(np.argmax(nv[:i]))
    expected_mdd = (nv[j] - nv[i]) / nv[j]

    # Reference decay_time
    ser = []
    temp = nv[0]
    ss = 0
    for x in nv:
        if x >= temp:
            ss = 0
            temp = x
        else:
            ss += 1
        ser.append(ss)
    expected_decay = max(ser)

    assert calc.calculate_upside_ratio() == pytest.approx(expected_upside, rel=1e-12)
    assert calc.sharp_ratio() == pytest.approx(expected_sharpe, rel=1e-12)
    assert calc.sortion_ratio() == pytest.approx(expected_sortino, rel=1e-12)
    assert calc.maxDrawdown() == pytest.approx(expected_mdd, rel=1e-12)
    assert calc.maxDrawdown_time() == (i, j)
    assert calc.decay_time() == expected_decay
    assert calc.single_largest_maxdrawdown() == pytest.approx(abs(neg.min()), rel=1e-12)

    # Regression: all-positive series must return (0, 0) tuple from maxDrawdown_time() (not int 0)
    pos_ret = pd.Series([0.01, 0.02, 0.015, 0.03])
    pos_calc = wtbt.Calculate(pos_ret, mar=0.0, rf=0.0, period=240, trade=4)
    assert pos_calc.maxDrawdown() == 0
    assert pos_calc.maxDrawdown_time() == (0, 0)
    assert isinstance(pos_calc.maxDrawdown_time(), tuple)
    assert pos_calc.decay_time() == 0
    assert pos_calc.single_largest_maxdrawdown() == 0


def test_continue_trading_analysis_all_win_all_loss_and_non_zero_index():
    # Regression: all-win trades previously raised UnboundLocalError for con_loss_p_end
    all_win = pd.DataFrame(
        {"profit": [100.0, 200.0, 300.0, 50.0]}, index=[10, 20, 30, 40]
    )
    res_w = wtbt.continue_trading_analysis(all_win, 150.0)
    assert (
        res_w["最大连续盈利交易次数"] == 4
    )  # includes last trade (previously dropped)
    assert res_w["最大连续盈利额"] == pytest.approx(650.0)
    assert res_w["最大连续亏损交易次数"] == 0
    assert res_w["最大连续亏损额"] == pytest.approx(0.0)

    # All-loss trades must not raise UnboundLocalError for con_win_p_end
    all_loss = pd.DataFrame({"profit": [-50.0, -80.0, -20.0]}, index=[5, 15, 25])
    res_l = wtbt.continue_trading_analysis(all_loss, 0.0)
    assert res_l["最大连续亏损交易次数"] == 3
    assert res_l["最大连续亏损额"] == pytest.approx(-150.0)
    assert res_l["最大连续盈利交易次数"] == 0

    # Empty DataFrame safe
    empty_df = pd.DataFrame({"profit": pd.Series([], dtype=float)})
    res_e = wtbt.continue_trading_analysis(empty_df, 0.0)
    assert res_e["最大连续盈利交易次数"] == 0
    assert res_e["最大连续亏损交易次数"] == 0


def test_average_profit_vectorized_no_quadratic_concat_and_complete_streaks():
    # Streaks: [win 2: 100+200=300], [loss 3: -10-20-30=-60], [win 1: 50], [loss 2: -40-60=-100], [win 2: 10+30=40]
    df_closes = pd.DataFrame(
        {"profit": [100.0, 200.0, -10.0, -20.0, -30.0, 50.0, -40.0, -60.0, 10.0, 30.0]}
    )
    res = wtbt.average_profit(df_closes)
    assert res["连续盈利次数"] == Counter({2: 2, 1: 1})
    assert res["连续亏损次数"] == Counter({3: 1, 2: 1})
    # Mean of the two length-2 win streaks: (300 + 40) / 2 = 170.0
    assert res["每个序列平均收益"].loc["2", 0] == pytest.approx(170.0)
    assert res["每个序列平均收益"].loc["1", 0] == pytest.approx(50.0)
    assert res["每个序列平均亏损"].loc["3", 0] == pytest.approx(-60.0)
    assert res["每个序列平均亏损"].loc["2", 0] == pytest.approx(-100.0)

    # Single-streak (all-win) must not crash and preserves first & last trade
    res_only_win = wtbt.average_profit(pd.DataFrame({"profit": [10.0, 20.0, 30.0]}))
    assert res_only_win["连续盈利次数"] == Counter({3: 1})
    assert res_only_win["每个序列平均收益"].loc["3", 0] == pytest.approx(60.0)
    assert len(res_only_win["每个序列平均亏损"]) == 0


def test_performance_summary_adjusted_gross_profit_fix_and_no_mutation():
    df_closes = _make_closes(60, seed=11)
    orig_cols = list(df_closes.columns)
    after_merge = pd.DataFrame(
        {
            "profit": df_closes["profit"].to_numpy(),
            "transaction_fee": np.full(len(df_closes), 15.0),
        }
    )
    am_cols = list(after_merge.columns)

    summary = wtbt.performance_summary(df_closes, after_merge, capital=500000)

    # Caller DataFrames must NOT be mutated
    assert list(df_closes.columns) == orig_cols
    assert list(after_merge.columns) == am_cols

    # Bug fix: "调整毛利" must be total adjusted gross profit (not adjusted net profit!)
    adj = df_closes["profit"].to_numpy() - 15.0
    expected_adj_gross = float(adj[adj >= 0].sum())
    expected_adj_loss = float(adj[adj < 0].sum())
    expected_adj_net = expected_adj_gross + expected_adj_loss
    assert summary["调整毛利"] == pytest.approx(expected_adj_gross, rel=1e-12)
    assert summary["调整毛损"] == pytest.approx(expected_adj_loss, rel=1e-12)
    assert summary["调整净利"] == pytest.approx(expected_adj_net, rel=1e-12)
    assert summary["调整毛利"] != pytest.approx(summary["调整净利"])


def test_summary_analyze_idempotent_no_double_add_and_drawdown_accuracy():
    df_funds = _make_funds(120, seed=99)
    dyn_before = df_funds["dynbalance"].to_numpy().copy()

    r1 = wtbt.summary_analyze(df_funds, capital=5_000_000, rf=0.02, period=240)
    r2 = wtbt.summary_analyze(df_funds, capital=5_000_000, rf=0.02, period=240)

    # Must NOT mutate df_funds["dynbalance"] (calling twice is idempotent!)
    np.testing.assert_array_equal(df_funds["dynbalance"].to_numpy(), dyn_before)
    assert r1 == r2

    # Verify drawdown captures true peak-to-trough even when bounce day is underwater
    # Balances: 0 (nav 1.0), -200k (nav 0.96), -190k (nav 0.962), -400k (nav 0.92), -100k (nav 0.98)
    df_dd = pd.DataFrame(
        {
            "date": [20220101, 20220102, 20220103, 20220104, 20220105],
            "dynbalance": [0.0, -200_000.0, -190_000.0, -400_000.0, -100_000.0],
        }
    )
    r_dd = wtbt.summary_analyze(df_dd, capital=5_000_000, rf=0.0, period=240)
    assert r_dd["max_falldown"] == pytest.approx(8.0, rel=1e-12)
    assert r_dd["max_profratio"] == pytest.approx(
        (0.98 - 0.92) / 0.92 * 100.0, rel=1e-12
    )

    # Empty funds DataFrame must not crash
    r_empty = wtbt.summary_analyze(
        pd.DataFrame({"date": [], "dynbalance": []}), capital=5_000_000
    )
    assert r_empty["days"] == 0 and r_empty["total_return"] == 0.0


def test_do_trading_analyze_stat_closes_time_analysis_and_mock_workbook():
    df_closes = _make_closes(120, seed=21)
    df_funds = pd.DataFrame({"fee": [500.0]})
    orig_cols = list(df_closes.columns)

    summary = wtbt.do_trading_analyze(df_closes, df_funds)
    assert list(df_closes.columns) == orig_cols
    s_map = dict(zip(summary["index"], summary[0]))
    assert s_map["交易总数量"] == 120
    assert s_map["盈利交易次数"] + s_map["亏损交易次数"] == 120
    assert s_map["最大连续盈利次数"] >= 1
    assert s_map["最大连续亏损次数"] >= 1

    # Empty closes must not crash
    empty_closes = df_closes.iloc[0:0].copy()
    empty_summary = wtbt.do_trading_analyze(empty_closes, df_funds)
    es_map = dict(zip(empty_summary["index"], empty_summary[0]))
    assert es_map["交易总数量"] == 0

    # stat_closes_by_day / month / year must not mutate df_closes and must match sums
    dt_opentimes = pd.to_datetime(
        df_closes["opentime"].astype(str), format="%Y%m%d%H%M"
    )
    df_dt = df_closes.copy()
    df_dt["opentime"] = dt_opentimes
    by_day = wtbt.stat_closes_by_day(df_dt, capital=500000)
    by_month = wtbt.stat_closes_by_month(df_dt, capital=500000)
    by_year = wtbt.stat_closes_by_year(df_dt, capital=500000)
    assert "day" not in df_dt.columns
    assert by_day["profit"].sum() == pytest.approx(df_closes["profit"].sum(), rel=1e-12)
    assert by_month["profit"].sum() == pytest.approx(
        df_closes["profit"].sum(), rel=1e-12
    )
    assert by_year["profit"].sum() == pytest.approx(
        df_closes["profit"].sum(), rel=1e-12
    )

    # time_analysis on monotonic all-positive closes (maxDrawdown_time == (0, 0)) must not crash
    pos_closes = _make_closes(10, seed=5)
    pos_closes["profit"] = np.full(10, 100.0)
    pos_closes["totalprofit"] = np.cumsum(pos_closes["profit"])
    ta = wtbt.time_analysis(pos_closes)
    assert "策略最大回撤开始时间" in ta and "策略最大回撤结束时间" in ta

    # funds_analyze with mock Workbook: verifies vectorized down_time and non-mutation
    df_funds2 = _make_funds(60, seed=33)
    dyn_before = df_funds2["dynbalance"].to_numpy().copy()
    written_cols = {}

    class _MockSheet:
        def __init__(self, name):
            self.name = name

        def merge_range(self, *args, **kwargs):
            pass

        def write_row(self, *args, **kwargs):
            pass

        def write_column(self, cell, data, *args, **kwargs):
            if self.name == "逐日绩效分析":
                written_cols[cell] = np.asarray(list(data))

        def insert_chart(self, *args, **kwargs):
            pass

        def add_series(self, *args, **kwargs):
            pass

        def set_title(self, *args, **kwargs):
            pass

    class _MockWorkbook:
        def add_worksheet(self, name):
            return _MockSheet(name)

        def add_format(self, *args, **kwargs):
            return {}

        def add_chart(self, *args, **kwargs):
            return _MockSheet("chart")

    wtbt.funds_analyze(
        _MockWorkbook(), df_funds2, capital=5_000_000, rf=0.02, period=240
    )
    np.testing.assert_array_equal(df_funds2["dynbalance"].to_numpy(), dyn_before)

    # Verify vectorized down_time matches exact loop formula
    nav = (df_funds2["dynbalance"].to_numpy() + 5_000_000.0) / 5_000_000.0
    upper = np.maximum.accumulate(nav)
    ref_dt = [0]
    for idx in range(1, len(upper)):
        ref_dt.append(0 if upper[idx] > upper[idx - 1] else ref_dt[idx - 1] + 1)
    np.testing.assert_array_equal(written_cols["N3"], np.asarray(ref_dt))


def test_wtbt_analyst_run_simple_end_to_end(tmp_path):
    df_funds = _make_funds(30, seed=55)
    df_funds.to_csv(tmp_path / "funds.csv", index=False)

    analyst = wtbt.WtBtAnalyst()
    analyst.add_strategy(
        sname="demo_strat",
        folder=str(tmp_path),  # without trailing slash — verifies os.path.join fix
        init_capital=5_000_000,
        rf=0.02,
        annual_trading_days=240,
    )
    analyst.run_simple()

    out_json = tmp_path / "summary.json"
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["name"] == "demo_strat"
    assert payload["days"] == 30


def test_nan_and_constant_return_regressions():
    # 1. Constant returns must return NaN (not raise ZeroDivisionError)
    c_const = wtbt.Calculate(
        pd.Series([0.01, 0.01, 0.01]), mar=0.0, rf=0.02, period=240, trade=3
    )
    assert np.isnan(c_const.sharp_ratio())

    c_sort = wtbt.Calculate(
        pd.Series([-0.01, -0.01, 0.02]), mar=0.0, rf=0.02, period=240, trade=3
    )
    assert np.isnan(c_sort.sortion_ratio())

    # Empty series sterling_a_ratio must return 0.0 without RuntimeWarning
    c_empty = wtbt.Calculate(pd.Series([], dtype=float), 0, 0, 240, 0)
    assert c_empty.sterling_a_ratio() == 0.0

    # 2. NaN profits must not be misclassified as losses or poison totals
    df_nan = pd.DataFrame(
        {
            "profit": [100.0, -50.0, np.nan],
            "openbarno": [0, 10, 20],
            "closebarno": [5, 15, 25],
            "totalprofit": [100.0, 50.0, 50.0],
        }
    )
    df_funds = pd.DataFrame({"fee": [10.0]})

    s_map = dict(
        zip(
            wtbt.do_trading_analyze(df_nan, df_funds)["index"],
            wtbt.do_trading_analyze(df_nan, df_funds)[0],
        )
    )
    assert s_map["盈利交易次数"] == 1
    assert s_map["亏损交易次数"] == 1
    assert s_map["毛盈利"] == pytest.approx(100.0)
    assert s_map["毛亏损"] == pytest.approx(-50.0)
    assert s_map["交易净盈亏"] == pytest.approx(50.0)
    assert s_map["账户净盈亏"] == pytest.approx(20.0)
    assert s_map["单次平均盈亏"] == pytest.approx(25.0)
    assert s_map["单笔最大亏损交易"] == pytest.approx(-50.0)

    ext = wtbt.extreme_trading(df_nan)
    assert ext["1 Std. Deviation of Avg. Trade"] == pytest.approx(
        float(pd.Series([100.0, -50.0]).std(ddof=1)), rel=1e-12
    )
    assert ext["单笔净利 +1倍标准差"] == pytest.approx(
        25.0 + float(pd.Series([100.0, -50.0]).std(ddof=1)), rel=1e-12
    )

    ap = wtbt.average_profit(df_nan)
    assert ap["连续盈利次数"] == Counter({1: 1})
    assert ap["连续亏损次数"] == Counter({1: 1})
    assert ap["每个序列平均收益"].loc["1", 0] == pytest.approx(100.0)
    assert ap["每个序列平均亏损"].loc["1", 0] == pytest.approx(-50.0)

    # 3. One NaN day in dynbalance must skip NaN (not produce bogus sharpe_ratio=9999.0)
    df_f = pd.DataFrame(
        {
            "date": [20220101, 20220102, 20220103, 20220104, 20220105],
            "dynbalance": [10000.0, np.nan, 20000.0, -5000.0, 30000.0],
        }
    )
    res_f = wtbt.summary_analyze(df_f, capital=5_000_000, rf=0.0, period=240)
    assert np.isfinite(res_f["std"]) and res_f["std"] > 0.0
    assert res_f["sharpe_ratio"] != 9999.0
    assert np.isfinite(res_f["sharpe_ratio"])
