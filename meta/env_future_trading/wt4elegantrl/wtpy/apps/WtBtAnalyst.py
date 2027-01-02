from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from dateutil.parser import parse
from pandas import DataFrame as df

try:
    from xlsxwriter import Workbook

    _HAS_XLSXWRITER = True
except ImportError:  # pragma: no cover - optional dependency
    Workbook = Any  # type: ignore[misc, assignment]
    _HAS_XLSXWRITER = False


def _true_runs(mask: np.ndarray):
    """Return ``(starts, lengths)`` of contiguous True runs in a 1D boolean array."""
    n = mask.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    diffs = np.diff(padded.view(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return starts, ends - starts


def _compute_fund_metrics(
    df_funds: pd.DataFrame,
    capital: float = 5000000,
    rf: float = 0,
    period: int = 240,
):
    """Compute core fund performance series and summary metrics without mutating ``df_funds``."""
    init_capital = float(capital)
    if init_capital <= 0.0:
        raise ValueError("capital must be positive.")
    annual_days = float(period)
    days = len(df_funds)
    if days == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "days": 0,
            "init_capital": init_capital,
            "ayBal": empty,
            "ayPreBal": empty,
            "ayNetVals": empty,
            "ayDailyReturn": empty,
            "windays": 0,
            "total_return": 0.0,
            "annual_return": 0.0,
            "win_rate": 0.0,
            "max_falldown": 0.0,
            "max_profratio": 0.0,
            "std": 0.0,
            "down_std": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 999999.0,
        }

    ayBal = df_funds["dynbalance"].to_numpy(dtype=np.float64, copy=True) + init_capital
    ayPreBal = np.empty(days, dtype=np.float64)
    ayPreBal[0] = init_capital
    if days > 1:
        ayPreBal[1:] = ayBal[:-1]

    windays = int(np.count_nonzero(ayBal > ayPreBal))
    ayNetVals = ayBal / init_capital

    final_nav = float(ayNetVals[-1])
    if final_nav > 0.0 and annual_days > 0.0:
        ar = math.pow(final_nav, annual_days / days) - 1.0
    elif final_nav <= 0.0:
        ar = -1.0
    else:
        ar = 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        ayDailyReturn = np.where(ayPreBal != 0.0, ayBal / ayPreBal - 1.0, 0.0)

    ann_sqrt = math.sqrt(annual_days) if annual_days > 0.0 else 0.0
    finite_rets = ayDailyReturn[np.isfinite(ayDailyReturn)]
    raw_std = (
        float(np.std(finite_rets, ddof=1)) * ann_sqrt if finite_rets.size > 1 else 0.0
    )
    delta = fmtNAN(raw_std, 0.0)

    neg_rets = finite_rets[finite_rets < 0.0]
    raw_down_std = (
        float(np.std(neg_rets, ddof=1)) * ann_sqrt if neg_rets.size > 1 else 0.0
    )
    down_delta = fmtNAN(raw_down_std, 0.0)

    sr = (ar - rf) / delta if delta != 0.0 else 9999.0

    running_max = np.maximum.accumulate(ayNetVals)
    running_min = np.minimum.accumulate(ayNetVals)
    with np.errstate(divide="ignore", invalid="ignore"):
        falldown = np.where(
            running_max != 0.0, (ayNetVals - running_max) / running_max, 0.0
        )
        riseup = np.where(
            running_min != 0.0, (ayNetVals - running_min) / running_min, 0.0
        )
    finite_fd = np.abs(falldown)
    finite_fd = finite_fd[np.isfinite(finite_fd)]
    finite_ru = np.abs(riseup)
    finite_ru = finite_ru[np.isfinite(finite_ru)]
    mdd = float(np.max(finite_fd)) if finite_fd.size > 0 else 0.0
    mup = float(np.max(finite_ru)) if finite_ru.size > 0 else 0.0

    sortino = (ar - rf) / down_delta if down_delta != 0.0 else 0.0
    calmar = ar / mdd if mdd != 0.0 else 999999.0

    return {
        "days": days,
        "init_capital": init_capital,
        "ayBal": ayBal,
        "ayPreBal": ayPreBal,
        "ayNetVals": ayNetVals,
        "ayDailyReturn": ayDailyReturn,
        "windays": windays,
        "total_return": (final_nav - 1.0) * 100.0,
        "annual_return": ar * 100.0,
        "win_rate": (windays / days) * 100.0,
        "max_falldown": mdd * 100.0,
        "max_profratio": mup * 100.0,
        "std": delta * 100.0,
        "down_std": down_delta * 100.0,
        "sharpe_ratio": sr,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
    }


class Calculate:
    """
    绩效比率计算
    """

    def __init__(self, ret, mar, rf, period, trade):
        """
        :param ret: 收益率序列
        :param mar: 最低可接受回报
        :param rf: 无风险利率
        :param period: 年交易日（用来年化）240
        """
        self.ret = ret
        self.mar = mar
        self.rf = rf
        self.trade = math.ceil(trade)
        self.period = period
        self.daily_rf = (self.rf + 1) ** (1 / self.period) - 1

    def _ret_array(self) -> np.ndarray:
        arr = np.asarray(self.ret, dtype=np.float64)
        return arr[~np.isnan(arr)]

    # 潜在上行比率
    def calculate_upside_ratio(self):
        arr = self._ret_array()
        acess_return = float(np.sum(arr - self.mar))
        neg = arr[arr < 0.0]
        if neg.size <= 1:
            return np.nan
        downside_std = float(np.std(neg, ddof=1))
        if downside_std == 0.0 or math.isnan(downside_std):
            return np.nan
        return acess_return / downside_std

    # 夏普率
    def sharp_ratio(self):
        arr = self._ret_array()
        if arr.size == 0:
            return np.nan
        expect_return = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else np.nan
        if std == 0.0 or math.isnan(std):
            return np.nan
        return (expect_return - self.daily_rf) / std

    # 索提诺比率
    def sortion_ratio(self):
        arr = self._ret_array()
        if arr.size == 0:
            return np.nan
        expect_return = float(np.mean(arr))
        neg = arr[arr < 0.0]
        if neg.size <= 1:
            return np.nan
        downside_std = float(np.std(neg, ddof=1))
        if downside_std == 0.0 or math.isnan(downside_std):
            return np.nan
        return (expect_return - self.daily_rf) / downside_std

    def _drawdown_indices(self):
        arr = self._ret_array()
        if arr.size == 0:
            return 0, 0, np.empty(0, dtype=np.float64)
        nv = np.cumprod(1.0 + arr)
        peaks = np.maximum.accumulate(nv)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = np.where(peaks != 0.0, (peaks - nv) / peaks, 0.0)
        i = int(np.argmax(dd))
        if i == 0:
            return 0, 0, nv
        j = int(np.argmax(nv[:i]))
        return i, j, nv

    # 最大回撤
    def maxDrawdown(self):
        i, j, nv = self._drawdown_indices()
        if i == 0:
            return 0
        return float((nv[j] - nv[i]) / nv[j])

    def maxDrawdown_time(self):
        i, j, _ = self._drawdown_indices()
        return i, j

    # 卡尔马比率
    def calmar_ratio(self):
        maxdrawdown = Calculate.maxDrawdown(self)
        annual_return = Calculate.get_annual_return(self)
        if maxdrawdown == 0:
            return 0.0
        return annual_return / maxdrawdown

    # 斯特林比率
    def sterling_a_ratio(self):
        arr = self._ret_array()
        if arr.size == 0:
            return 0.0
        average_drawdown = float(abs(np.mean(np.where(arr < 0.0, arr, 0.0))))
        annual_return = Calculate.get_annual_return(self)
        if average_drawdown == 0.0 or math.isnan(average_drawdown):
            return 0.0
        return (annual_return - self.rf) / average_drawdown

    # 单笔最大回撤
    def single_largest_maxdrawdown(self):
        arr = self._ret_array()
        neg = arr[arr < 0.0]
        if neg.size == 0:
            return 0
        return float(abs(np.min(neg)))

    # 单笔最大回撤索引
    def single_maxdrawdown_time(self):
        arr = self._ret_array()
        if arr.size == 0:
            return 0
        return int(np.argmin(arr))

    # 年化收益率
    def get_annual_return(self):
        if self.trade == 0:
            return 0
        total_growth = 1.0 + float(np.sum(self._ret_array()))
        if total_growth <= 0.0:
            return -1.0
        return float(total_growth ** (self.period / self.trade) - 1.0)

    # 月化收益率
    def monthly_return(self):
        ann = Calculate.get_annual_return(self)
        return float((ann + 1.0) ** (1.0 / 12.0) - 1.0)

    # 月平均收益
    def monthly_average_return(self):
        arr = self._ret_array()
        mean_ret = float(np.mean(arr)) if arr.size else 0.0
        return float(mean_ret * (self.period / 12.0))

    # 衰落时间
    def decay_time(self):
        arr = self._ret_array()
        if arr.size == 0:
            return 0
        netvalue = np.cumprod(1.0 + arr)
        running_max = np.maximum.accumulate(netvalue)
        _, lengths = _true_runs(netvalue < running_max)
        return int(np.max(lengths)) if lengths.size else 0


def fmtNAN(val, defVal=0):
    if math.isnan(val):
        return defVal

    return val


def continue_trading_analysis(data, x_value) -> dict:
    """
    连续交易分析
    """
    profits = np.asarray(data["profit"], dtype=np.float64)
    finite_profits = profits[~np.isnan(profits)]
    n = finite_profits.shape[0]
    mean = float(np.mean(finite_profits)) if n > 0 else 0.0
    std = float(np.std(finite_profits, ddof=1)) if n > 1 else 0.0
    z_score = (x_value - mean) / std if std != 0.0 else 0.0

    win_starts, win_lens = _true_runs(profits > 0.0)
    if win_lens.size > 0:
        best_w = int(np.argmax(win_lens))
        win_time = int(win_lens[best_w])
        ws = int(win_starts[best_w])
        con_win_profit = float(np.sum(profits[ws : ws + win_time]))
    else:
        win_time = 0
        con_win_profit = 0.0

    loss_starts, loss_lens = _true_runs(profits <= 0.0)
    if loss_lens.size > 0:
        best_l = int(np.argmax(loss_lens))
        loss_time = int(loss_lens[best_l])
        ls = int(loss_starts[best_l])
        con_lose_loss = float(np.sum(profits[ls : ls + loss_time]))
    else:
        loss_time = 0
        con_lose_loss = 0.0

    capital = 500000
    cot_profit_ratio = con_win_profit / capital
    loss_profit_ratio = con_lose_loss / capital

    result = {
        "z值": z_score,
        "最大连续盈利交易次数": win_time,
        "最大连续亏损交易次数": loss_time,
        "最大连续盈利额": con_win_profit,
        "最大连续亏损额": con_lose_loss,
        "最大连续盈利（%）": cot_profit_ratio,
        "最大连续亏损（%）": loss_profit_ratio,
    }

    return result


def nomalize_val(val):
    if math.isnan(val):
        return 0
    else:
        return val


def extreme_trading(data, time_of_std=1):
    """
    极端交易分析
    """
    profits = np.asarray(data["profit"], dtype=np.float64)
    finite_profits = profits[~np.isnan(profits)]
    n = finite_profits.shape[0]
    std = float(np.std(finite_profits, ddof=1)) if n > 1 else np.nan
    pos_mask = profits > 0.0
    lose_mask = profits <= 0.0
    winamout = float(np.sum(profits[pos_mask]))
    loseamount = float(np.sum(profits[lose_mask]))
    trdnetprofit = winamout + loseamount
    avgprof = trdnetprofit / n if n > 0 else 0.0

    # 单笔盈利 + 标准差 / - 标准差
    sin_profit_plstd = avgprof + (std * time_of_std)
    sin_profit_mistd = avgprof - (std * time_of_std)

    if n > 0 and not math.isnan(std):
        extreme_mask = (profits > sin_profit_plstd) | (profits < sin_profit_mistd)
        extreme_num = int(np.count_nonzero(extreme_mask))
        extreme_profit = 0 if extreme_num == 0 else float(np.sum(profits[extreme_mask]))
    else:
        extreme_num = 0
        extreme_profit = 0

    result = {
        "1 Std. Deviation of Avg. Trade": nomalize_val(std),
        "单笔净利 +1倍标准差": nomalize_val(sin_profit_plstd),
        "单笔盈利 - 标准差": nomalize_val(sin_profit_mistd),
        "极端交易数量": extreme_num,
        "极端交易盈亏": extreme_profit,
    }
    return result


def average_profit(data):
    """
    连续交易分析之平均收益
    """
    profits = np.asarray(data["profit"], dtype=np.float64)
    win_mask = profits > 0.0
    lose_mask = profits <= 0.0

    w_starts, w_lens = _true_runs(win_mask)
    if w_lens.size > 0:
        w_sums = np.add.reduceat(np.where(win_mask, profits, 0.0), w_starts)
        max_w = int(np.max(w_lens))
        w_cnt = np.bincount(w_lens, minlength=max_w + 1)
        w_tot = np.bincount(w_lens, weights=w_sums, minlength=max_w + 1)
        w_nz = np.flatnonzero(w_cnt)
        number_win = Counter({int(k): int(w_cnt[k]) for k in w_nz})
        win_ss = pd.DataFrame(
            {0: w_tot[w_nz] / w_cnt[w_nz]}, index=[str(int(k)) for k in w_nz]
        )
    else:
        number_win = Counter()
        win_ss = pd.DataFrame(columns=[0])

    l_starts, l_lens = _true_runs(lose_mask)
    if l_lens.size > 0:
        l_sums = np.add.reduceat(np.where(lose_mask, profits, 0.0), l_starts)
        max_l = int(np.max(l_lens))
        l_cnt = np.bincount(l_lens, minlength=max_l + 1)
        l_tot = np.bincount(l_lens, weights=l_sums, minlength=max_l + 1)
        l_nz = np.flatnonzero(l_cnt)
        number_lose = Counter({int(k): int(l_cnt[k]) for k in l_nz})
        lose_ss = pd.DataFrame(
            {0: l_tot[l_nz] / l_cnt[l_nz]}, index=[str(int(k)) for k in l_nz]
        )
    else:
        number_lose = Counter()
        lose_ss = pd.DataFrame(columns=[0])

    result = {
        "连续盈利次数": number_win,
        "连续亏损次数": number_lose,
        "每个序列平均收益": win_ss,
        "每个序列平均亏损": lose_ss,
    }
    return result


def _stat_closes_by_period(df_closes: pd.DataFrame, period_series, capital) -> df:
    """Vectorized period aggregation shared by day/month/year close statistics."""
    work = pd.DataFrame(
        {
            "period": period_series,
            "profit": df_closes["profit"].to_numpy(dtype=np.float64, copy=False),
        }
    )
    profits = work["profit"].to_numpy()
    work["win"] = (profits > 0.0).astype(np.int64)
    work["times"] = 1
    work["gross_profit"] = np.where(profits > 0.0, profits, 0.0)
    work["gross_loss"] = np.where(profits < 0.0, profits, 0.0)

    profit = work.groupby("period", sort=True).sum()
    profit["win_rate"] = profit["win"] / profit["times"]
    profit["profit_ratio"] = profit["profit"] * 100.0 / capital
    profit.index.name = None
    res = profit[
        [
            "profit",
            "gross_profit",
            "gross_loss",
            "times",
            "win_rate",
            "profit_ratio",
        ]
    ]
    return res.iloc[::-1]


def stat_closes_by_day(df_closes: df, capital) -> df:
    """
    按天统计平仓数据
    """
    return _stat_closes_by_period(df_closes, df_closes["opentime"], capital)


def stat_closes_by_month(df_closes: df, capital) -> df:
    """
    按月统计平仓数据
    """
    months = pd.DatetimeIndex(df_closes["opentime"]).strftime("%Y/%m")
    return _stat_closes_by_period(df_closes, months, capital)


def stat_closes_by_year(df_closes: df, capital) -> df:
    """
    按年统计平仓数据
    """
    years = pd.DatetimeIndex(df_closes["opentime"]).strftime("%Y")
    return _stat_closes_by_period(df_closes, years, capital)


def time_analysis(df_closes: df) -> dict:
    """
    时间分析
    """
    work = df_closes.copy()

    def time_trans(x):
        d = x // (24 * 60)
        h = x % (24 * 60) // 60
        m = x % (24 * 60) % 60
        return str(d), str(h), str(m)

    # 转化为日，时，分
    trading_time = work["closebarno"].iloc[-1] * 5
    s_trading_time = time_trans(trading_time)

    # 策略运行时间
    str_time = (work["closebarno"] - work["openbarno"]).sum() * 5
    s_str_time = time_trans(str_time)
    # 比率
    porition = (str_time / trading_time * 100) if trading_time != 0 else 0.0

    # 最大空仓时间
    if len(work) > 1:
        empty_time = (work["openbarno"].shift(-1) - work["closebarno"]).max() * 5
    else:
        empty_time = 0
    s_empty_time = time_trans(empty_time)

    capital = 500000
    work["principal"] = (work["totalprofit"] + capital).shift(1)
    work["principal"] = work["principal"].fillna(value=capital)
    ret = work["profit"] / work["principal"]
    mar = 0
    rf = 0.02
    period = 240
    trade = work["closebarno"].iloc[-1] / 47
    factors = Calculate(ret, mar, rf, period, trade)

    single_drawdown_date = factors.single_maxdrawdown_time()
    signe_drawdown_date = parse(str(work["opentime"].iloc[single_drawdown_date]))

    # 最大回撤区间 (always (end_idx, start_idx))
    maxdrawdown_time = factors.maxDrawdown_time()

    # 回撤开始日期
    start_time = parse(str(work["opentime"].iloc[maxdrawdown_time[1]]))

    # 回撤结束日期
    end_time = parse(str(work["opentime"].iloc[maxdrawdown_time[0]]))

    # 最大损失日期
    loss_time_index = int(np.argmin(work["profit"].to_numpy()))
    loss_time = parse(str(work["opentime"].iloc[loss_time_index]))

    result = {
        "交易周期": "(%s)" % ",".join(s_trading_time),
        "策略运行时间": "(%s)" % ",".join(s_str_time),
        "策略运行时间%": porition,
        "最长空仓时间": "(%s)" % ",".join(s_empty_time),
        "策略最大回撤开始时间": start_time.strftime("%Y/%m/%d %H:%M"),
        "策略最大回撤结束时间": end_time.strftime("%Y/%m/%d %H:%M"),
        "单笔最大回撤时间": signe_drawdown_date.strftime("%Y/%m/%d %H:%M"),
        "平仓交易最大损失日期": loss_time.strftime("%Y/%m/%d %H:%M"),
    }

    return result


def ratio_calculate(data, after_merge, capital=500000, rf=0, period=240) -> dict:
    work = data.copy()
    work["principal"] = (work["totalprofit"] + capital).shift(1)
    work["principal"] = work["principal"].fillna(value=capital)
    ret = work["profit"] / work["principal"]
    mar = 0
    trade = work["closebarno"].iloc[-1] / 47
    factors = Calculate(ret, mar, rf, period, trade)
    # 潜在上涨比率
    potential_upside_ratio = factors.calculate_upside_ratio()
    # 夏普比率
    sharpe_ratio = factors.sharp_ratio()
    # 索提诺比率
    sortino_ratio = factors.sortion_ratio()
    # 卡尔马比率(Calmar Ratio)
    calmar_ratio = factors.calmar_ratio()
    # 斯特林比率
    sterling_ratio = factors.sterling_a_ratio()
    result1 = performance_summary(data, after_merge)
    # 净利/单笔最大亏损
    net_s_loss = result1.get("净利") / result1.get("单笔最大亏损")
    # 净利/单笔最大回撤
    net_s_drawdown = result1.get("净利") / factors.single_largest_maxdrawdown()
    # 净利/ 策略最大回撤
    net_strategy_drawdown = result1.get("净利") / factors.maxDrawdown()
    # 调整净利/单笔最大亏损
    adjust_s_loss = result1.get("调整净利") / result1.get("单笔最大亏损")
    # 调整净利/单笔最大回撤
    adjust_s_drawdown = result1.get("调整净利") / factors.single_largest_maxdrawdown()
    # 调整净利/ 策略最大回撤
    adjust_strategy_drawdown = result1.get("调整净利") / factors.maxDrawdown()

    result = {
        "潜在上涨比率": potential_upside_ratio,
        "夏普比率": sharpe_ratio,
        "索提诺比率": sortino_ratio,
        "卡尔马比率": calmar_ratio,
        "斯特林比率": sterling_ratio,
        "净利/单笔最大亏损": net_s_loss,
        "净利/单笔最大回撤": net_s_drawdown,
        "净利/ 策略最大回撤": net_strategy_drawdown,
        "调整净利/单笔最大亏损": adjust_s_loss,
        "调整净利/单笔最大回撤": adjust_s_drawdown,
        "调整净利/ 策略最大回撤": adjust_strategy_drawdown,
    }

    return result


def performance_summary(input_data, input_data1, capital=500000, rf=0.00, period=240):
    """
    绩效统计
    """
    work = input_data.copy()
    work["principal"] = (work["totalprofit"] + capital).shift(1)
    work["principal"] = work["principal"].fillna(value=capital)
    ret = work["profit"] / work["principal"]
    mar = 0
    trade = len(work)

    factors = Calculate(ret, mar, rf, period, trade)
    profits = work["profit"].to_numpy(dtype=np.float64, copy=False)
    pos_mask = profits >= 0.0
    neg_mask = profits < 0.0

    # 毛利 / 毛损 / 净利
    total_profit = float(np.sum(profits[pos_mask])) if profits.size else 0.0
    total_loss = float(np.sum(profits[neg_mask])) if profits.size else 0.0
    net_profit = total_profit + total_loss

    # 调整毛利 / 调整毛损 / 调整净利
    if len(input_data1) > 0:
        adj_profits = input_data1["profit"].to_numpy(
            dtype=np.float64, copy=False
        ) - input_data1["transaction_fee"].to_numpy(dtype=np.float64, copy=False)
        total_adjust_profit = float(np.sum(adj_profits[adj_profits >= 0.0]))
        total_adjust_loss = float(np.sum(adj_profits[adj_profits < 0.0]))
        adjust_net_profit = total_adjust_profit + total_adjust_loss
        paid_trading_fee = float(np.sum(input_data1["transaction_fee"].to_numpy()))
    else:
        total_adjust_profit = 0.0
        total_adjust_loss = 0.0
        adjust_net_profit = 0.0
        paid_trading_fee = 0.0

    # 盈利因子 / 调整盈利因子
    profit_factor = 0 if total_loss == 0 else np.abs(total_profit / total_loss)
    adjust_profit_factor = (
        0 if total_adjust_loss == 0 else np.abs(total_adjust_profit / total_adjust_loss)
    )
    max_holding_number = 1

    # 单笔最大亏损
    single_largest_loss = (
        0.0 if not np.any(neg_mask) else float(abs(np.min(profits[neg_mask])))
    )
    trading_loss = single_largest_loss
    trading_loss_rate = trading_loss / capital

    annual_ret = factors.get_annual_return()
    monthly_return = factors.monthly_return()
    monthly_average_return = factors.monthly_average_return()

    result = {
        "毛利": total_profit,
        "毛损": total_loss,
        "净利": net_profit,
        "调整毛利": total_adjust_profit,
        "调整毛损": total_adjust_loss,
        "调整净利": adjust_net_profit,
        "盈利因子": profit_factor,
        "调整盈利因子": adjust_profit_factor,
        "最大持有合约数量": max_holding_number,
        "已付手续费": paid_trading_fee,
        "单笔最大亏损": single_largest_loss,
        "平仓交易最大亏损": trading_loss,
        "平仓交易最大亏损比": trading_loss_rate,
        "年化收益率": annual_ret,
        "月化收益率": monthly_return,
        "月平均收益": monthly_average_return,
    }
    return result


def do_trading_analyze(df_closes, df_funds):
    profits = df_closes["profit"].to_numpy(dtype=np.float64, copy=False)
    win_mask = profits > 0.0
    lose_mask = profits <= 0.0
    valid_times = int(np.count_nonzero(~np.isnan(profits)))

    open_bars = df_closes["openbarno"].to_numpy(dtype=np.float64, copy=False)
    close_bars = df_closes["closebarno"].to_numpy(dtype=np.float64, copy=False)
    hold_bars = close_bars - open_bars

    totaltimes = int(profits.shape[0])
    wintimes = int(np.count_nonzero(win_mask))
    losetimes = int(np.count_nonzero(lose_mask))

    total_winbarcnts = float(np.sum(hold_bars[win_mask])) if wintimes > 0 else 0.0
    total_losebarcnts = float(np.sum(hold_bars[lose_mask])) if losetimes > 0 else 0.0

    total_fee = float(df_funds["fee"].iloc[-1]) if len(df_funds) > 0 else 0.0

    winamout = float(np.sum(profits[win_mask])) if wintimes > 0 else 0.0
    loseamount = float(np.sum(profits[lose_mask])) if losetimes > 0 else 0.0
    trdnetprofit = winamout + loseamount
    accnetprofit = trdnetprofit - total_fee
    winrate = (wintimes / totaltimes) if totaltimes > 0 else 0.0
    avgprof = (trdnetprofit / valid_times) if valid_times > 0 else 0.0
    avgprof_win = (winamout / wintimes) if wintimes > 0 else 0.0
    avgprof_lose = (loseamount / losetimes) if losetimes > 0 else 0.0
    winloseratio = abs(avgprof_win / avgprof_lose) if avgprof_lose != 0 else "N/A"

    largest_profit = float(np.max(profits[win_mask])) if wintimes > 0 else np.nan
    largest_loss = float(np.min(profits[lose_mask])) if losetimes > 0 else np.nan
    avgtrd_hold_bar = (float(np.sum(hold_bars)) / totaltimes) if totaltimes > 0 else 0.0

    if totaltimes > 1:
        gaps = open_bars[1:] - close_bars[:-1]
        valid_gaps = gaps[~np.isnan(gaps)]
        avgemphold_bar = float(np.sum(valid_gaps)) / totaltimes
    else:
        avgemphold_bar = 0.0

    if wintimes > 1:
        win_open = open_bars[win_mask]
        win_close = close_bars[win_mask]
        win_gaps = win_open[1:] - win_close[:-1]
        valid_wg = win_gaps[~np.isnan(win_gaps)]
        winempty_avgholdbar = float(np.sum(valid_wg)) / wintimes
    else:
        winempty_avgholdbar = 0.0

    if losetimes > 1:
        lose_open = open_bars[lose_mask]
        lose_close = close_bars[lose_mask]
        lose_gaps = lose_open[1:] - lose_close[:-1]
        valid_lg = lose_gaps[~np.isnan(lose_gaps)]
        lossempty_avgholdbar = float(np.sum(valid_lg)) / losetimes
    else:
        lossempty_avgholdbar = 0.0

    _, win_run_lens = _true_runs(win_mask)
    _, lose_run_lens = _true_runs(lose_mask)
    max_consecutive_wins = int(np.max(win_run_lens)) if win_run_lens.size else 0
    max_consecutive_loses = int(np.max(lose_run_lens)) if lose_run_lens.size else 0

    avg_bars_in_winner = total_winbarcnts / wintimes if wintimes > 0 else "N/A"
    avg_bars_in_loser = total_losebarcnts / losetimes if losetimes > 0 else "N/A"

    summary = dict()
    summary["交易总数量"] = totaltimes
    summary["盈利交易次数"] = wintimes
    summary["亏损交易次数"] = losetimes
    summary["毛盈利"] = float(winamout)
    summary["毛亏损"] = float(loseamount)
    summary["交易净盈亏"] = float(trdnetprofit)
    summary["% 胜率"] = winrate * 100
    summary["单次平均盈亏"] = avgprof
    summary["单次盈利均值"] = avgprof_win
    summary["单次亏损均值"] = avgprof_lose
    summary["% 单次盈亏均值比"] = winloseratio
    summary["最大连续盈利次数"] = max_consecutive_wins
    summary["最大连续亏损次数"] = max_consecutive_loses
    summary["盈利交易的平均持仓K线根数"] = avg_bars_in_winner
    summary["亏损交易的平均持仓K线根数"] = avg_bars_in_loser
    summary["账户净盈亏"] = 0 if valid_times == 0 else accnetprofit / valid_times
    summary["单笔最大盈利交易"] = largest_profit
    summary["单笔最大亏损交易"] = largest_loss
    summary["交易的平均持仓K线根数"] = avgtrd_hold_bar
    summary["平均空仓K线根数"] = avgemphold_bar
    summary["两笔盈利交易之间的平均空仓K线根数"] = winempty_avgholdbar
    summary["两笔亏损交易之间的平均空仓K线根数"] = lossempty_avgholdbar
    summary = pd.DataFrame([summary]).T
    summary = summary.reset_index()
    return summary


def trading_analyze(workbook: Workbook, df_closes, df_funds, capital=500000):
    """
    交易分析
    """
    res = average_profit(df_closes)
    rr = res.get("连续盈利次数")
    df = pd.DataFrame([rr]).T
    df.columns = ["连续次数"]
    df = df.reset_index()

    every_series_profit = res.get("每个序列平均收益")
    every_series_profit = every_series_profit.reset_index()
    df["index"] = df["index"].astype(int)
    every_series_profit["index"] = every_series_profit["index"].astype(int)
    f_result = df.merge(every_series_profit)
    f_result = f_result.sort_values("index")
    f_result.columns = ["连续次数", "出现次数", "每个序列平均收益"]

    rr_2 = res.get("连续亏损次数")
    df_2 = pd.DataFrame([rr_2]).T
    df_2.columns = ["连续次数"]
    df_2 = df_2.reset_index()

    every_series_loss = res.get("每个序列平均亏损")
    every_series_loss = every_series_loss.reset_index()
    df_2["index"] = df_2["index"].astype(int)
    every_series_loss["index"] = every_series_loss["index"].astype(int)
    f_2_result = df_2.merge(every_series_loss)
    f_2_result = f_2_result.sort_values("index")
    f_2_result.columns = ["连续次数", "出现次数", "每个序列平均亏损"]

    ssaa = 1000
    # 连续交易系列分析
    s = continue_trading_analysis(df_closes, ssaa)
    # 极端交易
    ss = extreme_trading(df_closes)
    extre_pro = ss.get("单笔净利 +1倍标准差")
    extre_los = ss.get("单笔盈利 - 标准差")
    profits = df_closes["profit"]
    data1 = df_closes[profits > extre_pro]
    data2 = df_closes[profits < extre_los]
    ss_1 = extreme_trading(data1)
    ss_2 = extreme_trading(data2)
    ss_1 = pd.DataFrame([ss_1]).T
    ss_2 = pd.DataFrame([ss_2]).T
    sss = pd.concat([ss_1, ss_2], axis=1)
    ss = pd.DataFrame([ss]).T
    sss = pd.concat([ss, sss], axis=1)
    sss.columns = ["总计", "极端盈利", "极端亏损"]

    title_format = workbook.add_format(
        {
            "font_size": 16,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    index_format = workbook.add_format(
        {
            "font_size": 12,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    value_format = workbook.add_format(
        {"align": "right", "valign": "vcenter"}  # 水平居中  # 垂直居中
    )

    date_format = workbook.add_format(
        {
            "num_format": "yyyy/mm/dd",
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )
    worksheet = workbook.add_worksheet("交易分析")

    trade_s = do_trading_analyze(df_closes, df_funds)
    direct_str = df_closes["direct"].astype(str)
    data_1 = df_closes[direct_str.str.contains("LONG", regex=False)]
    trade_s_long = do_trading_analyze(data_1, df_funds)
    data_2 = df_closes[direct_str.str.contains("SHORT", regex=False)]
    trade_s_short = do_trading_analyze(data_2, df_funds)
    trade_s = trade_s.merge(trade_s_long, how="inner", on="index")
    trade_s = trade_s.merge(trade_s_short, how="inner", on="index")
    trade_s.columns = ["类别", "所有交易", "多头", "空头"]
    trade_s.fillna(value=0, inplace=True)

    worksheet.write_row("A1", ["总体交易分析"], title_format)
    worksheet.write_row("B3", ["所有交易", "多头交易", "空头交易"], index_format)
    worksheet.write_column("A4", trade_s["类别"], index_format)
    worksheet.write_column("B4", trade_s["所有交易"], value_format)
    worksheet.write_column("C4", trade_s["多头"], value_format)
    worksheet.write_column("D4", trade_s["空头"], value_format)

    worksheet.write_row("A28", ["极端交易"], title_format)
    worksheet.write_row("B30", ["总计", "极端盈利", "极端亏损"], index_format)
    worksheet.write_column("A31", sss.index, index_format)
    worksheet.write_column("B31", sss["总计"], value_format)
    worksheet.write_column("C31", sss["极端盈利"], value_format)
    worksheet.write_column("D31", sss["极端亏损"], value_format)

    worksheet.write_row("A38", ["连续交易系列分析"], title_format)
    worksheet.write_column("A40", s.keys(), index_format)
    worksheet.write_column("B40", s.values(), value_format)

    worksheet.write_row("A49", ["连续交易系列统计"], title_format)
    worksheet.write_row(
        "A51", ["连续盈利次数", "出现次数", "每个序列的平均收益"], index_format
    )
    worksheet.write_column("A52", f_result["连续次数"], value_format)
    worksheet.write_column("B52", f_result["出现次数"], value_format)
    worksheet.write_column("C52", f_result["每个序列平均收益"], value_format)

    win_cnt = len(f_result)
    next_row = win_cnt + 52
    worksheet.write_row(
        "A%d" % next_row,
        ["连续亏损次数", "出现次数", "每个序列的平均亏损"],
        index_format,
    )
    worksheet.write_column("A%d" % (next_row + 1), f_2_result["连续次数"], value_format)
    worksheet.write_column("B%d" % (next_row + 1), f_2_result["出现次数"], value_format)
    worksheet.write_column(
        "C%d" % (next_row + 1), f_2_result["每个序列平均亏损"], value_format
    )

    # 这里开始画图
    next_row += len(f_2_result) + 3
    worksheet.write_row("A%d" % next_row, ["全部交易"], title_format)
    chart_col = workbook.add_chart({"type": "scatter"})
    length = len(df_closes)
    sheetName = "交易列表"
    chart_col.add_series(
        {
            "name": "收益分布",
            "categories": "=%s!$A$4:$A$%s" % (sheetName, length + 3),
            "values": "=%s!$J$4:$J$%s" % (sheetName, length + 3),
            "marker": {"type": "circle", "size": 3},
        }
    )
    chart_col.set_title({"name": "收益分布"})
    worksheet.insert_chart("A%d" % (next_row + 2), chart_col)

    next_row += 30
    worksheet.write_row("A%d" % next_row, ["潜在盈利"], title_format)
    chart_col = workbook.add_chart({"type": "scatter"})
    length = len(df_closes)
    sheetName = "交易列表"
    chart_col.add_series(
        {
            "name": "潜在盈利",
            "categories": "=%s!$A$4:$A$%s" % (sheetName, length + 3),
            "values": "=%s!$N$4:$N$%s" % (sheetName, length + 3),
            "marker": {
                "type": "diamond",
                "size": 3,
                "border": {"color": "red"},
                "fill": {"color": "red"},
            },
        }
    )
    chart_col.set_title({"name": "潜在盈利"})
    worksheet.insert_chart("A%d" % (next_row + 2), chart_col)

    next_row += 30
    worksheet.write_row("A%d" % next_row, ["潜在亏损"], title_format)
    chart_col = workbook.add_chart({"type": "scatter"})
    length = len(df_closes)
    sheetName = "交易列表"
    chart_col.add_series(
        {
            "name": "潜在亏损",
            "categories": "=%s!$A$4:$A$%s" % (sheetName, length + 3),
            "values": "=%s!$P$4:$P$%s" % (sheetName, length + 3),
            "marker": {
                "type": "triangle",
                "size": 3,
                "border": {"color": "green"},
                "fill": {"color": "green"},
            },
        }
    )
    chart_col.set_title({"name": "潜在亏损"})
    worksheet.insert_chart("A%d" % (next_row + 2), chart_col)

    # 周期分析
    worksheet = workbook.add_worksheet("周期分析")

    closes_period = df_closes.copy()
    closes_period["opentime"] = pd.to_datetime(
        (closes_period["opentime"] // 10000).astype(int).astype(str),
        format="%Y%m%d",
    )
    res = stat_closes_by_day(closes_period, capital)
    worksheet.write_row("A1", ["日度绩效分析"], title_format)
    worksheet.write_row(
        "A3",
        ["期间", "盈利(¤)", "盈利(%)", "毛利", "毛损", "交易次数", "胜率(%)"],
        index_format,
    )
    worksheet.write_column("A4", res.index, date_format)
    worksheet.write_column("B4", res["profit"], value_format)
    worksheet.write_column("C4", res["profit_ratio"], value_format)
    worksheet.write_column("D4", res["gross_profit"], value_format)
    worksheet.write_column("E4", res["gross_loss"], value_format)
    worksheet.write_column("F4", res["times"], value_format)
    worksheet.write_column("G4", res["win_rate"] * 100, value_format)

    next_row = 5 + len(res)
    res = stat_closes_by_month(closes_period, capital)
    worksheet.write_row("A%d" % (next_row + 1), ["月度绩效分析"], title_format)
    worksheet.write_row(
        "A%d" % (next_row + 3),
        ["期间", "盈利(¤)", "盈利(%)", "毛利", "毛损", "交易次数", "胜率(%)"],
        index_format,
    )
    worksheet.write_column("A%d" % (next_row + 4), res.index, index_format)
    worksheet.write_column("B%d" % (next_row + 4), res["profit"], value_format)
    worksheet.write_column("C%d" % (next_row + 4), res["profit_ratio"], value_format)
    worksheet.write_column("D%d" % (next_row + 4), res["gross_profit"], value_format)
    worksheet.write_column("E%d" % (next_row + 4), res["gross_loss"], value_format)
    worksheet.write_column("F%d" % (next_row + 4), res["times"], value_format)
    worksheet.write_column("G%d" % (next_row + 4), res["win_rate"] * 100, value_format)

    next_row = next_row + 4 + len(res)
    res = stat_closes_by_year(closes_period, capital)
    worksheet.write_row("A%d" % (next_row + 1), ["年度绩效分析"], title_format)
    worksheet.write_row(
        "A%d" % (next_row + 3),
        ["期间", "盈利(¤)", "盈利(%)", "毛利", "毛损", "交易次数", "胜率(%)"],
        index_format,
    )
    worksheet.write_column("A%d" % (next_row + 4), res.index, index_format)
    worksheet.write_column("B%d" % (next_row + 4), res["profit"], value_format)
    worksheet.write_column("C%d" % (next_row + 4), res["profit_ratio"], value_format)
    worksheet.write_column("D%d" % (next_row + 4), res["gross_profit"], value_format)
    worksheet.write_column("E%d" % (next_row + 4), res["gross_loss"], value_format)
    worksheet.write_column("F%d" % (next_row + 4), res["times"], value_format)
    worksheet.write_column("G%d" % (next_row + 4), res["win_rate"] * 100, value_format)


def strategy_analyze(
    workbook: Workbook, df_closes, df_trades, capital, rf=0.0, period=240
):
    """
    策略分析
    """
    actions = df_trades["action"].astype(str)
    # 截取开仓明细
    data1_open = df_trades[actions.str.contains("OPEN", regex=False)].reset_index(
        drop=True
    )
    # 截取平仓明细
    data1_close = df_trades[actions.str.contains("CLOSE", regex=False)].reset_index(
        drop=True
    )

    # 将平仓明细字段重命名，并跟开仓明细合并成一个大表
    data1_close = data1_close.rename(
        columns={
            "code": "code_1",
            "time": "time_1",
            "direct": "direct_1",
            "action": "action_1",
            "price": "price_1",
            "qty": "qty_1",
            "tag": "tag_1",
            "fee": "fee_1",
        }
    )

    new_data = pd.concat([data1_open, data1_close], axis=1)
    new_data = new_data.dropna()
    new_data = new_data.drop(columns=["code_1", "qty_1"])

    # 计算开仓平仓手续费
    new_data["transaction_fee"] = new_data["fee"] + new_data["fee_1"]
    clean_data = new_data[["time", "transaction_fee"]]
    clean_data = clean_data.rename(columns={"time": "opentime"})

    # 合并数据
    after_merge = pd.merge(df_closes, clean_data, how="inner", on="opentime")

    direct_closes = df_closes["direct"].astype(str)
    direct_merge = after_merge["direct"].astype(str)
    data_long = df_closes[direct_closes.str.contains("LONG", regex=False)].reset_index(
        drop=True
    )
    after_merge_long = after_merge[
        direct_merge.str.contains("LONG", regex=False)
    ].reset_index(drop=True)
    data_short = df_closes[
        direct_closes.str.contains("SHORT", regex=False)
    ].reset_index(drop=True)
    after_merge_short = after_merge[
        direct_merge.str.contains("SHORT", regex=False)
    ].reset_index(drop=True)

    # 全部平仓明细进行绩效分析
    result1 = performance_summary(
        df_closes, after_merge, capital=capital, rf=rf, period=period
    )
    # 做多平仓明细进行绩效分析
    result1_2 = performance_summary(
        data_long, after_merge_long, capital=capital, rf=rf, period=period
    )
    # 做空平仓明细进行绩效分析
    result1_3 = performance_summary(
        data_short, after_merge_short, capital=capital, rf=rf, period=period
    )
    # 绩效比率计算
    result2 = ratio_calculate(
        df_closes, after_merge, capital=capital, rf=rf, period=period
    )
    # 时间分析
    result3 = time_analysis(df_closes)

    result1 = pd.DataFrame(pd.Series(result1), columns=["所有交易"])
    result1 = result1.reset_index().rename(columns={"index": "策略绩效概要"})

    result1_2 = pd.DataFrame(pd.Series(result1_2), columns=["多头交易"])
    result1_2 = result1_2.reset_index().rename(columns={"index": "策略绩效概要"})

    result1_3 = pd.DataFrame(pd.Series(result1_3), columns=["空头交易"])
    result1_3 = result1_3.reset_index().rename(columns={"index": "策略绩效概要"})

    result1 = result1.merge(result1_2, how="inner", on="策略绩效概要")
    result1 = result1.merge(result1_3, how="inner", on="策略绩效概要")

    sheetName = "策略分析"
    worksheet = workbook.add_worksheet(sheetName)

    title_format = workbook.add_format(
        {
            "font_size": 16,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    index_format = workbook.add_format(
        {
            "font_size": 12,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    value_format = workbook.add_format(
        {"align": "right", "valign": "vcenter"}  # 水平居中  # 垂直居中
    )
    result1.fillna(value=0, inplace=True)
    worksheet.write_row("A1", ["策略绩效概要"], title_format)
    worksheet.write_row("B3", ["所有交易", "多头交易", "空头交易"], index_format)
    worksheet.write_column("A4", result1["策略绩效概要"], index_format)
    worksheet.write_column("B4", result1["所有交易"], value_format)
    worksheet.write_column("C4", result1["多头交易"], value_format)
    worksheet.write_column("D4", result1["空头交易"], value_format)

    worksheet.write_row("A22", ["绩效比率"], title_format)
    worksheet.write_column("A24", result2.keys(), index_format)
    worksheet.write_column("B24", result2.values(), value_format)

    worksheet.write_row("A37", ["时间分析"], title_format)
    worksheet.write_column("A39", result3.keys(), index_format)
    worksheet.write_column("B39", result3.values(), value_format)

    # 这里开始画图
    worksheet.write_row("A49", ["详细权益曲线"], title_format)
    chart_col = workbook.add_chart({"type": "line"})
    length = len(df_closes)
    sheetName = "交易列表"
    chart_col.add_series(
        {
            "name": "详细权益曲线",
            "categories": "=%s!$G$4:$G$%s" % (sheetName, length + 3),
            "values": "=%s!$R$4:$R$%s" % (sheetName, length + 3),
            "line": {"color": "red", "width": 1},
        }
    )
    chart_col.set_title({"name": "详细权益曲线"})
    worksheet.insert_chart("A51", chart_col)

    worksheet.write_row("A79", ["详细权益曲线及潜在亏损"], title_format)
    chart_col = workbook.add_chart({"type": "line"})
    chart_col.add_series(
        {
            "name": "权益曲线",
            "categories": "=%s!$G$4:$G$%s" % (sheetName, length + 3),
            "values": "=%s!$R$4:$R$%s" % (sheetName, length + 3),
            "line": {"color": "red", "width": 1},
        }
    )
    chart_col.add_series(
        {
            "name": "潜在亏损",
            "categories": "=%s!$G$4:$G$%s" % (sheetName, length + 3),
            "values": "=%s!$P$4:$P$%s" % (sheetName, length + 3),
            "line": {"color": "green", "width": 1},
        }
    )
    chart_col.set_title({"name": "详细权益曲线及潜在亏损"})
    worksheet.insert_chart("A81", chart_col)

    worksheet.write_row("A109", ["潜在盈利与亏损"], title_format)
    chart_col = workbook.add_chart({"type": "line"})
    chart_col.add_series(
        {
            "name": "潜在盈利",
            "categories": "=%s!$G$4:$G$%s" % (sheetName, length + 3),
            "values": "=%s!$N$4:$N$%s" % (sheetName, length + 3),
            "line": {"color": "red", "width": 1},
        }
    )
    chart_col.add_series(
        {
            "name": "潜在亏损",
            "categories": "=%s!$G$4:$G$%s" % (sheetName, length + 3),
            "values": "=%s!$P$4:$P$%s" % (sheetName, length + 3),
            "line": {"color": "green", "width": 1},
        }
    )
    chart_col.set_title({"name": "潜在盈利与亏损"})
    worksheet.insert_chart("A111", chart_col)


def output_closes(workbook: Workbook, df_closes: df, capital=500000):
    df_closes = df_closes.copy()
    worksheet = workbook.add_worksheet("交易列表")
    title_format = workbook.add_format(
        {
            "font_size": 16,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    index_format = workbook.add_format(
        {
            "font_size": 12,
            "bold": True,
            "align": "left",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    value_format = workbook.add_format(
        {"align": "right", "valign": "vcenter"}  # 水平居中  # 垂直居中
    )

    time_format = workbook.add_format(
        {
            "num_format": "yyyy/mm/dd HH:MM",
            "align": "right",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )

    df_closes["entrytime"] = pd.to_datetime(
        df_closes["opentime"].astype(str), format="%Y%m%d%H%M"
    )
    df_closes["exittime"] = pd.to_datetime(
        df_closes["closetime"].astype(str), format="%Y%m%d%H%M"
    )

    worksheet.write_row("A1", ["交易列表"], title_format)
    worksheet.write_row(
        "A3",
        [
            "编号",
            "代码",
            "方向",
            "进场时间",
            "进场价格",
            "进场标记",
            "出场时间",
            "出场价格",
            "出场标记",
            "盈利¤",
            "盈利%",
            "累计盈利¤",
            "累计盈利%",
            "潜在盈利¤",
            "潜在盈利%",
            "潜在亏损¤",
            "潜在亏损%",
            "累计权益",
        ],
        index_format,
    )
    df_closes["profit_ratio"] = df_closes["profit"] * 100 / capital
    df_closes["total_profit_ratio"] = df_closes["totalprofit"] * 100 / capital
    df_closes["max_profit_ratio"] = df_closes["maxprofit"] * 100 / capital
    df_closes["max_loss_ratio"] = df_closes["maxloss"] * 100 / capital

    worksheet.write_column("A4", df_closes.index + 1, value_format)
    worksheet.write_column("B4", df_closes["code"], value_format)
    worksheet.write_column("C4", df_closes["direct"], value_format)
    worksheet.write_column("D4", df_closes["entrytime"], time_format)
    worksheet.write_column("E4", df_closes["openprice"], value_format)
    ay = df_closes["entertag"].map(
        lambda x: x if isinstance(x, str) else ("" if pd.isna(x) else x)
    )
    worksheet.write_column("F4", ay, value_format)
    worksheet.write_column("G4", df_closes["exittime"], time_format)
    worksheet.write_column("H4", df_closes["closeprice"], value_format)
    ay = df_closes["exittag"].map(
        lambda x: x if isinstance(x, str) else ("" if pd.isna(x) else x)
    )
    worksheet.write_column("I4", ay, value_format)

    worksheet.write_column("J4", df_closes["profit"], value_format)
    worksheet.write_column("K4", df_closes["profit_ratio"], value_format)
    worksheet.write_column("L4", df_closes["totalprofit"], value_format)
    worksheet.write_column("M4", df_closes["total_profit_ratio"], value_format)
    worksheet.write_column("N4", df_closes["maxprofit"], value_format)
    worksheet.write_column("O4", df_closes["max_profit_ratio"], value_format)
    worksheet.write_column("P4", df_closes["maxloss"], value_format)
    worksheet.write_column("Q4", df_closes["max_loss_ratio"], value_format)
    worksheet.write_column("R4", df_closes["totalprofit"] + capital, value_format)


def summary_analyze(df_funds: df, capital=5000000, rf=0, period=240) -> dict:
    """
    概要分析
    """
    m = _compute_fund_metrics(df_funds, capital=capital, rf=rf, period=period)
    return {
        "days": m["days"],
        "total_return": m["total_return"],
        "annual_return": m["annual_return"],
        "win_rate": m["win_rate"],
        "max_falldown": m["max_falldown"],
        "max_profratio": m["max_profratio"],
        "std": m["std"],
        "down_std": m["down_std"],
        "sharpe_ratio": m["sharpe_ratio"],
        "sortino_ratio": m["sortino_ratio"],
        "calmar_ratio": m["calmar_ratio"],
    }


def funds_analyze(workbook: Workbook, df_funds: df, capital=5000000, rf=0, period=240):
    """
    逐日资金分析
    """
    m = _compute_fund_metrics(df_funds, capital=capital, rf=rf, period=period)
    days = m["days"]
    init_capital = m["init_capital"]
    ayBal = m["ayBal"]
    ayPreBal = m["ayPreBal"]
    ayNetVals = m["ayNetVals"]
    ayDailyReturn = m["ayDailyReturn"]

    # 输出到excel
    sheetName = "逐日绩效概览"
    worksheet = workbook.add_worksheet(sheetName)

    #   设置合并单元格及格式   #
    # ~~~~~~ 写入数据 ~~~~~~ #
    title_format = workbook.add_format(
        {
            "bold": True,
            "border": 1,
            "align": "center",  # 水平居中
            "valign": "vcenter",  # 垂直居中
            "fg_color": "#bcbcbc",
        }
    )
    fund_data_format = workbook.add_format(
        {
            "border": 1,
            "align": "right",
            "valign": "vcenter",
        }  # 右对齐  # 垂直居中
    )

    fund_data_format_2 = workbook.add_format(
        {
            "border": 1,
            "align": "right",  # 右对齐
            "valign": "vcenter",  # 垂直居中
            "num_format": "0.00",
        }
    )

    fund_data_format_3 = workbook.add_format(
        {
            "border": 1,
            "align": "right",  # 右对齐
            "valign": "vcenter",  # 垂直居中
            "num_format": "0.000",
        }
    )

    fund_data_format_4 = workbook.add_format(
        {
            "border": 1,
            "align": "right",  # 右对齐
            "valign": "vcenter",  # 垂直居中
            "num_format": "0.0000",
        }
    )

    merge_format = workbook.add_format(
        {
            "font_size": 16,
            "bold": True,
            "align": "center",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )
    indicator_format = workbook.add_format(
        {
            "font_size": 12,
            "bold": True,
            "align": "center",  # 水平居中
            "valign": "vcenter",  # 垂直居中
        }
    )
    worksheet.merge_range("A1:D1", "收益率统计指标", merge_format)
    worksheet.merge_range("E1:H1", "风险统计指标", merge_format)
    worksheet.merge_range("I1:K1", "综合指标", merge_format)

    key_indicator = [
        "交易天数",
        "累积收益（%）",
        "年化收益率（%）",
        "胜率（%）",
        "最大回撤（%）",
        "最大上涨（%）",
        "标准差（%）",
        "下行波动率（%）",
        "Sharpe比率",
        "Sortino比率",
        "Calmar比率",
    ]
    key_data = [
        m["total_return"],
        m["annual_return"],
        m["win_rate"],
        m["max_falldown"],
        m["max_profratio"],
        m["std"],
        m["down_std"],
        m["sharpe_ratio"],
        m["sortino_ratio"],
        m["calmar_ratio"],
    ]
    worksheet.write_row("A2", key_indicator, indicator_format)
    worksheet.write_column("A3", [days], fund_data_format)
    worksheet.write_row("B3", key_data, fund_data_format_3)

    #   画图   #
    chart_col = workbook.add_chart({"type": "line"})
    length = days
    chart_col.add_series(  # 给图表设置格式，填充内容
        {
            "name": "=逐日绩效分析!$B$1",
            "categories": "=逐日绩效分析!$A$3:$A$%d" % (length + 2),
            "values": "=逐日绩效分析!$G$3:$G$%d" % (length + 2),
            "line": {"color": "blue", "width": 1},
        }
    )
    chart_col.set_title({"name": "累计净值"})
    worksheet.insert_chart("A8", chart_col)

    #  准备第二张表格  #
    sheetName = "逐日绩效分析"
    worksheet = workbook.add_worksheet(sheetName)
    title_format2 = workbook.add_format(
        {
            "border": 1,
            "align": "center",  # 水平居中
            "valign": "vcenter",  # 垂直居中
            "fg_color": "#D3D3D3",
            "text_wrap": 1,
        }
    )
    worksheet.merge_range("A1:A2", "日期", title_format2)
    worksheet.merge_range("B1:B2", "统计时间", title_format2)
    worksheet.merge_range("C1:C2", "初始资金", title_format2)
    worksheet.merge_range("D1:D2", "出入金", title_format2)
    worksheet.merge_range("E1:E2", "当前权益", title_format2)
    worksheet.merge_range("F1:F2", "累计盈亏", title_format2)
    worksheet.merge_range("G1:G2", "累计净值", title_format2)
    worksheet.merge_range("H1:I1", "当日盈亏", title_format2)
    indicator = ["数值", "比例"]
    worksheet.write_row("H2", indicator, title_format2)
    worksheet.merge_range("J1:J2", "峰值", title_format2)
    worksheet.merge_range("K1:K2", "当日累计回撤", title_format2)
    worksheet.merge_range("L1:L2", "历史最大累计回撤", title_format2)
    worksheet.merge_range("M1:M2", "最大单日回撤", title_format2)
    worksheet.merge_range("N1:N2", "衰落时间", title_format2)

    #  写入内容  #
    profit_format = workbook.add_format(
        {
            "border": 1,
            "align": "right",  # 靠右
            "valign": "vcenter",  # 垂直居中
            "fg_color": "#FAFAD2",
            "num_format": "0.00",
        }
    )

    percent_format = workbook.add_format(
        {
            "border": 1,
            "align": "right",  # 右对齐
            "valign": "vcenter",  # 垂直居中
            "num_format": "0.00%",
        }
    )

    date_format = workbook.add_format(
        {
            "num_format": "yyyy/mm/dd",
            "border": 1,
            "align": "right",  # 右对齐
            "valign": "vcenter",  # 垂直居中
        }
    )

    date_str = df_funds["date"].astype(str)
    ayDates = date_str.str[:4] + "/" + date_str.str[4:6] + "/" + date_str.str[6:8]
    worksheet.write_column("A3", ayDates, date_format)
    worksheet.write_column("B3", range(len(df_funds)), fund_data_format)
    initial = np.full(days, init_capital, dtype=np.float64)
    worksheet.write_column("C3", initial, fund_data_format)
    worksheet.write_column("D3", "/", fund_data_format)
    worksheet.write_column("E3", ayBal, fund_data_format)
    worksheet.write_column("F3", ayBal - init_capital, fund_data_format_2)
    worksheet.write_column("G3", ayNetVals, fund_data_format_4)
    worksheet.write_column("H3", ayBal - ayPreBal, profit_format)
    worksheet.write_column("I3", ayDailyReturn, percent_format)
    #  计算峰值 (reuse single maximum.accumulate)
    upper = np.maximum.accumulate(ayNetVals)
    worksheet.write_column("J3", upper, fund_data_format_4)
    #  回撤指标
    with np.errstate(divide="ignore", invalid="ignore"):
        temp = np.where(upper != 0.0, 1.0 - ayNetVals / upper, 0.0)
    worksheet.write_column("K3", temp, percent_format)
    worksheet.write_column("L3", np.maximum.accumulate(temp), percent_format)
    worksheet.write_column("M3", np.minimum.accumulate(ayDailyReturn), percent_format)
    #  向量化衰落时间
    if days > 0:
        is_new_peak = np.empty(days, dtype=np.bool_)
        is_new_peak[0] = True
        if days > 1:
            is_new_peak[1:] = upper[1:] > upper[:-1]
        idx_arr = np.arange(days, dtype=np.int64)
        last_peak_idx = np.maximum.accumulate(np.where(is_new_peak, idx_arr, 0))
        down_time = idx_arr - last_peak_idx
    else:
        down_time = np.empty(0, dtype=np.int64)
    worksheet.write_column("N3", down_time, fund_data_format)


class WtBtAnalyst:
    def __init__(self):
        self.__strategies__ = dict()
        return

    def add_strategy(
        self,
        sname: str,
        folder: str,
        init_capital: float,
        rf: float = 0.02,
        annual_trading_days: int = 240,
    ):
        self.__strategies__[sname] = {
            "folder": folder,
            "cap": init_capital,
            "rf": rf,
            "atd": annual_trading_days,
        }

    def run_new(self, outFileName: str = ""):
        if len(self.__strategies__.keys()) == 0:
            raise Exception("strategies is empty")
        if not _HAS_XLSXWRITER:
            raise ImportError(
                "xlsxwriter is required for Excel report export in WtBtAnalyst.run_new()."
            )

        for sname in self.__strategies__:
            sInfo = self.__strategies__[sname]
            folder = sInfo["folder"]
            print("start PnL analyzing for strategy %s……" % (sname))

            df_funds = pd.read_csv(os.path.join(folder, "funds.csv"))
            df_closes = pd.read_csv(os.path.join(folder, "closes.csv"))
            df_trades = pd.read_csv(os.path.join(folder, "trades.csv"))

            if len(outFileName) == 0:
                outFileName = "Strategy[%s]_PnLAnalyzing_%s_%s.xlsx" % (
                    sname,
                    df_funds["date"].iloc[0],
                    df_funds["date"].iloc[-1],
                )

            workbook = Workbook(outFileName)
            init_capital = sInfo["cap"]
            annual_days = sInfo["atd"]
            rf = sInfo["rf"]

            strategy_analyze(
                workbook,
                df_closes.copy(),
                df_trades.copy(),
                capital=init_capital,
                rf=rf,
                period=annual_days,
            )
            output_closes(workbook, df_closes.copy(), capital=init_capital)
            trading_analyze(
                workbook,
                df_closes.copy(),
                df_funds.copy(),
                capital=init_capital,
            )
            funds_analyze(
                workbook,
                df_funds.copy(),
                capital=init_capital,
                rf=rf,
                period=annual_days,
            )
            workbook.close()

            print("PnL analyzing of strategy %s done" % (sname))

    def run(self, outFileName: str = ""):
        if len(self.__strategies__.keys()) == 0:
            raise Exception("strategies is empty")
        if not _HAS_XLSXWRITER:
            raise ImportError(
                "xlsxwriter is required for Excel report export in WtBtAnalyst.run()."
            )

        for sname in self.__strategies__:
            sInfo = self.__strategies__[sname]
            folder = sInfo["folder"]
            print("start PnL analyzing for strategy %s……" % (sname))

            df_funds = pd.read_csv(os.path.join(folder, "funds.csv"))
            print("fund logs loaded……")

            init_capital = sInfo["cap"]
            annual_days = sInfo["atd"]
            rf = sInfo["rf"]

            if len(outFileName) == 0:
                outFileName = "Strategy[%s]_PnLAnalyzing_%s_%s.xlsx" % (
                    sname,
                    df_funds["date"].iloc[0],
                    df_funds["date"].iloc[-1],
                )
            workbook = Workbook(outFileName)
            funds_analyze(
                workbook,
                df_funds,
                capital=init_capital,
                rf=rf,
                period=annual_days,
            )
            workbook.close()

            print("PnL analyzing of strategy %s done" % (sname))

    def run_simple(self):
        if len(self.__strategies__.keys()) == 0:
            raise Exception("strategies is empty")

        for sname in self.__strategies__:
            sInfo = self.__strategies__[sname]
            folder = sInfo["folder"]

            df_funds = pd.read_csv(os.path.join(folder, "funds.csv"))

            init_capital = sInfo["cap"]
            annual_days = sInfo["atd"]
            rf = sInfo["rf"]

            filename = os.path.join(folder, "summary.json")
            sumObj = summary_analyze(
                df_funds, capital=init_capital, rf=rf, period=annual_days
            )
            sumObj["name"] = sname
            with open(filename, "w", encoding="utf-8") as f:
                f.write(json.dumps(sumObj, indent=4, ensure_ascii=True))
