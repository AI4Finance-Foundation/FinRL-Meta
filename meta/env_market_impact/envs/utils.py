import logging
import sys

import numpy as np
import pandas as pd


def get_logger():
    logger = logging.getLogger("env_market_impact")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[%(asctime)s] - %(filename)s:%(lineno)d - [%(levelname)s]: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def rolling_sharpe(returns, window: int = 252, min_periods: int = 180):
    """Compute rolling annualized Sharpe ratio in O(T) vectorized NumPy.

    Uses centered prefix sums with an automatic condition-number guard that
    falls back to exact two-pass variance on ill-conditioned or near-constant
    windows, preserving exact ``ddof=1`` and zero-std semantics while matching
    pandas ``Series.rolling().apply`` output without catastrophic cancellation.

    Parameters
    ----------
    returns : array-like
        Daily return series.
    window : int
        Rolling window size in trading days.
    min_periods : int
        Minimum observations required for a valid value.

    Returns
    -------
    pd.Series
        Rolling annualized Sharpe ratio.
    """
    is_series = isinstance(returns, pd.Series)
    if is_series:
        arr = returns.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(returns, dtype=np.float64)

    if window < 0:
        raise ValueError("window must be non-negative")
    if min_periods is None:
        min_periods = window
    if min_periods > window:
        raise ValueError(f"min_periods {min_periods} must be <= window {window}")

    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or window == 0 or min_periods > n or window == 1:
        return (
            pd.Series(out, index=returns.index, name=returns.name)
            if is_series
            else pd.Series(out, dtype=np.float64)
        )

    sqrt252 = 252.0**0.5
    w = window
    req = min_periods if min_periods > 1 else 2

    if bool(np.isfinite(arr).all()):
        if n >= req:
            mu0 = float(arr.mean())
            if float(arr.min()) == float(arr.max()):
                out[req - 1 :] = 0.0
            else:
                y = np.empty(n, dtype=np.float64)
                np.subtract(arr, mu0, out=y)
                cs1 = np.empty(n + 1, dtype=np.float64)
                cs2 = np.empty(n + 1, dtype=np.float64)
                cs1[0] = 0.0
                cs2[0] = 0.0
                np.cumsum(y, out=cs1[1:])
                np.multiply(y, y, out=y)
                np.cumsum(y, out=cs2[1:])
                del y

                m = n - req + 1
                n_lead = min(w - req, m)
                n_full = m - n_lead

                if n_lead > 0:
                    lead_cnt = np.arange(req, req + n_lead, dtype=np.float64)
                    s1_l = cs1[req : req + n_lead]
                    s2_l = cs2[req : req + n_lead]
                    y_mean_l = s1_l / lead_cnt
                    var_num_l = s2_l - s1_l * y_mean_l
                    std_l = np.sqrt(np.maximum(var_num_l, 0.0) / (lead_cnt - 1.0))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        res_l = ((y_mean_l + mu0) * sqrt252) / std_l
                    bad_l = (var_num_l < 0.0) | (
                        (s2_l > 0.0) & (var_num_l <= 1e-8 * s2_l)
                    )
                    if bad_l.any():
                        for idx in np.flatnonzero(bad_l):
                            seg = arr[: int(idx) + req]
                            if float(seg.min()) == float(seg.max()):
                                res_l[idx] = 0.0
                            else:
                                s_val = float(np.std(seg, ddof=1))
                                res_l[idx] = (
                                    (float(np.mean(seg)) * sqrt252 / s_val)
                                    if s_val != 0.0
                                    else 0.0
                                )
                    res_l[std_l == 0.0] = 0.0
                    out[req - 1 : req - 1 + n_lead] = res_l

                if n_full > 0:
                    b1 = np.empty(n_full, dtype=np.float64)
                    b2 = np.empty(n_full, dtype=np.float64)
                    b3 = np.empty(n_full, dtype=np.float64)
                    np.subtract(cs1[w : w + n_full], cs1[0:n_full], out=b1)
                    np.subtract(cs2[w : w + n_full], cs2[0:n_full], out=b2)
                    np.multiply(b1, 1.0 / w, out=b3)
                    np.multiply(b1, b3, out=b1)
                    np.subtract(b2, b1, out=b1)  # var_num
                    bad_f = (b1 < 0.0) | ((b2 > 0.0) & (b1 <= 1e-8 * b2))
                    np.maximum(b1, 0.0, out=b1)
                    np.multiply(b1, 1.0 / (w - 1.0), out=b1)
                    np.sqrt(b1, out=b1)  # std_f
                    np.add(b3, mu0, out=b3)
                    np.multiply(b3, sqrt252, out=b3)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        np.divide(b3, b1, out=b3)
                    b3[b1 == 0.0] = 0.0
                    if bad_f.any():
                        if float(arr.min()) == float(arr.max()):
                            b3[bad_f] = 0.0
                        else:
                            for idx in np.flatnonzero(bad_f):
                                pos = int(idx) + w - 1
                                seg = arr[pos - w + 1 : pos + 1]
                                if float(seg.min()) == float(seg.max()):
                                    b3[idx] = 0.0
                                else:
                                    s_val = float(np.std(seg, ddof=1))
                                    b3[idx] = (
                                        (float(np.mean(seg)) * sqrt252 / s_val)
                                        if s_val != 0.0
                                        else 0.0
                                    )
                    out[w - 1 :] = b3
    else:
        valid = ~np.isnan(arr)
        cs_cnt = np.empty(n + 1, dtype=np.int64)
        cs_cnt[0] = 0
        np.cumsum(valid, out=cs_cnt[1:])
        with np.errstate(invalid="ignore", over="ignore"):
            mu0 = float(np.nanmean(arr)) if valid.any() else 0.0
            if not np.isfinite(mu0):
                mu0 = 0.0
            y = np.where(valid, arr - mu0, 0.0)
            cs1 = np.empty(n + 1, dtype=np.float64)
            cs2 = np.empty(n + 1, dtype=np.float64)
            cs1[0] = 0.0
            cs2[0] = 0.0
            np.cumsum(y, out=cs1[1:])
            np.multiply(y, y, out=y)
            np.cumsum(y, out=cs2[1:])
            del y

            cnt = np.empty(n, dtype=np.int64)
            s1 = np.empty(n, dtype=np.float64)
            s2 = np.empty(n, dtype=np.float64)
            lead_end = min(w - 1, n)
            if lead_end > 0:
                cnt[:lead_end] = cs_cnt[1 : lead_end + 1]
                s1[:lead_end] = cs1[1 : lead_end + 1]
                s2[:lead_end] = cs2[1 : lead_end + 1]
            if n >= w:
                n_full_nan = n - w + 1
                np.subtract(
                    cs_cnt[w : w + n_full_nan],
                    cs_cnt[0:n_full_nan],
                    out=cnt[w - 1 :],
                )
                np.subtract(cs1[w : w + n_full_nan], cs1[0:n_full_nan], out=s1[w - 1 :])
                np.subtract(cs2[w : w + n_full_nan], cs2[0:n_full_nan], out=s2[w - 1 :])

        req = min_periods if min_periods > 1 else 2
        mask = (cnt >= min_periods) & (cnt >= 2)
        if mask.any():
            pos = np.flatnonzero(mask)
            c_m = cnt[pos].astype(np.float64)
            s1_m = s1[pos]
            s2_m = s2[pos]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                y_mean_m = s1_m / c_m
                var_num = s2_m - s1_m * y_mean_m
                std_m = np.sqrt(np.maximum(var_num, 0.0) / (c_m - 1.0))
                res_m = ((y_mean_m + mu0) * sqrt252) / std_m
                bad = (
                    (var_num < 0.0)
                    | ~np.isfinite(var_num)
                    | ((s2_m > 0.0) & (var_num <= 1e-8 * s2_m))
                )
            if bad.any():
                for j in np.flatnonzero(bad):
                    p = int(pos[j])
                    lo = 0 if p < w else p - w + 1
                    seg = arr[lo : p + 1]
                    seg = seg[~np.isnan(seg)]
                    with np.errstate(invalid="ignore", over="ignore"):
                        if seg.size > 0 and float(seg.min()) == float(seg.max()):
                            res_m[j] = 0.0
                        else:
                            s_val = float(np.std(seg, ddof=1))
                            res_m[j] = (
                                (float(np.mean(seg)) * sqrt252 / s_val)
                                if s_val != 0.0
                                else 0.0
                            )
            res_m[std_m == 0.0] = 0.0
            out[pos] = res_m

    if is_series:
        return pd.Series(out, index=returns.index, name=returns.name)
    return pd.Series(out, dtype=np.float64)


_ZERO_STATS = {
    "total_return": 0.0,
    "annualized_return": 0.0,
    "total_sharpe": 0.0,
    "annualized_sharpe": 0.0,
    "annualized_volatility": 0.0,
    "sortino_ratio": 0.0,
    "calmar_ratio": 0.0,
    "avg_daily_turnover": 0.0,
    "max_drawdown": 0.0,
    "total_trading_cost": 0.0,
    "avg_daily_trading_cost": 0.0,
    "avg_order_pov": 0.0,
    "wtd_avg_turnover_percentile": 0.0,
    "avg_step_reward": 0.0,
}


def compute_performance_stats(
    portfolio_values,
    turnovers,
    costs,
    trades_df=None,
    rewards=None,
) -> dict:
    """Compute comprehensive performance statistics from simulation results.

    This is the single source of truth for all backtest performance metrics.
    Used by the epoch-evaluation loop, the report-generator performance table,
    and any other place that needs these numbers.

    Parameters
    ----------
    portfolio_values : array-like
        Daily portfolio values.
    turnovers : array-like
        Daily turnovers as fractions (0-1 scale).
    costs : array-like
        Daily trading costs in dollars.
    trades_df : DataFrame, optional
        Trade-level data with columns ``'pov'``, ``'notional'``, and
        ``'turnover_percentile'``.
    rewards : array-like, optional
        Per-step reward values from the environment.

    Returns
    -------
    dict
        Keys (all values are plain floats):

        * ``total_return`` -- total return (%).
        * ``annualized_return`` -- annualized return (%).
        * ``total_sharpe`` -- total (non-annualized) Sharpe ratio.
        * ``annualized_sharpe`` -- annualized Sharpe ratio.
        * ``annualized_volatility`` -- annualized daily-return volatility (%).
        * ``sortino_ratio`` -- annualized Sortino ratio (downside deviation only).
        * ``calmar_ratio`` -- annualized return / |max drawdown|.
        * ``avg_daily_turnover`` -- average daily turnover (%).
        * ``max_drawdown`` -- maximum drawdown (%, negative).
        * ``total_trading_cost`` -- total trading cost ($).
        * ``avg_daily_trading_cost`` -- average daily trading cost ($).
        * ``avg_order_pov`` -- simple average order POV (%).
        * ``wtd_avg_turnover_percentile`` -- notional-weighted avg turnover percentile.
        * ``avg_step_reward`` -- average per-step reward (only when *rewards* is provided).
    """
    pv = np.asarray(portfolio_values, dtype=np.float64)
    if pv.size == 0:
        return _ZERO_STATS.copy()

    tv = np.asarray(turnovers, dtype=np.float64)
    cs = np.asarray(costs, dtype=np.float64)

    initial_value = float(pv[0])
    final_value = float(pv[-1])
    days = int(pv.size)

    # Total return (%)
    total_return = (
        ((final_value - initial_value) / initial_value) * 100.0
        if initial_value != 0.0
        else 0.0
    )

    # Annualized return (%) — guard non-positive values so fractional powers never yield complex
    annualized_return = (
        ((final_value / initial_value) ** (252.0 / days) - 1.0) * 100.0
        if (days > 0 and initial_value > 0.0 and final_value > 0.0)
        else 0.0
    )

    sqrt252 = 252.0**0.5

    # Daily returns (matching pd.Series.pct_change().dropna())
    if days > 1:
        prev = pv[:-1]
        curr = pv[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_ret = (curr - prev) / prev
        valid_r = np.isfinite(raw_ret)
        if valid_r.all():
            daily_returns = raw_ret
        else:
            daily_returns = raw_ret[valid_r]
    else:
        daily_returns = np.empty(0, dtype=np.float64)

    n_ret = int(daily_returns.size)
    mean_ret = float(daily_returns.mean()) if n_ret > 0 else 0.0
    std = float(daily_returns.std(ddof=1)) if n_ret > 1 else 0.0

    if np.isfinite(std) and std > 0.0 and np.isfinite(mean_ret):
        total_sharpe = mean_ret / std
        annualized_sharpe = total_sharpe * sqrt252
        annualized_volatility = std * sqrt252 * 100.0
    else:
        total_sharpe = 0.0
        annualized_sharpe = 0.0
        annualized_volatility = 0.0

    # Sortino ratio (annualized, downside deviation only)
    negative_returns = daily_returns[daily_returns < 0.0]
    if negative_returns.size > 1 and np.isfinite(mean_ret):
        downside_std = float(negative_returns.std(ddof=1))
        if np.isfinite(downside_std) and downside_std > 0.0:
            sortino_ratio = (mean_ret / downside_std) * sqrt252
        else:
            sortino_ratio = 0.0
    else:
        sortino_ratio = 0.0

    # Avg daily turnover (%)
    if tv.size > 0:
        tv_mean = float(tv.mean())
        if np.isnan(tv_mean):
            valid_tv = tv[~np.isnan(tv)]
            tv_mean = float(valid_tv.mean()) if valid_tv.size > 0 else 0.0
        avg_daily_turnover = tv_mean * 100.0
    else:
        avg_daily_turnover = 0.0

    # Max drawdown (%) — guard non-positive running peaks against 0/0 NaN
    rolling_max = np.maximum.accumulate(pv)
    pos_peak = rolling_max > 0.0
    if pos_peak.all():
        drawdown = ((pv - rolling_max) / rolling_max) * 100.0
        max_drawdown = float(drawdown.min())
    elif pos_peak.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            drawdown = np.where(
                pos_peak, ((pv - rolling_max) / rolling_max) * 100.0, 0.0
            )
        finite_dd = drawdown[np.isfinite(drawdown)]
        max_drawdown = float(finite_dd.min()) if finite_dd.size > 0 else 0.0
    else:
        max_drawdown = 0.0

    # Calmar ratio (annualized return / |max drawdown|)
    calmar_ratio = (
        annualized_return / abs(max_drawdown)
        if (
            np.isfinite(max_drawdown)
            and max_drawdown != 0.0
            and np.isfinite(annualized_return)
        )
        else 0.0
    )

    # Trading costs
    if cs.size > 0:
        total_trading_cost = float(cs.sum())
        if np.isnan(total_trading_cost):
            valid_cs = cs[~np.isnan(cs)]
            total_trading_cost = float(valid_cs.sum()) if valid_cs.size > 0 else 0.0
            avg_daily_trading_cost = (
                float(valid_cs.mean()) if valid_cs.size > 0 else 0.0
            )
        else:
            avg_daily_trading_cost = float(cs.mean())
    else:
        total_trading_cost = 0.0
        avg_daily_trading_cost = 0.0

    # Trade-level metrics
    if trades_df is not None and not trades_df.empty:
        pov_arr = trades_df["pov"].to_numpy(dtype=np.float64, copy=False)
        notional_arr = trades_df["notional"].to_numpy(dtype=np.float64, copy=False)
        if pov_arr.size > 0:
            pov_mean = float(pov_arr.mean())
            if np.isnan(pov_mean):
                valid_pov = pov_arr[~np.isnan(pov_arr)]
                pov_mean = float(valid_pov.mean()) if valid_pov.size > 0 else 0.0
            avg_order_pov = pov_mean * 100.0
        else:
            avg_order_pov = 0.0
        total_notional = float(notional_arr.sum())
        if np.isnan(total_notional):
            valid_not = notional_arr[~np.isnan(notional_arr)]
            total_notional = float(valid_not.sum()) if valid_not.size > 0 else 0.0
        if total_notional > 0.0:
            tp_arr = trades_df["turnover_percentile"].to_numpy(
                dtype=np.float64, copy=False
            )
            prod = float(np.dot(tp_arr, notional_arr))
            if np.isnan(prod):
                valid_pair = ~np.isnan(tp_arr) & ~np.isnan(notional_arr)
                prod = (
                    float(np.dot(tp_arr[valid_pair], notional_arr[valid_pair]))
                    if valid_pair.any()
                    else 0.0
                )
            wtd_avg_turnover_percentile = prod / total_notional
        else:
            wtd_avg_turnover_percentile = 0.0
    else:
        avg_order_pov = 0.0
        wtd_avg_turnover_percentile = 0.0

    # Reward metrics
    if rewards is not None:
        rew_arr = np.asarray(rewards, dtype=np.float64)
        if rew_arr.size > 0:
            rew_mean = float(rew_arr.mean())
            if np.isnan(rew_mean):
                valid_rew = rew_arr[~np.isnan(rew_arr)]
                rew_mean = float(valid_rew.mean()) if valid_rew.size > 0 else 0.0
            avg_step_reward = rew_mean
        else:
            avg_step_reward = 0.0
    else:
        avg_step_reward = 0.0

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "total_sharpe": float(total_sharpe),
        "annualized_sharpe": float(annualized_sharpe),
        "annualized_volatility": float(annualized_volatility),
        "sortino_ratio": float(sortino_ratio),
        "calmar_ratio": float(calmar_ratio),
        "avg_daily_turnover": float(avg_daily_turnover),
        "max_drawdown": float(max_drawdown),
        "total_trading_cost": total_trading_cost,
        "avg_daily_trading_cost": avg_daily_trading_cost,
        "avg_order_pov": float(avg_order_pov),
        "wtd_avg_turnover_percentile": float(wtd_avg_turnover_percentile),
        "avg_step_reward": float(avg_step_reward),
    }
