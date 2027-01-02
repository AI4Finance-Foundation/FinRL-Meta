"""Source: https://github.com/AI4Finance-Foundation/Liquidation-Analysis-using-Multi-Agent-Reinforcement-Learning-ICML-2019/blob/master/syntheticChrissAlmgren.py

Paper: Multi-agent reinforcement learning for liquidation strategy analysis accepted by ICML 2019 AI in Finance: Applications and Infrastructure for Multi-Agent Learning. (https://arxiv.org/abs/1906.11046)
"""

from __future__ import annotations

import math
import random
from typing import Optional
from typing import Sequence
from typing import Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import meta.env_execution_optimizing.liquidation.env_execution_optimizing as sca

try:
    from statsmodels.compat.python import lzip
    from statsmodels.iolib.table import SimpleTable
    from statsmodels.iolib.tableformatting import fmt_2cols
except ImportError:  # pragma: no cover - statsmodels is optional
    lzip = zip
    SimpleTable = None
    fmt_2cols = None


class _FallbackSimpleTable:
    """Lightweight table formatter used when optional ``statsmodels`` is absent."""

    def __init__(self, data, headers, stubs, title="", txt_fmt=None):
        self.title = title or ""
        self.stubs = [str(s) for s in stubs]
        self.rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in data]
        self.right_table = None

    def extend_right(self, other):
        if other:
            self.right_table = other

    def _format_block(self):
        lines = []
        if self.title:
            lines.append(self.title)
            lines.append("-" * max(len(self.title), 40))
        width = max((len(s) for s in self.stubs), default=0) + 2
        for stub, row in zip(self.stubs, self.rows):
            vals = " ".join(str(x) for x in row)
            lines.append(f"{stub:<{width}}{vals}")
        return lines

    def __str__(self):
        left_lines = self._format_block()
        if self.right_table is None:
            return "\n".join(left_lines)
        right_lines = self.right_table._format_block()
        n_rows = max(len(left_lines), len(right_lines))
        left_w = max((len(line) for line in left_lines), default=0)
        out = []
        for i in range(n_rows):
            l_str = left_lines[i] if i < len(left_lines) else ""
            r_str = right_lines[i] if i < len(right_lines) else ""
            out.append(f"{l_str:<{left_w + 4}}{r_str}")
        return "\n".join(out)

    def __repr__(self):
        return self.__str__()


def _compute_ac_kappa_tau(
    lq_time: float,
    nm_trades: int,
    tr_risk: np.ndarray,
    single_step_var: float = sca.SINGLE_STEP_VARIANCE,
    eta: float = sca.ETA,
    gamma: float = sca.GAMMA,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Compute ``tau, eta_hat, kappa * tau, kappa * T`` without catastrophic cancellation.

    Uses the exact identity ``acosh(1 + u^2 / 2) = 2 * asinh(u / 2)`` which
    preserves full float64 precision down to ``tr_risk = 0`` (unlike
    ``arccosh(1 + (kappa_hat * tau)^2 / 2)`` which loses accuracy near 1).
    """
    T = float(lq_time)
    N = int(nm_trades)
    if T <= 0.0 or N <= 0:
        raise ValueError("lq_time and nm_trades must be strictly positive.")
    tau = T / N
    eta_hat = eta - 0.5 * gamma * tau
    if eta_hat <= 0.0:
        raise ValueError("eta_hat = eta - 0.5 * gamma * tau must be positive.")
    lam = np.maximum(np.asarray(tr_risk, dtype=np.float64), 0.0)
    kappa_hat = np.sqrt(lam * single_step_var / eta_hat)
    kt = 2.0 * np.arcsinh(0.5 * kappa_hat * tau)
    a = kt * N
    return tau, eta_hat, kt, a


def compute_efficient_frontier(
    tr_risk: float = 1e-6,
    num_points: int = 7000,
    lq_time: int = 60,
    nm_trades: int = 60,
    lambdas: Optional[np.ndarray] = None,
    total_shares: float = sca.TOTAL_SHARES1,
    single_step_var: float = sca.SINGLE_STEP_VARIANCE,
    eta: float = sca.ETA,
    gamma: float = sca.GAMMA,
    epsilon: float = sca.EPSILON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized, cancellation- and overflow-free Almgren-Chriss efficient frontier.

    Computes expected shortfall ``E``, shortfall variance ``V``, and AC utility
    ``U = E + lambda * V`` across all risk-aversion points in a single NumPy pass.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(E, V, U)`` arrays matching ``lambdas``.
    """
    if lambdas is None:
        lam_arr = np.linspace(1e-7, 1e-4, int(num_points), dtype=np.float64)
    else:
        lam_arr = np.asarray(lambdas, dtype=np.float64)

    T = float(lq_time)
    N = int(nm_trades)
    X = float(total_shares)
    if lam_arr.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    tau, eta_hat, kt, a = _compute_ac_kappa_tau(
        T, N, lam_arr, single_step_var=single_step_var, eta=eta, gamma=gamma
    )

    ft_E = 0.5 * gamma * (X**2) + epsilon * X
    tt_E = eta_hat * (X**2)

    fot = np.empty_like(a)
    small = a < 1e-4
    large = a > 300.0
    mid = ~(small | large)

    if np.any(small):
        fot[small] = 1.0 / T
    if np.any(mid):
        kt_m = kt[mid]
        a_m = a[mid]
        coth_a = 1.0 / np.tanh(a_m)
        ratio_sinh = np.sinh(kt_m) / (np.sinh(a_m) ** 2)
        fot[mid] = (np.tanh(0.5 * kt_m) / tau) * (coth_a + N * ratio_sinh)
    if np.any(large):
        kt_l = kt[large]
        a_l = a[large]
        e2a = np.exp(-2.0 * a_l)
        coth_a = (1.0 + e2a) / (1.0 - e2a)
        tanh_half = np.tanh(0.5 * kt_l)
        ratio_sinh = (
            2.0
            * np.exp((1.0 - 2.0 * N) * kt_l)
            * (-np.expm1(-2.0 * kt_l))
            / ((1.0 - e2a) ** 2)
        )
        fot[large] = (tanh_half / tau) * (coth_a + N * ratio_sinh)

    E = ft_E + tt_E * fot

    st = np.empty_like(a)
    if np.any(small):
        s2 = (N - 1.0) * (2.0 * N - 1.0) / (6.0 * N)
        s4 = s2 * (3.0 * N * N - 3.0 * N - 1.0) / (5.0 * N * N)
        st[small] = 2.0 * tau * (s2 + (a[small] ** 2 / 3.0) * (s4 - s2))
    v_small = (~small) & (~large)
    if np.any(v_small):
        a_s = a[v_small]
        kt_s = kt[v_small]
        u = -2.0 * a_s
        v = -2.0 * kt_s
        eu = np.exp(u)
        # Cancellation-free for a <= 300; expm1(2*(a - kt)) <= exp(600) never overflows
        num = (1.0 + eu) * eu * np.expm1(2.0 * (a_s - kt_s)) + 2.0 * (
            N - 1.0
        ) * eu * np.expm1(v)
        den = (np.expm1(u) ** 2) * (-np.expm1(v))
        st[v_small] = 2.0 * tau * num / den
    if np.any(large):
        a_l = a[large]
        kt_l = kt[large]
        eu = np.exp(-2.0 * a_l)
        ev = np.exp(-2.0 * kt_l)
        num = (1.0 + eu) * (ev - eu) + 2.0 * (N - 1.0) * eu * np.expm1(-2.0 * kt_l)
        den = (1.0 - eu) ** 2 * (-np.expm1(-2.0 * kt_l))
        st[large] = 2.0 * tau * num / den

    V = 0.5 * single_step_var * (X**2) * st
    U = E + lam_arr * V
    return E, V, U


def compute_ac_trade_list(
    lq_time: int = 60,
    nm_trades: int = 60,
    tr_risk: float = 1e-6,
    total_shares: float = sca.TOTAL_SHARES1,
    single_step_var: float = sca.SINGLE_STEP_VARIANCE,
    eta: float = sca.ETA,
    gamma: float = sca.GAMMA,
) -> np.ndarray:
    """Vectorized, overflow-free Almgren-Chriss optimal liquidation trade schedule."""
    T = float(lq_time)
    N = int(nm_trades)
    X = float(total_shares)
    if N <= 0 or T <= 0.0:
        raise ValueError("lq_time and nm_trades must be strictly positive.")
    if X == 0.0:
        return np.zeros(N, dtype=np.float64)

    tau, _, kt_arr, a_arr = _compute_ac_kappa_tau(
        T, N, tr_risk, single_step_var=single_step_var, eta=eta, gamma=gamma
    )
    kt = float(kt_arr)
    a = float(a_arr)
    if not math.isfinite(kt):
        out = np.zeros(N, dtype=np.float64)
        out[0] = X
        return out
    if a < 1e-7:
        return np.full(N, X / N, dtype=np.float64)

    # Overflow-free normalized sinh/cosh schedule:
    # n_k = X * (-expm1(-kt)) / (-expm1(-2a)) * [e^{-(k-1)*kt} + e^{-(2N - k)*kt}]
    k_1 = np.arange(1, N + 1, dtype=np.float64)
    denom = -math.expm1(-2.0 * a)
    pref = (-math.expm1(-kt)) / denom
    weights = np.exp(-(k_1 - 1.0) * kt) + np.exp(-(2.0 * N - k_1) * kt)
    return (X * pref) * weights


def generate_table(left_col, right_col, table_title):
    # Do not use column headers
    col_headers = None
    left_copy = list(left_col)
    right_copy = list(right_col) if right_col else []

    # Generate the right table
    if right_copy:
        # Add padding without mutating caller lists
        if len(right_copy) < len(left_copy):
            right_copy.extend([(" ", " ")] * (len(left_copy) - len(right_copy)))
        elif len(right_copy) > len(left_copy):
            left_copy.extend([(" ", " ")] * (len(right_copy) - len(left_copy)))
        right_formatted = [("%-21s" % ("  " + k), v) for k, v in right_copy]

        # Generate the right table
        gen_stubs_right, gen_data_right = lzip(*right_formatted)
        if SimpleTable is not None:
            gen_table_right = SimpleTable(
                gen_data_right,
                col_headers,
                gen_stubs_right,
                title=table_title,
                txt_fmt=fmt_2cols,
            )
        else:
            gen_table_right = _FallbackSimpleTable(
                gen_data_right, col_headers, gen_stubs_right, title=table_title
            )
    else:
        # If there is no right table set the right table to empty
        gen_table_right = []

    if not left_copy:
        left_copy = [(" ", " ")]

    # Generate the left table
    gen_stubs_left, gen_data_left = lzip(*left_copy)
    if SimpleTable is not None:
        gen_table_left = SimpleTable(
            gen_data_left,
            col_headers,
            gen_stubs_left,
            title=table_title,
            txt_fmt=fmt_2cols,
        )
    else:
        gen_table_left = _FallbackSimpleTable(
            gen_data_left, col_headers, gen_stubs_left, title=table_title
        )

    # Merge the left and right tables to make a single table
    if gen_table_right:
        gen_table_left.extend_right(gen_table_right)
    return gen_table_left


def get_env_param():
    # Create a simulation environment
    env = sca.MarketEnvironment()

    # Set the title for the financial parameters table
    fp_title = "Financial Parameters"

    # Get the default financial parameters from the simulation environment
    fp_left_col = [
        ("Annual Volatility:", [f"{env.anv * 100:.0f}%"]),
        ("Daily Volatility:", [f"{env.dpv * 100:.1f}%"]),
    ]

    fp_right_col = [
        ("Bid-Ask Spread:", [f"{env.basp:.3f}"]),
        ("Daily Trading Volume:", [f"{env.dtv:,.0f}"]),
    ]

    # Set the title for the Almgren and Chriss Model parameters table
    acp_title = "Almgren and Chriss Model Parameters"

    # Get the default Almgren and Chriss Model Parameters from the simulation environment
    acp_left_col = [
        (
            "Total Number of Shares for Agent1 to Sell:",
            [f"{env.total_shares1:,}"],
        ),
        (
            "Total Number of Shares for Agent2 to Sell:",
            [f"{env.total_shares2:,}"],
        ),
        ("Starting Price per Share:", [f"${env.startingPrice:.2f}"]),
        ("Price Impact for Each 1% of Daily Volume Traded:", [f"${env.eta}"]),
        (
            "Number of Days to Sell All the Shares:",
            [f"{env.liquidation_time}"],
        ),
        ("Number of Trades:", [f"{env.num_n}"]),
    ]

    acp_right_col = [
        ("Fixed Cost of Selling per Share:", [f"${env.epsilon:.3f}"]),
        ("Trader's Risk Aversion for Agent 1:", [f"{env.llambda1}"]),
        ("Trader's Risk Aversion for Agent 2:", [f"{env.llambda2}"]),
        ("Permanent Impact Constant:", [f"{env.gamma}"]),
        ("Single Step Variance:", [f"{env.singleStepVariance:.3f}"]),
        ("Time Interval between trades:", [f"{env.tau}"]),
    ]

    # Generate tables with the default financial and AC Model parameters
    fp_table = generate_table(fp_left_col, fp_right_col, fp_title)
    acp_table = generate_table(acp_left_col, acp_right_col, acp_title)

    return fp_table, acp_table


def plot_price_model(seed=0, num_days=1000):
    # Create a simulation environment
    env = sca.MarketEnvironment()

    # Reset the environment with the given seed
    env.reset(seed=seed)

    # Pre-allocate daily stock price array
    price_hist = np.empty(num_days, dtype=np.float64)

    # Get the simulated stock price movement from the environment
    for i in range(num_days):
        _, _, _, _, _, info = env.step(0.0, 0.0)
        price_hist[i] = info.price

    # Print Average and Standard Deviation in Stock Price
    print(f"Average Stock Price: ${price_hist.mean():,.2f}")
    print(f"Standard Deviation in Stock Price: ${price_hist.std():,.2f}")

    # Plot the price history for the given number of days
    price_df = pd.DataFrame(data=price_hist, columns=["Stock"], dtype="float64")
    ax = price_df.plot(colormap="cool", grid=False)
    ax.set_facecolor(color="k")
    ax = plt.gca()
    yNumFmt = mticker.StrMethodFormatter("${x:,.2f}")
    ax.yaxis.set_major_formatter(yNumFmt)
    plt.ylabel("Stock Price")
    plt.xlabel("days")
    plt.show()


def get_optimal_vals(lq_time=60, nm_trades=60, tr_risk=1e-6, title=""):
    # Create a simulation environment
    env = sca.MarketEnvironment()

    # Reset the environment with the given parameters
    env.reset(liquid_time=lq_time, num_trades=nm_trades, lamb1=tr_risk)

    # Set the title for the AC Optimal Strategy table
    if title == "":
        title = "AC Optimal Strategy"
    else:
        title = "AC Optimal Strategy for " + title

    # Compute cancellation- and overflow-free AC optimal values
    E_arr, V_arr, U_arr = compute_efficient_frontier(
        tr_risk=tr_risk,
        num_points=1,
        lq_time=env.liquidation_time,
        nm_trades=env.num_n,
        lambdas=np.array([tr_risk], dtype=np.float64),
        total_shares=env.total_shares1,
        single_step_var=env.singleStepVariance,
        eta=env.eta,
        gamma=env.gamma,
        epsilon=env.epsilon,
    )
    E = float(E_arr[0])
    V = max(float(V_arr[0]), 0.0)
    U = float(U_arr[0])
    half_life_str = (
        f"{1.0 / env.kappa1:,.1f}"
        if env.kappa1 > 0.0 and math.isfinite(env.kappa1)
        else "inf"
    )

    left_col = [
        (
            "Number of Days to Sell All the Shares:",
            [f"{env.liquidation_time}"],
        ),
        ("Half-Life of The Trade:", [half_life_str]),
        ("Utility:", [f"${U:,.2f}"]),
    ]

    right_col = [
        (
            "Initial Portfolio Value:",
            [f"${env.total_shares1 * env.startingPrice:,.2f}"],
        ),
        ("Expected Shortfall:", [f"${E:,.2f}"]),
        ("Standard Deviation of Shortfall:", [f"${np.sqrt(V):,.2f}"]),
    ]

    # Generate the table with the AC optimal values
    return generate_table(left_col, right_col, title)


def get_min_param():
    # Get the minimum impact AC parameters
    min_impact = get_optimal_vals(
        lq_time=250, nm_trades=250, tr_risk=1e-17, title="Minimum Impact"
    )

    # Get the minimum variance AC parameters
    min_var = get_optimal_vals(
        lq_time=1, nm_trades=1, tr_risk=0.0058, title="Minimum Variance"
    )

    return min_impact, min_var


def get_crfs(trisk):
    # Create the annotation label without deprecated np.int
    tr_st = f"{trisk:.0e}"
    lnum, lexp = tr_st.split("e")
    exp_int = int(lexp)
    if abs(exp_int) < 10:
        lexp = lexp.replace("0", "", 1)
    an_st = r"$\lambda = " + lnum + r" \times 10^{" + lexp + r"}$"

    # Set the correction factors for the annotation label
    if 1e-7 <= trisk <= 4e-7:
        xcrf = 0.94
        ycrf = 2.5
        scrf = 0.1
    elif 4e-7 < trisk <= 9e-7:
        xcrf = 0.9
        ycrf = 2.5
        scrf = 0.06
    elif 9e-7 < trisk <= 1e-6:
        xcrf = 0.85
        ycrf = 2.5
        scrf = 0.06
    elif 1e-6 < trisk < 2e-6:
        xcrf = 1.2
        ycrf = 2.5
        scrf = 0.06
    elif 2e-6 <= trisk < 3e-6:
        xcrf = 0.8
        ycrf = 2.5
        scrf = 0.06
    elif 3e-6 <= trisk < 4e-6:
        xcrf = 0.7
        ycrf = 2.5
        scrf = 0.08
    elif 4e-6 <= trisk < 7e-6:
        xcrf = 1.4
        ycrf = 2.0
        scrf = 0.08
    elif 7e-6 <= trisk <= 1e-5:
        xcrf = 4.5
        ycrf = 1.5
        scrf = 0.08
    elif 1e-5 < trisk <= 2e-5:
        xcrf = 7.0
        ycrf = 1.1
        scrf = 0.08
    elif 2e-5 < trisk <= 5e-5:
        xcrf = 12.0
        ycrf = 1.1
        scrf = 0.08
    elif 5e-5 < trisk <= 1e-4:
        xcrf = 30
        ycrf = 0.99
        scrf = 0.08
    else:
        xcrf = 1
        ycrf = 1
        scrf = 0.08

    return an_st, xcrf, ycrf, scrf


def plot_efficient_frontier(tr_risk=1e-6, num_points=7000):
    # Create a simulation environment
    env = sca.MarketEnvironment()

    # Reset the environment with the given trader's risk aversion
    env.reset(lamb1=tr_risk)

    # Get the expected shortfall and corresponding variance for the given trader's risk aversion
    E_pt, V_pt, _ = compute_efficient_frontier(
        tr_risk=tr_risk,
        num_points=1,
        lq_time=env.liquidation_time,
        nm_trades=env.num_n,
        lambdas=np.array([tr_risk], dtype=np.float64),
        total_shares=env.total_shares1,
        single_step_var=env.singleStepVariance,
        eta=env.eta,
        gamma=env.gamma,
        epsilon=env.epsilon,
    )
    tr_E = float(E_pt[0])
    tr_V = float(V_pt[0])

    # Vectorized calculation of E, V, and U across all frontier points
    E, V, U = compute_efficient_frontier(
        tr_risk=tr_risk,
        num_points=num_points,
        lq_time=env.liquidation_time,
        nm_trades=env.num_n,
        total_shares=env.total_shares1,
        single_step_var=env.singleStepVariance,
        eta=env.eta,
        gamma=env.gamma,
        epsilon=env.epsilon,
    )

    # Plot E vs V and use U for the colorbar
    cm = plt.get_cmap("gist_rainbow")
    sc = plt.scatter(V, E, s=20, c=U, cmap=cm)
    plt.colorbar(sc, label="AC Utility", format=mticker.StrMethodFormatter("${x:,.0f}"))
    ax = plt.gca()
    ax.set_facecolor("k")
    ymin = E.min() * 0.7
    ymax = E.max() * 1.1
    plt.ylim(ymin, ymax)
    yNumFmt = mticker.StrMethodFormatter("${x:,.0f}")
    xNumFmt = mticker.StrMethodFormatter("{x:,.0f}")
    ax.yaxis.set_major_formatter(yNumFmt)
    ax.xaxis.set_major_formatter(xNumFmt)
    plt.xlabel("Variance of Shortfall")
    plt.ylabel("Expected Shortfall")

    # Get the annotation label and the correction factors
    an_st, xcrf, ycrf, scrf = get_crfs(tr_risk)

    # Plot the annotation in the above plot
    plt.annotate(
        an_st,
        xy=(tr_V, tr_E),
        xytext=(tr_V * xcrf, tr_E * ycrf),
        color="w",
        size="large",
        arrowprops=dict(facecolor="cyan", shrink=scrf, width=3, headwidth=10),
    )
    plt.show()


def round_trade_list(trl):
    # Always copy so integer input arrays are never mutated in-place
    trl_arr = np.asarray(trl)
    trl_rd = np.array(np.around(trl_arr), copy=True)

    res = np.around(trl_arr.sum() - trl_rd.sum())
    if res != 0:
        nz = trl_rd.nonzero()[0]
        if nz.size > 0:
            if res < 0:
                # Absorb negative rounding remainder on the last slot large enough to stay >= 0
                for pos in nz[::-1]:
                    if trl_rd[pos] + res >= 0:
                        trl_rd[pos] += res
                        break
                else:
                    trl_rd[nz[-1]] += res
            else:
                trl_rd[nz[-1]] += res

    return trl_rd


def plot_trade_list(lq_time=60, nm_trades=60, tr_risk=1e-6, show_trl=False):
    # Create simulation environment
    env = sca.MarketEnvironment()

    # Reset the environment with the given parameters
    env.reset(liquid_time=lq_time, num_trades=nm_trades, lamb1=tr_risk)

    # Get the trading list from the environment
    trade_list = env.get_trade_list(env.kappa1)
    n_trades = len(trade_list)

    # Add a zero at the beginning of the trade list to indicate that at time 0 we don't sell any stocks
    new_trl = np.insert(trade_list, 0, 0.0)
    trade_numbers = np.arange(n_trades + 1, dtype=np.float64)

    # We create a dataframe with the trading list and trading trajectory
    df = pd.DataFrame(
        {
            "Trade Number": trade_numbers,
            "Stocks Sold": new_trl,
            "Stocks Remaining": float(env.total_shares1) - np.cumsum(new_trl),
        }
    )

    # Create a figure with 2 plots in 1 row
    fig, axes = plt.subplots(nrows=1, ncols=2)

    # Make a scatter plot of the trade list
    df.iloc[1:].plot.scatter(
        x="Trade Number",
        y="Stocks Sold",
        c="Stocks Sold",
        colormap="gist_rainbow",
        alpha=1,
        sharex=False,
        s=50,
        colorbar=False,
        ax=axes[0],
    )

    # Plot a line through the points of the scatter plot of the trade list
    axes[0].plot(
        df["Trade Number"].iloc[1:],
        df["Stocks Sold"].iloc[1:],
        linewidth=2.0,
        alpha=0.5,
    )
    axes[0].set_facecolor(color="k")
    yNumFmt = mticker.StrMethodFormatter("{x:,.0f}")
    axes[0].yaxis.set_major_formatter(yNumFmt)
    axes[0].set_title("Trading List")

    # Make a scatter plot of the number of stocks remaining after each trade
    df.plot.scatter(
        x="Trade Number",
        y="Stocks Remaining",
        c="Stocks Remaining",
        colormap="gist_rainbow",
        alpha=1,
        sharex=False,
        s=50,
        colorbar=False,
        ax=axes[1],
    )

    # Plot a line through the points of the scatter plot of the number of stocks remaining after each trade
    axes[1].plot(df["Trade Number"], df["Stocks Remaining"], linewidth=2.0, alpha=0.5)
    axes[1].set_facecolor(color="k")
    yNumFmt = mticker.StrMethodFormatter("{x:,.0f}")
    axes[1].yaxis.set_major_formatter(yNumFmt)
    axes[1].set_title("Trading Trajectory")

    # Set the spacing between plots
    plt.subplots_adjust(wspace=0.4)
    plt.show()

    print(f"\nNumber of Shares Sold: {new_trl.sum():,.0f}\n")

    if show_trl:
        # Since we are not selling fractional shares we round up the shares in the trading list
        rd_trl = round_trade_list(new_trl)

        # We create a dataframe with the modified trading list and trading trajectory
        df2 = pd.DataFrame(
            {
                "Trade Number": trade_numbers,
                "Stocks Sold": rd_trl,
                "Stocks Remaining": float(env.total_shares1) - np.cumsum(rd_trl),
            }
        )

        return df2.style.hide(axis="index").format(
            {
                "Trade Number": "{:.0f}",
                "Stocks Sold": "{:,.0f}",
                "Stocks Remaining": "{:,.0f}",
            }
        )


def simulate_trade_list(
    trade_list: Sequence[float],
    seed: int = 0,
    lq_time: int = 60,
    nm_trades: int = 60,
    tr_risk: float = 1e-6,
) -> Tuple[np.ndarray, float, bool]:
    """Execute a rounded trade schedule in ``MarketEnvironment`` without O(T^2) appends.

    Returns ``(price_hist, implementation_shortfall, done)``.
    """
    env = sca.MarketEnvironment()
    env.reset(seed=seed, liquid_time=lq_time, num_trades=nm_trades, lamb1=tr_risk)
    env.start_transactions()

    n = len(trade_list)
    price_hist = np.empty(n, dtype=np.float64)
    shortfall = 0.0
    done = False
    executed = 0

    for trade in trade_list:
        rem = env.shares_remaining1
        action = float(trade) / rem if rem > 0.0 else 0.0
        _, _, _, done, _, info = env.step(action, 0.0)
        price_hist[executed] = info.exec_price
        executed += 1
        if done:
            shortfall = float(info.implementation_shortfall1)
            break

    return price_hist[:executed], shortfall, done


def simulate_ac_episodes(
    lq_time: int = 60,
    nm_trades: int = 60,
    tr_risk: float = 1e-6,
    trs: int = 100,
    seed: int = 0,
    total_shares: float = sca.TOTAL_SHARES1,
    starting_price: float = sca.STARTING_PRICE,
    single_step_var: float = sca.SINGLE_STEP_VARIANCE,
    eta: float = sca.ETA,
    gamma: float = sca.GAMMA,
    epsilon: float = sca.EPSILON,
) -> np.ndarray:
    """Vectorized Almgren-Chriss single-agent Monte Carlo shortfall evaluation.

    Precomputes the exact integer-rounded execution schedule once and evaluates
    all ``trs`` Brownian price paths simultaneously via NumPy BLAS ``dgemv``.
    """
    if trs <= 0:
        return np.empty(0, dtype=np.float64)

    trade_list = round_trade_list(
        compute_ac_trade_list(
            lq_time=lq_time,
            nm_trades=nm_trades,
            tr_risk=tr_risk,
            total_shares=total_shares,
            single_step_var=single_step_var,
            eta=eta,
            gamma=gamma,
        )
    )
    n_trades = len(trade_list)
    T = float(lq_time)
    N = int(nm_trades)
    tau = T / N
    step_std = math.sqrt(single_step_var * tau)
    X = float(total_shares)

    # Execute rounded schedule against remaining inventory (matching MarketEnvironment.step)
    sell_vec = np.zeros(n_trades, dtype=np.float64)
    rem = X
    time_horizon = N
    exec_len = 0
    for k in range(n_trades):
        if time_horizon == 0 or abs(rem) < 1.0:
            break
        if time_horizon < 2:
            sell_rounded = rem
        else:
            action = (
                min(max(float(trade_list[k]) / rem, 0.0), 1.0) if rem > 0.0 else 0.0
            )
            sell_rounded = min(round(rem * action), rem)
        sell_vec[k] = sell_rounded
        rem -= sell_rounded
        time_horizon -= 1
        exec_len = k + 1
        if rem <= 0.0:
            break

    sell_vec = sell_vec[:exec_len]
    if exec_len == 0:
        return np.zeros(trs, dtype=np.float64)

    perm_imp = gamma * sell_vec
    temp_imp = (eta / tau) * sell_vec + epsilon * np.sign(sell_vec)

    # Pre-trade cumulative permanent impact at step k is sum_{j < k} perm_imp[j]
    prior_perm = np.empty(exec_len, dtype=np.float64)
    prior_perm[0] = 0.0
    if exec_len > 1:
        np.cumsum(perm_imp[:-1], out=prior_perm[1:])

    # Note: capture = sum_k sell_k * (P_0 - prior_perm_k - temp_imp_k + step_std * W_k)
    # => shortfall = X * P_0 - capture
    #              = (X - sum(sell_vec)) * P_0 + sum_k sell_k * (prior_perm_k + temp_imp_k)
    #                - step_std * sum_j z_j * (sum_{k >= j} sell_k)
    det_shortfall = (X - float(sell_vec.sum())) * float(starting_price) + float(
        np.dot(sell_vec, prior_perm + temp_imp)
    )
    rev_sell = np.cumsum(sell_vec[::-1])[::-1]
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((trs, exec_len))
    z[:, 0] = 0.0
    noise_sum = z @ rev_sell
    return det_shortfall - step_std * noise_sum


def implement_trade_list(seed=0, lq_time=60, nm_trades=60, tr_risk=1e-6):
    # Compute and round optimal trading schedule
    trade_list = round_trade_list(
        compute_ac_trade_list(lq_time=lq_time, nm_trades=nm_trades, tr_risk=tr_risk)
    )

    price_hist, shortfall, done = simulate_trade_list(
        trade_list, seed=seed, lq_time=lq_time, nm_trades=nm_trades, tr_risk=tr_risk
    )

    if done:
        print(f"Implementation Shortfall: ${shortfall:,.2f} \n")

    # Plot the impacted price
    price_df = pd.DataFrame(data=price_hist, columns=["Stock"], dtype="float64")
    ax = price_df.plot(colormap="cool", grid=False)
    ax.set_facecolor(color="k")
    ax.set_title("Impacted Stock Price")
    ax = plt.gca()
    yNumFmt = mticker.StrMethodFormatter("${x:,.2f}")
    ax.yaxis.set_major_formatter(yNumFmt)
    plt.plot(price_hist, "o")
    plt.ylabel("Stock Price")
    plt.xlabel("Trade Number")
    plt.show()


def get_av_std(lq_time=60, nm_trades=60, tr_risk=1e-6, trs=100):
    shortfall_hist = simulate_ac_episodes(
        lq_time=lq_time, nm_trades=nm_trades, tr_risk=tr_risk, trs=trs, seed=0
    )

    print(f"Average Implementation Shortfall: ${shortfall_hist.mean():,.2f}")
    print(
        f"Standard Deviation of the Implementation Shortfall: ${shortfall_hist.std():,.2f}"
    )

    plt.plot(shortfall_hist, "cyan", label="")
    plt.xlim(0, trs)
    ax = plt.gca()
    ax.set_facecolor("k")
    ax.set_xlabel("Episode", fontsize=15)
    ax.set_ylabel("Implementation Shortfall (US $)", fontsize=15)
    ax.axhline(shortfall_hist.mean(), 0, 1, color="m", label="Average")
    yNumFmt = mticker.StrMethodFormatter("${x:,.0f}")
    ax.yaxis.set_major_formatter(yNumFmt)
    plt.legend()
    plt.show()
