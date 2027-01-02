from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import meta.env_execution_optimizing.liquidation.env_execution_optimizing as sca
import meta.env_execution_optimizing.liquidation.utils as liq_utils
from meta.env_execution_optimizing.liquidation.utils import (
    compute_ac_trade_list,
    compute_efficient_frontier,
    generate_table,
    get_av_std,
    get_crfs,
    get_env_param,
    get_min_param,
    get_optimal_vals,
    implement_trade_list,
    plot_efficient_frontier,
    plot_trade_list,
    round_trade_list,
    simulate_ac_episodes,
    simulate_trade_list,
)


def test_generate_table_non_mutating_and_empty_safe():
    left = [("A:", ["1"])]
    right = [("B:", ["2"]), ("C:", ["3"])]
    tbl = generate_table(left, right, "Params")
    assert len(left) == 1
    assert len(right) == 2
    text = str(tbl)
    assert "Params" in text
    assert "A:" in text
    assert "C:" in text

    # Empty left_col with right_col must not crash
    tbl_empty_left = generate_table([], [("OnlyRight:", ["42"])], "EmptyLeft")
    assert "OnlyRight:" in str(tbl_empty_left)


def test_get_env_param_optimal_vals_and_min_param_stability():
    fp_tbl, acp_tbl = get_env_param()
    assert "Financial Parameters" in str(fp_tbl)
    assert "Almgren and Chriss Model Parameters" in str(acp_tbl)

    opt_tbl = get_optimal_vals(lq_time=60, nm_trades=60, tr_risk=1e-6, title="Test")
    assert "AC Optimal Strategy for Test" in str(opt_tbl)

    # get_min_param exercises extreme tr_risk=1e-17 and nm_trades=1 without NaN or ZeroDivisionError
    min_imp, min_var = get_min_param()
    assert "nan" not in str(min_imp).lower()
    assert "inf" not in str(min_imp).lower()
    assert "nan" not in str(min_var).lower()

    # tr_risk=0.0 must produce finite TWAP shortfall/variance and inf half-life
    opt_zero = get_optimal_vals(lq_time=60, nm_trades=60, tr_risk=0.0)
    txt_zero = str(opt_zero)
    assert "nan" not in txt_zero.lower()
    assert "inf" in txt_zero.lower()


def test_efficient_frontier_matches_reference_and_avoids_overflow():
    lams = np.array([1e-12, 1e-7, 1e-6, 1e-5, 1e-4], dtype=np.float64)
    E_v, V_v, U_v = compute_efficient_frontier(lq_time=60, nm_trades=60, lambdas=lams)

    for i, lam in enumerate(lams):
        env = sca.MarketEnvironment(lqd_time=60, num_tr=60, lambd1=float(lam))
        E_ref = env.get_AC_expected_shortfall(env.total_shares1, env.kappa1)
        V_ref = env.get_AC_variance(env.total_shares1, env.kappa1)
        U_ref = env.compute_AC_utility(env.total_shares1, env.kappa1, env.llambda1)
        np.testing.assert_allclose(E_v[i], E_ref, rtol=1e-12)
        np.testing.assert_allclose(V_v[i], V_ref, rtol=1e-12)
        np.testing.assert_allclose(U_v[i], U_ref, rtol=1e-12)

    # Extreme high risk aversion (where naive sinh overflows to NaN) must stay finite & monotonic
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        E_hi, V_hi, U_hi = compute_efficient_frontier(
            lq_time=60,
            nm_trades=60,
            lambdas=np.array([0.0, 1e-17, 1e-4, 1.0, 1e6]),
        )
    assert len(caught) == 0
    assert np.all(np.isfinite(E_hi))
    assert np.all(np.isfinite(V_hi))
    assert np.all(np.isfinite(U_hi))
    assert np.all(np.diff(E_hi) >= -1e-9)
    assert np.all(np.diff(V_hi) <= 1e-9)


def test_compute_ac_trade_list_matches_env_and_overflow_safe():
    for lam in (1e-7, 1e-6, 1e-4, 1e-2):
        env = sca.MarketEnvironment(lqd_time=60, num_tr=60, lambd1=lam)
        ref = env.get_trade_list(env.kappa1)
        vec = compute_ac_trade_list(lq_time=60, nm_trades=60, tr_risk=lam)
        np.testing.assert_allclose(vec, ref, rtol=1e-11, atol=1e-9)
        assert vec.sum() == pytest.approx(env.total_shares1, rel=1e-11)

    # Zero and extreme risk aversion remain finite and sum to total_shares
    t0 = compute_ac_trade_list(lq_time=60, nm_trades=60, tr_risk=0.0)
    np.testing.assert_allclose(t0, np.full(60, sca.TOTAL_SHARES1 / 60.0), rtol=1e-12)

    t_hi = compute_ac_trade_list(lq_time=60, nm_trades=60, tr_risk=1e3)
    assert np.all(np.isfinite(t_hi))
    assert t_hi.sum() == pytest.approx(sca.TOTAL_SHARES1, rel=1e-11)

    # Non-finite kt (extreme tr_risk) liquidates all shares on step 0 without NaN
    t_inf = compute_ac_trade_list(lq_time=60, nm_trades=60, tr_risk=float("inf"))
    expected_inf = np.zeros(60, dtype=np.float64)
    expected_inf[0] = sca.TOTAL_SHARES1
    np.testing.assert_array_equal(t_inf, expected_inf)


def test_efficient_frontier_boundary_continuity_twap_and_large_a_exactness():
    # 1. Exact TWAP variance at N=60, tr_risk=0.0 and continuity across a = 1e-4
    N = 60
    T = 60.0
    tau = T / N
    X = 1.0
    sigma2 = 2.5e-6
    v_twap_exact = sigma2 * tau * sum(((N - j) / N * X) ** 2 for j in range(1, N))
    e_twap_exact = 2.5e-7 / tau * (X**2 / N)

    lams_small = np.array([0.0, 5.6e-17], dtype=np.float64)
    E_s, V_s, _ = compute_efficient_frontier(
        lq_time=60,
        nm_trades=60,
        lambdas=lams_small,
        total_shares=X,
        single_step_var=sigma2,
        eta=2.5e-7,
        gamma=0.0,
        epsilon=0.0,
    )
    assert E_s[0] == pytest.approx(e_twap_exact, rel=1e-12)
    assert V_s[0] == pytest.approx(v_twap_exact, rel=1e-12)
    # Monotonicity across a = 1e-4 boundary: V strictly decreases, E non-decreases
    assert V_s[1] <= V_s[0]
    assert E_s[1] >= E_s[0] - 1e-15

    # Check continuity right across a = 1e-4 and a = 300 for N=60 and N=1000
    for n_trades in (60, 1000):
        eta_val = 2.5e-7

        # Choose tr_risk values placing a just below/above 1e-4 and 300
        def lam_for_a(a_target):
            kt_target = a_target / n_trades
            k_hat = 2.0 * np.sinh(0.5 * kt_target) / (T / n_trades)
            return float(k_hat**2 * eta_val / sigma2)

        lams_boundary = np.array(
            [
                lam_for_a(0.0),
                lam_for_a(0.999999e-4),
                lam_for_a(1.000001e-4),
                lam_for_a(299.999999),
                lam_for_a(300.000001),
            ],
            dtype=np.float64,
        )
        E_b, V_b, U_b = compute_efficient_frontier(
            lq_time=n_trades,
            nm_trades=n_trades,
            lambdas=lams_boundary,
            total_shares=1.0,
            single_step_var=sigma2,
            eta=eta_val,
            gamma=0.0,
            epsilon=0.0,
        )
        assert np.all(np.isfinite(E_b))
        assert np.all(np.isfinite(V_b))
        assert np.all(np.isfinite(U_b))
        assert np.all(np.diff(E_b) >= -1e-12)
        assert np.all(np.diff(V_b) <= 1e-12)
        assert abs(E_b[2] - E_b[1]) / E_b[1] < 1e-9
        assert abs(V_b[2] - V_b[1]) / V_b[1] < 1e-6
        assert abs(E_b[4] - E_b[3]) / E_b[3] < 1e-6
        assert abs(V_b[4] - V_b[3]) / max(V_b[3], 1e-30) < 1e-5

    # 2. Direct exactness check for large-a regime: T=60, N=1000, a=301
    T_hi, N_hi, a_hi = 60.0, 1000, 301.0
    eta_hi, sigma2_hi = 1.0, 1.0
    kt_hi = a_hi / N_hi
    lam_hi = (2.0 * np.sinh(0.5 * kt_hi) / (T_hi / N_hi)) ** 2 * eta_hi / sigma2_hi
    E_hi, V_hi, _ = compute_efficient_frontier(
        lq_time=T_hi,
        nm_trades=N_hi,
        lambdas=np.array([lam_hi]),
        total_shares=1.0,
        single_step_var=sigma2_hi,
        eta=eta_hi,
        gamma=0.0,
        epsilon=0.0,
    )
    # Exact formula using float64-safe log-space / direct evaluation at a=301
    from decimal import Decimal, getcontext

    getcontext().prec = 80
    d_kt = Decimal(str(kt_hi))
    d_a = Decimal(str(a_hi))
    d_tau = Decimal(str(T_hi / N_hi))
    d_N = Decimal(N_hi)
    d_sinh_a = (d_a.exp() - (-d_a).exp()) / Decimal(2)
    d_half = d_kt / Decimal(2)
    d_tanh_half = (d_half.exp() - (-d_half).exp()) / (d_half.exp() + (-d_half).exp())
    d_coth_a = d_sinh_a / ((d_a.exp() + (-d_a).exp()) / Decimal(2))
    d_fot = (d_tanh_half / d_tau) * (
        d_coth_a
        + d_N * (d_kt.exp() - (-d_kt).exp()) / (Decimal(2) * d_sinh_a * d_sinh_a)
    )
    e2a = np.exp(-2.0 * a_hi)
    ev = np.exp(-2.0 * kt_hi)
    st_exact = float(
        2.0
        * (T_hi / N_hi)
        * (
            (1.0 + e2a) * (ev - e2a)
            + 2.0 * (N_hi - 1.0) * e2a * (-np.expm1(-2.0 * kt_hi))
        )
        / ((1.0 - e2a) ** 2 * (-np.expm1(-2.0 * kt_hi)))
    )
    assert E_hi[0] == pytest.approx(float(d_fot), rel=1e-12)
    assert V_hi[0] == pytest.approx(0.5 * sigma2_hi * st_exact, rel=1e-12)

    # 3. Monotonicity across small-a regime for N=1 (where E[0] == E[1] == 1/T, never decreasing)
    E_n1, V_n1, _ = compute_efficient_frontier(
        lq_time=1,
        nm_trades=1,
        lambdas=np.array([0.0, 1e-18, 1e-16]),
        total_shares=1.0,
        single_step_var=1.0,
        eta=1.0,
        gamma=0.0,
        epsilon=0.0,
    )
    np.testing.assert_allclose(E_n1, np.ones(3), rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(V_n1, np.zeros(3))


def test_get_crfs_and_round_trade_list_edge_cases():
    lbl, xcrf, ycrf, scrf = get_crfs(1e-6)
    assert r"\lambda" in lbl
    assert xcrf == pytest.approx(0.85)
    lbl0, _, _, _ = get_crfs(0.0)
    assert r"\lambda" in lbl0

    # Integer input must not be mutated in-place
    int_trl = np.array([10, 10, 10], dtype=np.int64)
    out = round_trade_list(int_trl)
    assert int_trl.sum() == 30
    assert out.sum() == 30

    # All-zero trade list must not raise IndexError
    z_out = round_trade_list(np.zeros(5))
    np.testing.assert_array_equal(z_out, np.zeros(5))

    # Negative remainder must not push the last trade below zero when absorbable earlier
    neg_trl = np.array([100.6, 0.6, 0.6])
    neg_rd = round_trade_list(neg_trl)
    assert neg_rd.sum() == pytest.approx(np.around(neg_trl.sum()))
    assert np.all(neg_rd >= 0)


def test_simulation_and_plotting_functions_offline(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)

    trl = compute_ac_trade_list(lq_time=10, nm_trades=10, tr_risk=1e-6)
    prices, sf, done = simulate_trade_list(
        trl, seed=0, lq_time=10, nm_trades=10, tr_risk=1e-6
    )
    assert done
    assert 1 <= len(prices) <= 10
    assert np.isfinite(sf)

    mc_sf = simulate_ac_episodes(
        lq_time=60, nm_trades=60, tr_risk=1e-6, trs=2000, seed=42
    )
    assert mc_sf.shape == (2000,)
    assert np.all(np.isfinite(mc_sf))

    # Compare MC mean/std against analytical rounded-schedule mean/std
    E_an, V_an, _ = compute_efficient_frontier(
        lq_time=60, nm_trades=60, lambdas=np.array([1e-6])
    )
    # Monte Carlo mean should be within 5 standard errors of analytical E
    se = float(mc_sf.std(ddof=1) / np.sqrt(len(mc_sf)))
    assert abs(mc_sf.mean() - E_an[0]) < 5.0 * se
    # Monte Carlo std should be within 15% of analytical std
    assert abs(mc_sf.std(ddof=1) - np.sqrt(V_an[0])) / np.sqrt(V_an[0]) < 0.15

    plot_efficient_frontier(tr_risk=1e-6, num_points=50)
    style = plot_trade_list(lq_time=10, nm_trades=10, tr_risk=1e-6, show_trl=True)
    assert style is not None
    implement_trade_list(seed=0, lq_time=10, nm_trades=10, tr_risk=1e-6)
    get_av_std(lq_time=10, nm_trades=10, tr_risk=1e-6, trs=5)
    plt.close("all")
