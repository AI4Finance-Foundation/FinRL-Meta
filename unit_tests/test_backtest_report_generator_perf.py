import json
import warnings

import numpy as np
import pandas as pd
import pytest

from meta.env_market_impact import backtest_report_generator as brg_mod
from meta.env_market_impact.backtest_report_generator import (
    BacktestReportGenerator,
    Chart,
)
from meta.env_market_impact.envs.utils import rolling_sharpe as orig_rolling_sharpe


def _ref_daily_avg_pov(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "avg_pov": pd.Series(dtype=np.float64),
            }
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        daily = (
            trades_df.groupby("date")
            .apply(
                lambda x: (
                    (x["pov"] * x["notional"]).sum() / x["notional"].sum() * 100
                    if x["notional"].sum() > 0
                    else 0
                )
            )
            .reset_index()
        )
    daily.columns = ["date", "avg_pov"]
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def _ref_drawdown(pv: pd.Series) -> pd.Series:
    rm = pv.expanding(min_periods=1).max()
    return (pv - rm) / rm * 100.0


def _write_backtest_csvs(tmp_path, prefix, n_train=300, n_test=120, seed=42):
    rng = np.random.default_rng(seed)
    dates_all = pd.date_range("2020-01-02", periods=n_train + n_test, freq="B")
    train_dates = dates_all[:n_train]
    test_dates = dates_all[n_train:]

    def _make_result_df(dates):
        n = len(dates)
        rets = rng.normal(0.0004, 0.012, n)
        pv = 1e6 * np.cumprod(1.0 + rets)
        brets = rng.normal(0.0003, 0.01, n)
        bv = 1e6 * np.cumprod(1.0 + brets)
        return pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "portfolio_value": pv,
                "benchmark_value": bv,
                "cash": pv * rng.uniform(0.02, 0.2, n),
                "turnover": rng.uniform(0.0, 0.15, n),
                "cost": rng.uniform(0.0, 200.0, n),
                "total_buy_value": rng.uniform(0.0, 5e4, n),
                "total_sell_value": rng.uniform(0.0, 5e4, n),
                "reward": rng.normal(0.01, 0.05, n),
            }
        )

    def _make_trades_df(dates):
        rows = []
        for d in dates:
            for _ in range(5):
                rows.append(
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "pov": float(rng.uniform(0.005, 0.08)),
                        "notional": float(rng.uniform(1e4, 2e5)),
                        "turnover_percentile": float(rng.uniform(0.0, 100.0)),
                    }
                )
        return pd.DataFrame(rows)

    train_path = str(tmp_path / f"{prefix}_train.csv")
    test_path = str(tmp_path / f"{prefix}_test.csv")
    blank_path = str(tmp_path / f"{prefix}_blank.csv")
    tr_train_path = str(tmp_path / f"{prefix}_trades_train.csv")
    tr_test_path = str(tmp_path / f"{prefix}_trades_test.csv")
    tr_blank_path = str(tmp_path / f"{prefix}_trades_blank.csv")

    _make_result_df(train_dates).to_csv(train_path, index=False)
    _make_result_df(test_dates).to_csv(test_path, index=False)
    # Include pre-test dates in blank CSV to test date trimming
    blank_dates = pd.date_range("2020-01-02", periods=n_train + n_test + 40, freq="B")
    _make_result_df(blank_dates).to_csv(blank_path, index=False)

    _make_trades_df(train_dates[:60]).to_csv(tr_train_path, index=False)
    _make_trades_df(test_dates[:60]).to_csv(tr_test_path, index=False)
    _make_trades_df(test_dates[:60]).to_csv(tr_blank_path, index=False)

    return (
        train_path,
        test_path,
        blank_path,
        tr_train_path,
        tr_test_path,
        tr_blank_path,
    )


def test_daily_avg_pov_matches_reference_and_edge_cases():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2020-01-02", periods=120, freq="B")
    rows = []
    for i, d in enumerate(dates):
        for k in range(4):
            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "pov": float(rng.uniform(0.001, 0.09)),
                    "notional": 0.0 if i == 10 else float(rng.uniform(1e3, 1e5)),
                }
            )
    trades = pd.DataFrame(rows)
    trades.loc[5, "notional"] = np.nan
    trades.loc[6, "pov"] = np.nan

    ref = _ref_daily_avg_pov(trades)
    got = BacktestReportGenerator._daily_avg_pov(trades)
    assert list(got.columns) == ["date", "avg_pov"]
    assert (got["date"].values == ref["date"].values).all()
    np.testing.assert_allclose(
        got["avg_pov"].values, ref["avg_pov"].values, rtol=1e-12, atol=1e-12
    )
    assert got.loc[10, "avg_pov"] == 0.0

    # Non-ISO date strings (MM/DD/YYYY) must still sort chronologically
    non_iso = pd.DataFrame(
        {
            "date": ["1/10/2020", "1/10/2020", "2/3/2020", "10/1/2020"],
            "pov": [0.02, 0.04, 0.01, 0.05],
            "notional": [100.0, 300.0, 200.0, 400.0],
        }
    )
    out_non_iso = BacktestReportGenerator._daily_avg_pov(non_iso)
    assert list(out_non_iso["date"]) == list(
        pd.to_datetime(["2020-01-10", "2020-02-03", "2020-10-01"])
    )
    np.testing.assert_allclose(out_non_iso["avg_pov"].values, [3.5, 1.0, 5.0])

    # NaT date dropped cleanly; empty df returns empty typed DataFrame
    with_nat = pd.DataFrame(
        {
            "date": [pd.NaT, "2020-01-02"],
            "pov": [0.05, 0.03],
            "notional": [100.0, 200.0],
        }
    )
    out_nat = BacktestReportGenerator._daily_avg_pov(with_nat)
    assert len(out_nat) == 1
    assert np.isclose(out_nat["avg_pov"].iloc[0], 3.0)

    empty_out = BacktestReportGenerator._daily_avg_pov(pd.DataFrame())
    assert empty_out.empty
    assert list(empty_out.columns) == ["date", "avg_pov"]


def test_fast_rolling_sharpe_and_drawdown_parity(monkeypatch):
    rng = np.random.default_rng(77)
    rets = pd.Series(rng.normal(0.0005, 0.015, 400))
    # Include constant window (>= 63 identical values -> std == 0 -> 0.0) and interior NaN
    rets.iloc[210:275] = 0.001
    rets.iloc[300] = np.nan

    ref_rs = orig_rolling_sharpe(rets, window=63, min_periods=21)
    got_rs = BacktestReportGenerator._fast_rolling_sharpe(
        rets, window=63, min_periods=21
    )
    np.testing.assert_allclose(
        got_rs.values, ref_rs.values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert got_rs.iloc[274] == 0.0
    assert np.isnan(got_rs.iloc[0])
    assert np.isclose(got_rs.iloc[300], ref_rs.iloc[300], rtol=1e-12, atol=1e-12)

    # Monkeypatching module-level rolling_sharpe must still be respected
    called = {}

    def custom_rs(r, window=252, min_periods=180):
        called["args"] = (len(r), window, min_periods)
        return pd.Series(np.zeros(len(r)))

    monkeypatch.setattr(brg_mod, "rolling_sharpe", custom_rs)
    out_custom = BacktestReportGenerator._fast_rolling_sharpe(
        rets, window=30, min_periods=10
    )
    assert called["args"] == (400, 30, 10)
    assert len(out_custom) == 400

    # Drawdown parity across NaN and zero cases
    for vals in [
        [100.0, 120.0, 90.0, 110.0],
        [np.nan, 100.0, 80.0, 95.0],
        [100.0, np.nan, 80.0],
        [0.0, 0.0],
        [],
    ]:
        s = pd.Series(vals, dtype=np.float64)
        np.testing.assert_allclose(
            BacktestReportGenerator._compute_drawdown(s),
            _ref_drawdown(s).to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


def test_align_train_test_rolling_sharpe_chronological_and_overlapping(monkeypatch):
    rng = np.random.default_rng(19)
    dates = pd.date_range("2020-01-02", periods=350, freq="B")
    r_all = rng.normal(0.0002, 0.01, 350)
    b_all = rng.normal(0.0001, 0.01, 350)

    # Chronological fast path (default window=252, min_periods=180)
    tr_r, te_r, tr_b, te_b = BacktestReportGenerator._align_train_test_rolling_sharpe(
        dates[:250].to_numpy(),
        r_all[:250],
        b_all[:250],
        dates[250:].to_numpy(),
        r_all[250:],
        b_all[250:],
    )
    ref_r = orig_rolling_sharpe(pd.Series(r_all)).to_numpy()
    ref_b = orig_rolling_sharpe(pd.Series(b_all)).to_numpy()
    np.testing.assert_allclose(
        tr_r, ref_r[:250], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_r, ref_r[250:], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        tr_b, ref_b[:250], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_b, ref_b[250:], rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Overlapping dates must NOT raise ValueError on assignment
    tr_ov, te_ov, tr_bov, te_bov = (
        BacktestReportGenerator._align_train_test_rolling_sharpe(
            dates[:250].to_numpy(),
            r_all[:250],
            b_all[:250],
            dates[245:].to_numpy(),
            r_all[245:],
            b_all[245:],
        )
    )
    assert len(tr_ov) == 250
    assert len(te_ov) == 105
    assert len(tr_bov) == 250
    assert len(te_bov) == 105

    # Unsorted train_dates with sorted test_dates where boundary train[-1] <= test[0]
    long_dates = pd.date_range("2020-01-01", periods=272, freq="B").to_numpy()
    long_r = rng.normal(0.0005, 0.012, 272)
    long_b = rng.normal(0.0003, 0.01, 272)
    rev_tr = np.arange(251, -1, -1)
    fwd_te = np.arange(252, 272)
    tr_rev, te_rev, tr_brev, te_brev = (
        BacktestReportGenerator._align_train_test_rolling_sharpe(
            long_dates[rev_tr],
            long_r[rev_tr],
            long_b[rev_tr],
            long_dates[fwd_te],
            long_r[fwd_te],
            long_b[fwd_te],
        )
    )
    ref_long_r = orig_rolling_sharpe(pd.Series(long_r)).to_numpy()
    ref_long_b = orig_rolling_sharpe(pd.Series(long_b)).to_numpy()
    np.testing.assert_allclose(
        tr_rev, ref_long_r[:252], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_rev, ref_long_r[252:], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        tr_brev, ref_long_b[:252], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_brev, ref_long_b[252:], rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # Sorted train_dates with unsorted test_dates interleaving earlier date
    tr_int, te_int, _, _ = BacktestReportGenerator._align_train_test_rolling_sharpe(
        long_dates[1:253],
        long_r[1:253],
        long_b[1:253],
        long_dates[[253, 254, 0]],
        long_r[[253, 254, 0]],
        long_b[[253, 254, 0]],
    )
    np.testing.assert_allclose(
        tr_int, ref_long_r[1:253], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_int, ref_long_r[[0, 253, 254]], rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # n_train == 0 with unsorted test_dates and n_test == 0 with unsorted train_dates
    rev_sub = np.arange(199, -1, -1)
    tr0, te0, trb0, teb0 = BacktestReportGenerator._align_train_test_rolling_sharpe(
        np.empty(0, dtype=long_dates.dtype),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        long_dates[rev_sub],
        long_r[rev_sub],
        long_b[rev_sub],
    )
    assert len(tr0) == 0 and len(trb0) == 0
    np.testing.assert_allclose(
        te0, ref_long_r[:200], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        teb0, ref_long_b[:200], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert np.all(np.isfinite(te0[180:]))

    tr1, te1, trb1, teb1 = BacktestReportGenerator._align_train_test_rolling_sharpe(
        long_dates[rev_sub],
        long_r[rev_sub],
        long_b[rev_sub],
        np.empty(0, dtype=long_dates.dtype),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )
    assert len(te1) == 0 and len(teb1) == 0
    np.testing.assert_allclose(
        tr1, ref_long_r[:200], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        trb1, ref_long_b[:200], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert np.all(np.isfinite(tr1[180:]))

    # NaT in train_dates must bypass the zero-sort fast path and sort chronologically
    nat_long_dates = long_dates[:252].copy()
    nat_long_dates[5] = np.datetime64("NaT")
    tr_nat_l, te_nat_l, _, _ = BacktestReportGenerator._align_train_test_rolling_sharpe(
        nat_long_dates,
        long_r[:252],
        long_b[:252],
        long_dates[252:],
        long_r[252:],
        long_b[252:],
    )
    comb_dates = np.concatenate((nat_long_dates, long_dates[252:]))
    comb_r = np.concatenate((long_r[:252], long_r[252:]))
    nat_order = np.argsort(comb_dates, kind="mergesort")
    assert np.isnat(comb_dates[nat_order[-1]])
    assert not np.array_equal(nat_order, np.arange(len(nat_order)))
    ref_nat_l = orig_rolling_sharpe(pd.Series(comb_r[nat_order])).to_numpy()
    nat_train_mask = nat_order < 252
    np.testing.assert_allclose(
        tr_nat_l, ref_nat_l[nat_train_mask], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_nat_l, ref_nat_l[~nat_train_mask], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert not np.allclose(tr_nat_l[180:], ref_long_r[180:252], equal_nan=True)

    # Monkeypatched rolling_sharpe wrapping orig_rolling_sharpe (expects pd.Series)
    # and a custom monkeypatch returning a raw np.ndarray
    def wrapped_rs(r, window=252, min_periods=180):
        assert isinstance(r, pd.Series)
        return orig_rolling_sharpe(r, window=window, min_periods=min_periods)

    monkeypatch.setattr(brg_mod, "rolling_sharpe", wrapped_rs)
    tr_m, te_m, _, _ = BacktestReportGenerator._align_train_test_rolling_sharpe(
        long_dates[:252],
        long_r[:252],
        long_b[:252],
        long_dates[252:],
        long_r[252:],
        long_b[252:],
    )
    np.testing.assert_allclose(
        tr_m, ref_long_r[:252], rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        te_m, ref_long_r[252:], rtol=1e-12, atol=1e-12, equal_nan=True
    )

    monkeypatch.setattr(
        brg_mod,
        "rolling_sharpe",
        lambda r, window=252, min_periods=180: np.zeros(len(r), dtype=np.float64),
    )
    tr_nd, te_nd, _, _ = BacktestReportGenerator._align_train_test_rolling_sharpe(
        long_dates[:5],
        long_r[:5],
        long_b[:5],
        long_dates[5:10],
        long_r[5:10],
        long_b[5:10],
    )
    assert np.all(tr_nd == 0.0) and np.all(te_nd == 0.0)


def test_end_to_end_report_generator_offline(tmp_path):
    tr1, te1, bl1, ttr1, tte1, tbl1 = _write_backtest_csvs(tmp_path, "b1", seed=1)
    tr2, te2, bl2, ttr2, tte2, tbl2 = _write_backtest_csvs(tmp_path, "b2", seed=2)

    summary = {
        "benchmark_ticker": "SPY",
        "backtests": [
            {
                "run_type": "drl",
                "drl_agent": "ppo",
                "impact_model": "linear",
                "initial_capital": 1_000_000,
                "eta_dd": 0.1,
                "learning_rate": 3e-4,
                "results_csv_train": tr1,
                "results_csv_test": te1,
                "results_csv_test_blank": bl1,
                "trades_csv_train": ttr1,
                "trades_csv_test": tte1,
                "trades_csv_test_blank": tbl1,
                "epoch_stats_train": [
                    {"epoch": 1, "annualized_return": 5.0, "annualized_sharpe": 1.2},
                    {"epoch": 2, "annualized_return": 6.5, "annualized_sharpe": 1.4},
                ],
                "epoch_stats_test_blank": [
                    {"epoch": 1, "annualized_return": 4.0, "annualized_sharpe": 0.9},
                ],
            },
            {
                "run_type": "drl",
                "drl_agent": "ppo",
                "impact_model": "linear",
                "initial_capital": 1_000_000,
                "eta_dd": 0.5,
                "learning_rate": 3e-4,
                "results_csv_train": tr2,
                "results_csv_test": te2,
                "results_csv_test_blank": bl2,
                "trades_csv_train": ttr2,
                "trades_csv_test": tte2,
                "trades_csv_test_blank": tbl2,
                "epoch_stats_train": [
                    {"epoch": 1, "annualized_return": 3.0, "annualized_sharpe": 0.8},
                ],
                "epoch_stats_test_blank": [],
            },
        ],
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    gen = BacktestReportGenerator(str(summary_path))
    assert len(gen._backtests) == 2
    # eta_dd and learning_rate are perfectly correlated -> only higher-priority eta_dd kept
    assert gen._varying_keys == {"eta_dd"}
    assert len(gen._table_data) == 6
    assert gen._backtests[0]["add_benchmark"] is True
    assert gen._backtests[1]["add_benchmark"] is False

    # Cumulative cost continues smoothly from train end into test start
    bt0 = gen._backtests[0]
    assert np.isclose(
        bt0["df_test"]["cumulative_cost"].iloc[0],
        bt0["df_test"]["cost"].iloc[0] + bt0["df_train"]["cumulative_cost"].iloc[-1],
    )

    # Blank slate trimmed to test start date
    assert bt0["df_test_blank"]["date"].min() >= bt0["df_test"]["date"].min()

    # Pure helpers work offline without plotly
    pov_bins = np.linspace(0, 10, 21)
    pctl_bins = np.linspace(0, 100, 21)
    pov_hw, pctl_hw = BacktestReportGenerator._compute_pov_histograms(
        bt0["trades_train"], pov_bins, pctl_bins
    )
    assert len(pov_hw) == 20
    assert len(pctl_hw) == 20
    assert np.isclose(pov_hw.sum(), bt0["trades_train"]["notional"].sum())

    xs, ys = BacktestReportGenerator._extract_epoch_series(
        bt0["epoch_stats"]["train"], "annualized_return"
    )
    assert xs == [1, 2]
    assert ys == [5.0, 6.5]

    html = BacktestReportGenerator._wrap_html(["<div>chart</div>"])
    assert "<title>Backtest Performance Report</title>" in html
    assert "<div>chart</div>" in html

    if brg_mod.go is None:
        with pytest.raises(ModuleNotFoundError, match="plotly"):
            gen.make_chart(Chart.PORTFOLIO_VALUE)
