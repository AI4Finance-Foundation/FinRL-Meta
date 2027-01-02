import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from meta.factors import factors as F


def _ref_avedev(series, window):
    return (
        pd.Series(series)
        .rolling(window)
        .apply(lambda x: np.abs(x - x.mean()).mean())
        .values
    )


def _ref_pearson_corr(df_, target):
    d = df_.copy()
    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    d = d.dropna(axis=1, how="all")
    d = d.dropna(axis=0, how="any")
    res = {}
    for col in d.columns.values:
        if (
            (type(d[col].values[-1]) == float or type(d[col].values[-1]) == np.float64)
            and col != "alpha084"
            and col != "alpha191-017"
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res[col] = scipy.stats.pearsonr(d[target].values, d[col].values)[0]
    return abs(pd.DataFrame(data=res, index=[0]).T).sort_values(by=[0], ascending=False)


def _ref_spearmanr_corr(df_, target):
    d = df_.copy()
    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    d = d.dropna(axis=1, how="all")
    d = d.dropna(axis=0, how="any")
    res = {}
    for col in d.columns.values:
        if (
            (type(d[col].values[-1]) == float or type(d[col].values[-1]) == np.float64)
            and col != "alpha084"
            and col != "alpha191-017"
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res[col] = scipy.stats.spearmanr(d[target].values, d[col].values)[0]
    return abs(pd.DataFrame(data=res, index=[0]).T).sort_values(by=[0], ascending=False)


def test_filter_nan_and_del_nan(capsys):
    rng = np.random.default_rng(1)
    n = 100
    f32_vals = rng.standard_normal(n).astype(np.float32)
    f32_vals[1] = np.nan
    f32_vals[2] = np.nan
    df = pd.DataFrame(
        {
            "f64_low": rng.standard_normal(n),
            "f64_high": np.where(np.arange(n) < 20, np.nan, rng.standard_normal(n)),
            "f32_col": f32_vals,
            "int_col": np.arange(n),
            "str_col": ["abc"] * n,
        }
    )
    df.loc[0, "f64_low"] = np.nan

    counts = F.filter_Nan(df)
    out = capsys.readouterr().out
    assert counts == {"f64_low": 1, "f64_high": 20, "f32_col": 2}
    assert "f64_high 20" in out
    assert "f64_low" not in out

    # Empty DataFrame
    empty = pd.DataFrame({"a": pd.Series(dtype=np.float64), "b": pd.Series(dtype=int)})
    assert F.filter_Nan(empty) == {"a": 0}

    # del_Nan drops all-NaN cols and any-NaN rows without mutating caller
    df2 = pd.DataFrame(
        {
            "keep": [1.0, np.nan, 3.0, 4.0],
            "all_nan": [np.nan, np.nan, np.nan, np.nan],
        },
        index=[10, 20, 30, 40],
    )
    cleaned = F.del_Nan(df2, ["keep", "all_nan"])
    assert list(cleaned.columns) == ["keep"]
    assert list(cleaned["keep"].values) == [1.0, 3.0, 4.0]
    assert list(cleaned.index) == [10, 30, 40]
    assert "all_nan" in df2.columns


def test_pearson_and_spearman_corr_equivalence_and_edge_cases():
    rng = np.random.default_rng(42)
    n = 400
    data = {f"f_{i}": rng.standard_normal(n) for i in range(25)}
    # Add ties, constant col, infs, all-NaN col, excluded cols, non-float col
    data["f_0"][10:20] = data["f_0"][10]
    data["f_1"][:15] = np.round(data["f_1"][:15], 1)
    data["const_col"] = np.full(n, 3.14)
    data["all_nan_col"] = np.full(n, np.nan)
    data["alpha084"] = rng.standard_normal(n)
    data["alpha191-017"] = rng.standard_normal(n)
    data["int_col"] = np.arange(n)
    data["str_col"] = ["x"] * n
    data["target"] = (
        0.7 * data["f_2"]
        - 0.5 * data["f_3"]
        + 0.3 * data["f_0"]
        + rng.standard_normal(n) * 0.2
    )
    data["target"][30:40] = np.round(data["target"][30:40], 2)
    df = pd.DataFrame(data)
    df.loc[5, "f_4"] = np.inf
    df.loc[6, "f_5"] = -np.inf
    df.loc[7, "f_6"] = np.nan
    df_orig = df.copy(deep=True)

    # Test without all-NaN col against exact reference implementations
    df_no_allnan = df.drop(columns=["all_nan_col"])
    df_no_allnan_orig = df_no_allnan.copy(deep=True)

    p_ref = _ref_pearson_corr(df_no_allnan, "target")
    p_got = F.pearson_corr(df_no_allnan, "target")
    pd.testing.assert_frame_equal(df_no_allnan, df_no_allnan_orig)
    assert list(p_got.index) == list(p_ref.index)
    np.testing.assert_allclose(
        p_got[0].values, p_ref[0].values, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert "alpha084" not in p_got.index
    assert "alpha191-017" not in p_got.index
    assert "int_col" not in p_got.index
    assert np.isnan(p_got.loc["const_col", 0])

    s_ref = _ref_spearmanr_corr(df_no_allnan, "target")
    s_got = F.spearmanr_corr(df_no_allnan, "target")
    pd.testing.assert_frame_equal(df_no_allnan, df_no_allnan_orig)
    assert set(s_got.index) == set(s_ref.index)
    np.testing.assert_allclose(
        s_got.loc[s_ref.index, 0].values,
        s_ref[0].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.isnan(s_got.loc["const_col", 0])

    # All-NaN column should be dropped cleanly instead of wiping all rows
    p_allnan = F.pearson_corr(df, "target")
    assert "all_nan_col" not in p_allnan.index
    assert len(p_allnan) == len(p_ref)
    np.testing.assert_allclose(
        p_allnan.loc[p_ref.index, 0].values,
        p_ref[0].values,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    # Caller df was never mutated in-place
    pd.testing.assert_frame_equal(df, df_orig)

    # Edge cases: empty, single-row, constant target, no float cols
    assert F.pearson_corr(df.iloc[:0], "target").empty
    assert F.spearmanr_corr(df.iloc[:0], "target").empty
    df_int_only = pd.DataFrame({"int_col": [1, 2, 3], "target": [1, 2, 3]})
    assert F.pearson_corr(df_int_only, "target").empty
    assert F.spearmanr_corr(df_int_only, "target").empty

    df_const_target = pd.DataFrame({"a": [1.0, 2.0, 3.0], "target": [5.0, 5.0, 5.0]})
    assert np.isnan(F.pearson_corr(df_const_target, "target").loc["a", 0])
    assert np.isnan(F.spearmanr_corr(df_const_target, "target").loc["a", 0])

    # Dropped all-NaN / all-inf leading columns must not shift remaining finite columns
    df_drop_leading = pd.DataFrame(
        {
            "all_nan": [np.nan, np.nan, np.nan, np.nan],
            "all_inf": [np.inf, -np.inf, np.inf, -np.inf],
            "f_perfect": [1.0, 2.0, 3.0, 4.0],
            "f_zero": [1.0, -1.0, -1.0, 1.0],
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    p_drop = F.pearson_corr(df_drop_leading, "target")
    s_drop = F.spearmanr_corr(df_drop_leading, "target")
    for res in (p_drop, s_drop):
        assert "all_nan" not in res.index
        assert "all_inf" not in res.index
        assert set(res.index) == {"f_perfect", "f_zero", "target"}
        assert np.isclose(res.loc["f_perfect", 0], 1.0)
        assert np.isclose(res.loc["f_zero", 0], 0.0)
        assert np.isclose(res.loc["target", 0], 1.0)


@pytest.mark.parametrize(
    "n,window",
    [(0, 5), (3, 5), (50, 1), (50, 5), (200, 20), (200, 60)],
)
def test_avedev_matches_rolling_apply(n, window):
    rng = np.random.default_rng(7)
    arr = 1e5 + rng.normal(0.0, 0.05, n)
    if n >= 40:
        arr[15] = np.nan
        arr[70:75] = 1e5

    ref = _ref_avedev(arr, window)
    got = F.avedev(arr, window)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # N == 0 returns all NaN; N < 0 raises ValueError
    assert np.all(np.isnan(F.avedev(arr, 0)))
    with pytest.raises(ValueError):
        F.avedev(arr, -1)


def test_ref_series_sum_dma_and_indicators():
    rng = np.random.default_rng(99)
    n = 300
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    close = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 1.0, n)), index=dates)
    high = close + rng.uniform(0.5, 3.0, n)
    low = close - rng.uniform(0.5, 3.0, n)
    open_p = close.shift(1).fillna(close.iloc[0]) + rng.normal(0.0, 0.3, n)
    volume = pd.Series(rng.uniform(1e4, 1e6, n), index=dates)
    df = pd.DataFrame(
        {
            "open_price": open_p.values,
            "high_price": high.values,
            "low_price": low.values,
            "close_price": close.values,
            "volume": volume.values,
        }
    )

    # ref equivalence across positive, zero, negative, and large shifts
    for shift in (-5, 0, 1, 10, 500):
        np.testing.assert_allclose(
            F.ref(close, shift),
            pd.Series(close).shift(shift).values,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    # series_sum equivalence with and without NaNs
    s_no_nan = rng.standard_normal(50)
    s_with_nan = s_no_nan.copy()
    s_with_nan[10] = np.nan
    for s in (s_no_nan, s_with_nan):
        for win in (0, 1, 5, 20):
            expected = (
                pd.Series(s).rolling(win).sum().values
                if win > 0
                else pd.Series(s).cumsum().values
            )
            np.testing.assert_allclose(
                F.series_sum(s, win), expected, rtol=1e-12, atol=1e-12, equal_nan=True
            )

    # dma equivalence: scalar, constant array, variable array with NaN, empty
    np.testing.assert_allclose(
        F.dma(close, 0.2),
        pd.Series(close).ewm(alpha=0.2, adjust=False).mean().values,
        rtol=1e-12,
        atol=1e-12,
    )
    a_const = np.full(n, 0.25)
    np.testing.assert_allclose(
        F.dma(close, a_const),
        pd.Series(close).ewm(alpha=0.25, adjust=False).mean().values,
        rtol=1e-12,
        atol=1e-12,
    )
    a_var = rng.uniform(0.05, 0.5, n)
    a_var[5] = np.nan
    a_clean = np.where(np.isnan(a_var), 1.0, a_var)
    y_ref = np.zeros(n)
    y_ref[0] = close.values[0]
    for i in range(1, n):
        y_ref[i] = a_clean[i] * close.values[i] + (1.0 - a_clean[i]) * y_ref[i - 1]
    np.testing.assert_allclose(F.dma(close, a_var), y_ref, rtol=1e-12, atol=1e-12)
    assert len(F.dma(np.array([]), 0.2)) == 0
    assert len(F.dma(np.array([]), np.array([]))) == 0

    # dma constant-array edge cases: alpha outside (0, 1] and NaN propagation in S
    s_small = np.array([1.0, 2.0, 3.0, 4.0])
    for alpha_val in (0.0, -0.5, 2.0):
        a_oob = np.full(len(s_small), alpha_val)
        y_exp = np.empty_like(s_small)
        y_exp[0] = s_small[0]
        for i in range(1, len(s_small)):
            y_exp[i] = alpha_val * s_small[i] + (1.0 - alpha_val) * y_exp[i - 1]
        np.testing.assert_allclose(F.dma(s_small, a_oob), y_exp, rtol=1e-12, atol=1e-12)

    s_with_nan = np.array([1.0, np.nan, 3.0, 4.0])
    got_nan_half = F.dma(s_with_nan, np.full(4, 0.5))
    got_nan_all = F.dma(s_with_nan, np.full(4, np.nan))
    assert np.isclose(got_nan_half[0], 1.0)
    assert np.all(np.isnan(got_nan_half[1:]))
    assert np.isclose(got_nan_all[0], 1.0)
    assert np.all(np.isnan(got_nan_all[1:]))

    # ref with pandas nullable ExtensionDtype (pd.NA), bool, and object sequences
    s_f64_na = pd.Series([1.0, pd.NA, 3.0, 4.0], dtype="Float64")
    s_i64_na = pd.Series([10, pd.NA, 30, 40], dtype="Int64")
    for s_ext in (s_f64_na, s_i64_na):
        for shift in (-1, 0, 1, 5):
            got_ext = F.ref(s_ext, shift)
            exp_ext = s_ext.shift(shift).values
            assert len(got_ext) == len(exp_ext)
            for g_v, e_v in zip(got_ext, exp_ext):
                if pd.isna(e_v):
                    assert pd.isna(g_v)
                else:
                    assert g_v == e_v

    s_bool = pd.Series([True, False, True])
    assert F.ref(s_bool, 0).dtype == np.bool_
    assert list(F.ref(["a", "b", "c"], 1)) == [np.nan, "a", "b"] or (
        pd.isna(F.ref(["a", "b", "c"], 1)[0])
        and list(F.ref(["a", "b", "c"], 1)[1:]) == ["a", "b"]
    )

    # MomentumFactors CCI (uses avedev) matches exact pandas rolling apply
    mom = F.MomentumFactors()
    for cci_fn, win in (
        (mom.cci_10_days, 10),
        (mom.cci_15_days, 15),
        (mom.cci_20_days, 20),
    ):
        typ = (df["high_price"] + df["low_price"] + df["close_price"]) / 3
        ref_cci = (typ - typ.rolling(win).mean()) / (0.015 * _ref_avedev(typ, win))
        got_cci = cci_fn(df)
        np.testing.assert_allclose(
            got_cci.values, ref_cci.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # generalFactors end-to-end sanity & exact checks
    gf = F.generalFactors
    for t in ("KDJ_K", "KDJ_D", "KDJ_J"):
        assert len(gf.kdj(df, t)) == n
    for t in ("BOLL_mid", "BOLL_upper", "BOLL_lower"):
        assert len(gf.roll(df["close_price"], t)) == n
    for t in ("DMI_PDI", "DMI_MDI", "DMI_ADX", "DMI_ADXR"):
        assert len(gf.dmi(df, t)) == n
    for t in ("XSII_TD1", "XSII_TD2", "XSII_TD3", "XSII_TD4"):
        res = gf.xsii(df, t)
        assert len(res) == n
        assert np.all(np.isfinite(res[20:]))
    assert len(gf.wr(df)) == n
    assert len(gf.mass(df, "MASS")) == n
    assert len(gf.mass(df, "MA_MASS")) == n

    # extraFacters.rsrs works without requiring statsmodels
    ef = F.extraFacters()
    rsrs_out = ef.rsrs(df, N=20)
    assert len(rsrs_out) == 2
    assert np.all(np.isfinite(rsrs_out.values))
