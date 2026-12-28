import copy
import gzip
import json
import pickle
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from glum import GeneralizedAdditiveRegressor, TweedieDistribution
from glum._gam_inference import chi2_mixture_sf

REFERENCE_DIR = Path(__file__).parent / "gam_reference"

# The mgcv reference cases, written in glum's formula syntax:
# (formula, family, link, weight column, use log(exposure) as offset)
CASES = {
    "fit_gaussian": (
        "y_gaussian ~ s(x1) + s(x2, bs='cr') + s(x3)",
        "normal",
        "identity",
        "w",
        False,
    ),
    "fit_poisson": (
        "y_poisson ~ s(x1) + s(x2, bs='cr') + s(x3)",
        "poisson",
        "log",
        None,
        True,
    ),
    "fit_binomial": (
        "y_binomial ~ s(x1) + s(xc, bs='cc')",
        "binomial",
        "logit",
        None,
        False,
    ),
    "fit_gamma": ("y_gamma ~ s(x1) + s(x2, bs='cr')", "gamma", "log", "w", False),
    "fit_tweedie": (
        "y_tweedie ~ s(x1) + s(x2, bs='cr')",
        TweedieDistribution(1.5),
        "log",
        None,
        False,
    ),
    "fit_re_gaussian": (
        "y_re ~ s(x1) + s(g, bs='re')",
        "normal",
        "identity",
        None,
        False,
    ),
    "fit_re_poisson": (
        "y_re_poisson ~ s(x1) + s(g, bs='re')",
        "poisson",
        "log",
        None,
        False,
    ),
    "fit_re2_gaussian": (
        "y_re ~ s(x1) + s(g, bs='re') + s(g2, bs='re')",
        "normal",
        "identity",
        None,
        False,
    ),
    "fit_re2_poisson": (
        "y_re_poisson ~ s(x1) + s(g, bs='re') + s(g2, bs='re')",
        "poisson",
        "log",
        None,
        False,
    ),
    "fit_by_gaussian": (
        "y_by ~ g2 + s(x1, by=g2)",
        "normal",
        "identity",
        None,
        False,
    ),
    "fit_te_gaussian": (
        "y_te ~ te(x1, x2, bs='ps', k=6)",
        "normal",
        "identity",
        None,
        False,
    ),
    "fit_select_gaussian": (
        "y_gaussian ~ s(x1, select=True) + s(x2, bs='cr', select=True)"
        " + s(x3, select=True)",
        "normal",
        "identity",
        "w",
        False,
    ),
}


@cache
def _load(name: str) -> dict:
    with gzip.open(REFERENCE_DIR / f"{name}.json.gz", "rt") as f:
        return json.load(f)


def _categorize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["g"] = pd.Categorical(df["g"], categories=[f"g{i}" for i in range(1, 9)])
    df["g2"] = pd.Categorical(df["g2"], categories=["a", "b", "c"])
    return df


@cache
def _data() -> pd.DataFrame:
    return _categorize(pd.read_csv(REFERENCE_DIR / "data.csv"))


@cache
def _newdata() -> pd.DataFrame:
    return _categorize(pd.read_csv(REFERENCE_DIR / "newdata.csv"))


def _fit(case: str, **kwargs) -> GeneralizedAdditiveRegressor:
    formula, family, link, weight, offset = CASES[case]
    data = _data()
    model = GeneralizedAdditiveRegressor(
        formula=formula, family=family, link=link, **kwargs
    )
    model.fit(
        data,
        sample_weight=None if weight is None else data[weight].to_numpy(),
        offset=np.log(data["exposure"].to_numpy()) if offset else None,
    )
    return model


def _offset(case: str, df: pd.DataFrame):
    return np.log(df["exposure"].to_numpy()) if CASES[case][4] else None


def _all_coef(model) -> np.ndarray:
    return np.concatenate([[model.intercept_], model.coef_])


def _smooth_edf(model) -> np.ndarray:
    return np.array([t.edf for t in model.smooth_terms_])


@pytest.mark.parametrize("case", CASES)
def test_fixed_sp_matches_mgcv(case):
    ref = _load(case)
    fit = ref["fits"]["fixed"]
    model = _fit(case, smoothing="fixed", sp=ref["fixed_sp"])

    np.testing.assert_allclose(model.sp_, fit["sp"])
    b_ref = np.asarray(fit["coefficients"])
    np.testing.assert_allclose(
        _all_coef(model), b_ref, rtol=1e-8, atol=1e-9 * np.abs(b_ref).max()
    )
    np.testing.assert_allclose(
        model.linear_predictor(_data(), offset=_offset(case, _data())),
        fit["linear_predictors"],
        rtol=1e-8,
        atol=1e-9,
    )
    np.testing.assert_allclose(model.edf_, fit["edf"], atol=1e-7)
    np.testing.assert_allclose(model.edf_total_, fit["edf_total"], rtol=1e-8)
    np.testing.assert_allclose(_smooth_edf(model), fit["smooth_edf"], rtol=1e-7)
    np.testing.assert_allclose(model.scale_, fit["scale"], rtol=1e-8)
    Vp = np.asarray(fit["Vp"])
    np.testing.assert_allclose(
        model.covariance_matrix_, Vp, atol=1e-7 * np.abs(Vp).max()
    )
    Ve = np.asarray(fit["Ve"])
    np.testing.assert_allclose(
        model.covariance_matrix(kind="frequentist"), Ve, atol=1e-7 * np.abs(Ve).max()
    )


@pytest.mark.parametrize("case", CASES)
def test_reml_criterion_matches_mgcv(case):
    # At mgcv's REML smoothing parameters, the criterion (with the dispersion
    # profiled out) and the reported scale must agree with mgcv.
    fit = _load(case)["fits"]["reml_newton"]
    model = _fit(case, smoothing="fixed", sp=fit["sp"])
    np.testing.assert_allclose(model.reml_score_, fit["criterion"], rtol=1e-7)
    np.testing.assert_allclose(model.scale_, fit["scale"], rtol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_reml_estimation_matches_mgcv(case):
    fit = _load(case)["fits"]["reml_newton"]
    model = _fit(case)
    assert model.converged_
    # The criterion is flat in the smoothing parameters of smooths that are
    # nearly in their null space, so compare the optimum rather than the
    # smoothing parameters.
    assert model.reml_score_ <= fit["criterion"] + 2e-3
    np.testing.assert_allclose(model.reml_score_, fit["criterion"], atol=2e-3)
    np.testing.assert_allclose(_smooth_edf(model), fit["smooth_edf"], atol=1e-2)
    np.testing.assert_allclose(
        model.linear_predictor(_data(), offset=_offset(case, _data())),
        fit["linear_predictors"],
        atol=1e-3,
    )
    np.testing.assert_allclose(model.scale_, fit["scale"], rtol=1e-3)


@pytest.mark.parametrize("case", CASES)
def test_efs_estimation_matches_mgcv(case):
    fits = _load(case)["fits"]
    model = _fit(case, optimizer="efs")
    # EFS stops near, but not exactly at, the REML optimum (mgcv's EFS too,
    # and it often stops earlier). For families other than the Gaussian, it
    # also ignores the dependence of the IRLS weights on the smoothing
    # parameters.
    assert model.reml_score_ <= fits["reml_efs"]["criterion"] + 1e-3
    np.testing.assert_allclose(
        model.edf_total_,
        fits["reml_newton"]["edf_total"],
        rtol=1e-2 if "gaussian" in case else 5e-2,
    )


def test_reml_sp_close_to_mgcv_for_well_determined_terms():
    # Smoothing parameters of clearly nonlinear smooths are well determined.
    for case in ["fit_binomial", "fit_gamma", "fit_re_gaussian", "fit_te_gaussian"]:
        fit = _load(case)["fits"]["reml_newton"]
        model = _fit(case)
        np.testing.assert_allclose(np.log(model.sp_), np.log(fit["sp"]), atol=1e-3)


@pytest.mark.parametrize("case", CASES)
def test_partial_effects_and_prediction_on_new_data(case):
    ref = _load(case)
    fit = ref["fits"]["fixed"]
    model = _fit(case, smoothing="fixed", sp=ref["fixed_sp"])
    newdata = _newdata()

    np.testing.assert_allclose(
        model.linear_predictor(newdata, offset=_offset(case, newdata)),
        fit["newdata_link"]["fit"],
        rtol=1e-8,
        atol=1e-9,
    )
    X = np.column_stack([np.ones(len(newdata)), model._convert_from_df(newdata).A])
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, model.covariance_matrix_, X))
    np.testing.assert_allclose(se, fit["newdata_link"]["se"], rtol=1e-6)
    terms = fit["newdata_terms"]
    labels = {t.label for t in model.smooth_terms_}
    checked = 0
    for j, column in enumerate(terms["columns"]):
        if column not in labels:
            continue
        effect = model.partial_effect(newdata, column)
        expected_fit = np.asarray(terms["fit"])[:, j]
        expected_se = np.asarray(terms["se"])[:, j]
        np.testing.assert_allclose(effect["fit"], expected_fit, atol=1e-9)
        np.testing.assert_allclose(effect["se"], expected_se, rtol=1e-6, atol=1e-9)
        checked += 1
    assert checked == len(model.smooth_terms_)


def test_random_effect_variance_components():
    # With an identity penalty, the random effect standard deviation is
    # sqrt(scale / sp), as in mgcv's gam.vcomp.
    vcomp = _load("vcomp_re")["vcomp"]["gaussian"]
    fit = _load("fit_re_gaussian")["fits"]["reml_newton"]
    model = _fit("fit_re_gaussian")
    re_term = model.smooth_terms_[1]
    assert re_term.label == "s(g)"
    np.testing.assert_allclose(re_term.sp[0], vcomp["sp"][1], rtol=1e-3)
    sd = np.sqrt(fit["reml_scale"] / re_term.sp[0])
    np.testing.assert_allclose(sd, vcomp["std_dev"][1], rtol=1e-3)
    np.testing.assert_allclose(np.sqrt(fit["reml_scale"]), vcomp["std_dev"][2])


def test_sp_mapping_and_formula_sp():
    ref = _load("fit_gaussian")
    sp = dict(zip(["s(x1)", "s(x2)", "s(x3)"], ref["fixed_sp"]))
    by_mapping = _fit("fit_gaussian", smoothing="fixed", sp=sp)
    by_list = _fit("fit_gaussian", smoothing="fixed", sp=ref["fixed_sp"])
    np.testing.assert_allclose(by_mapping.coef_, by_list.coef_)

    # A smoothing parameter given in the formula is held fixed during REML.
    data = _data()
    model = GeneralizedAdditiveRegressor(
        formula="y_gaussian ~ s(x1, sp=3) + s(x2, bs='cr')"
    ).fit(data)
    assert model.smooth_terms_[0].sp == [3.0]
    assert model.smooth_terms_[1].sp[0] != 3.0

    # A partial mapping fixes some smoothing parameters and estimates others.
    model = GeneralizedAdditiveRegressor(
        formula="y_gaussian ~ s(x1) + s(x2, bs='cr')", sp={"s(x2)": 5.0}
    ).fit(data)
    assert model.smooth_terms_[1].sp == [5.0]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(formula=None), "requires a formula"),
        (dict(smoothing="gcv"), "smoothing must be"),
        (dict(optimizer="newton"), "optimizer must be"),
        (dict(smoothing="fixed"), "needs smoothing parameters"),
        (dict(sp=[1.0]), "one value per penalty"),
        (dict(sp={"s(x9)": 1.0}), "unknown smooth terms"),
        (dict(sp=[-1.0, 1.0]), "non-negative"),
        (dict(solver="lbfgs"), "supports the solvers"),
    ],
)
def test_invalid_arguments(kwargs, match):
    params = dict(formula="y_gaussian ~ s(x1) + s(x2)")
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        GeneralizedAdditiveRegressor(**params).fit(_data())


def test_pickle_and_clone():
    model = _fit("fit_by_gaussian")
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(_newdata()), model.predict(_newdata()))
    np.testing.assert_allclose(
        restored.partial_effect(_newdata(), "s(x1):g2b"),
        model.partial_effect(_newdata(), "s(x1):g2b"),
    )

    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    assert not hasattr(cloned, "coef_")
    assert copy.deepcopy(model).sp_.tolist() == model.sp_.tolist()


def test_partial_effect_for_factor_by_expression_sums_levels():
    model = _fit("fit_by_gaussian")
    newdata = _newdata()
    total = model.partial_effect(newdata, "s(x1, by=g2)")["fit"]
    parts = sum(
        model.partial_effect(newdata, f"s(x1):g2{level}")["fit"]
        for level in ["a", "b", "c"]
    )
    np.testing.assert_allclose(total, parts)
    with pytest.raises(ValueError, match="Unknown smooth term"):
        model.partial_effect(newdata, "s(x7)")


def test_partial_effect_with_intercept_uncertainty():
    model = _fit("fit_gaussian")
    plain = model.partial_effect(_newdata(), "s(x1)")
    with_mean = model.partial_effect(_newdata(), "s(x1)", include_intercept=True)
    np.testing.assert_allclose(plain["fit"], with_mean["fit"])
    assert np.all(with_mean["se"] >= plain["se"] - 1e-12)


def test_monotonic_smooth():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.uniform(0, 1, n)
    z = rng.uniform(0, 1, n)
    # Increasing in x with a dip that an unconstrained fit would follow.
    y = 2 * x + 0.4 * np.sin(12 * x) + np.sin(2 * np.pi * z) + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"x": x, "z": z, "y": y})
    grid = pd.DataFrame({"x": np.linspace(0, 1, 101), "z": 0.5})

    free = GeneralizedAdditiveRegressor(formula="y ~ s(x, k=20) + s(z)").fit(df)
    assert np.any(np.diff(free.partial_effect(grid, "s(x)")["fit"]) < -1e-6)

    constrained = GeneralizedAdditiveRegressor(
        formula="y ~ s(x, k=20) + s(z)", monotonic_constraints={"x": "increasing"}
    ).fit(df)
    assert np.all(np.diff(constrained.partial_effect(grid, "s(x)")["fit"]) >= -1e-8)

    with pytest.raises(ValueError, match="only supported for bs='ps'"):
        GeneralizedAdditiveRegressor(
            formula="y ~ s(x, bs='cr') + s(z)",
            monotonic_constraints={"x": "increasing"},
        ).fit(df)


def test_robust_covariance():
    model = _fit("fit_poisson", smoothing="fixed", sp=_load("fit_poisson")["fixed_sp"])
    data = _data()
    offset = _offset("fit_poisson", data)
    robust = model.covariance_matrix(data, robust=True, offset=offset)
    assert robust.shape == model.covariance_matrix_.shape
    np.testing.assert_allclose(robust, robust.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(robust) > -1e-12)
    clustered = model.covariance_matrix(
        data, clusters=data["g"].cat.codes.to_numpy(), offset=offset
    )
    assert clustered.shape == robust.shape
    with pytest.raises(ValueError, match="need X"):
        model.covariance_matrix(robust=True)


def test_information_criteria_use_edf():
    model = _fit("fit_re_gaussian")
    data = _data()
    y = data["y_re"].to_numpy()
    mu = model.predict(data)
    k = model.edf_total_ + 1
    ll = model.family_instance.log_likelihood(y, mu, dispersion=model.scale_)
    np.testing.assert_allclose(model.aic(data, None), -2 * ll + 2 * k)
    np.testing.assert_allclose(model.bic(data, None), -2 * ll + np.log(len(y)) * k)


def test_ridge_on_parametric_terms():
    data = _data()
    formula = "y_by ~ g2 + s(x1)"
    free = GeneralizedAdditiveRegressor(formula=formula).fit(data)
    ridge = GeneralizedAdditiveRegressor(formula=formula, alpha=10.0).fit(data)
    parametric = [i for i, n in enumerate(free.feature_names_) if n.startswith("g2")]
    assert np.all(np.abs(ridge.coef_[parametric]) < np.abs(free.coef_[parametric]))


def test_smooth_table():
    model = _fit("fit_te_gaussian")
    table = model.smooth_table()
    assert list(table.index) == ["te(x1,x2)"]
    np.testing.assert_allclose(table["edf"].iloc[0], model.edf_total_ - 1)
    assert table["n_coef"].iloc[0] == 35


def test_no_smooth_terms_warns():
    with pytest.warns(UserWarning, match="no smooth terms"):
        model = GeneralizedAdditiveRegressor(formula="y_gaussian ~ x1").fit(_data())
    assert model.smooth_terms_ == []


@pytest.mark.parametrize("mode", ["fixed", "reml_newton"])
@pytest.mark.parametrize("case", CASES)
def test_smooth_table_matches_mgcv(case, mode):
    # The smooth term tests of summary.gam, at mgcv's smoothing parameters.
    fit = _load(case)["fits"][mode]
    model = _fit(case, smoothing="fixed", sp=fit["sp"])
    table = model.smooth_table()
    expected = pd.DataFrame(
        fit["s_table"]["values"],
        index=fit["s_table"]["rows"],
        columns=fit["s_table"]["columns"],
    )
    assert list(table.index) == list(expected.index)
    statistic = "F" if "F" in expected.columns else "Chi.sq"
    assert ("F" if statistic == "F" else "chi2") in table.columns
    np.testing.assert_allclose(table["edf"], expected["edf"], rtol=1e-6)
    ref_df = table["ref_df"].to_numpy()
    expected_ref_df = expected["Ref.df"].to_numpy()
    if case == "fit_re2_poisson" and mode == "fixed":
        # s(g2) is collinear with the intercept; whether mgcv counts the
        # numerically zero direction in the rank depends on rounding. The
        # statistic and p-value are unaffected.
        ref_df, expected_ref_df = ref_df[:2], expected_ref_df[:2]
    np.testing.assert_allclose(ref_df, expected_ref_df, rtol=1e-6)
    chi2 = table["F" if statistic == "F" else "chi2"] * (
        table["ref_df"] if statistic == "F" else 1
    )
    expected_chi2 = expected[statistic] * (
        expected["Ref.df"] if statistic == "F" else 1
    )
    np.testing.assert_allclose(chi2, expected_chi2, rtol=1e-6)
    # mgcv computes the probabilities with Davies' method to within 2e-5.
    np.testing.assert_allclose(table["p_value"], expected["p-value"], atol=3e-5)


@pytest.mark.parametrize("q", [0.01, 0.5, 3.0, 12.0, 40.0])
@pytest.mark.parametrize("k", [1, 2, 5, 12])
def test_chi2_mixture_matches_closed_forms(k, q):
    from scipy import stats

    np.testing.assert_allclose(
        chi2_mixture_sf(q, np.ones(k)), stats.chi2.sf(q, k), atol=1e-7
    )
    np.testing.assert_allclose(
        chi2_mixture_sf(q, np.full(2, 0.7)), stats.chi2.sf(q / 0.7, 2), atol=1e-7
    )
    for k0 in [3, 40, 200]:
        # P(chi2_k / k > q chi2_k0 / k0) is the F distribution.
        weights = np.concatenate([np.ones(k), [-q * k / k0]])
        dfs = np.concatenate([np.ones(k), [k0]])
        np.testing.assert_allclose(
            chi2_mixture_sf(0.0, weights, dfs), stats.f.sf(q, k, k0), atol=5e-6
        )


def test_robust_fit_stores_sandwich_covariance():
    ref = _load("fit_poisson")
    data = _data()
    offset = _offset("fit_poisson", data)
    plain = _fit("fit_poisson", smoothing="fixed", sp=ref["fixed_sp"])
    robust = _fit("fit_poisson", smoothing="fixed", sp=ref["fixed_sp"], robust=True)
    np.testing.assert_allclose(
        robust.covariance_matrix_,
        plain.covariance_matrix(data, robust=True, offset=offset),
    )
    np.testing.assert_allclose(
        robust.covariance_matrix(robust=False), plain.covariance_matrix_
    )
    # The smooth term tests always use the Bayesian covariance matrix.
    pd.testing.assert_frame_equal(robust.smooth_table(), plain.smooth_table())
    assert not np.allclose(
        robust.partial_effect(_newdata(), "s(x1)")["se"],
        plain.partial_effect(_newdata(), "s(x1)")["se"],
    )

    model = GeneralizedAdditiveRegressor(
        formula=CASES["fit_poisson"][0],
        family="poisson",
        smoothing="fixed",
        sp=ref["fixed_sp"],
    ).fit(data, offset=offset, clusters=data["g"].astype("category").cat.codes)
    np.testing.assert_allclose(
        model.covariance_matrix_,
        plain.covariance_matrix(
            data, clusters=data["g"].astype("category").cat.codes, offset=offset
        ),
    )


# Models whose terms overlap: (formula, family, offset). mgcv keeps the
# coefficients identifiable in its own way, so only quantities that do not
# depend on how this is done are compared: fitted values, standard errors of
# the linear predictor and the total effective degrees of freedom.
OVERLAP_CASES = {
    "fit_overlap_gaussian": (
        "y_te ~ s(x1) + s(x2) + te(x1, x2, bs='ps', k=5)",
        "normal",
        False,
    ),
    "fit_overlap_poisson": ("y_poisson ~ s(x1, bs='cr') + te(x1, x2)", "poisson", True),
    "fit_overlap_by_gaussian": ("y_by ~ g2 + s(x1) + s(x1, by=g2)", "normal", False),
}


def _fit_overlap(case: str, data: pd.DataFrame, **kwargs):
    formula, family, offset = OVERLAP_CASES[case]
    model = GeneralizedAdditiveRegressor(formula=formula, family=family, **kwargs)
    return model.fit(data, offset=np.log(data["exposure"]) if offset else None)


@pytest.mark.parametrize("case", OVERLAP_CASES)
def test_overlapping_terms_match_mgcv_at_fixed_sp(case):
    ref = _load(case)
    fit = ref["fits"]["fixed"]
    model = _fit_overlap(case, _data(), smoothing="fixed", sp=ref["fixed_sp"])
    offset = OVERLAP_CASES[case][2]
    data, newdata = _data(), _newdata()
    np.testing.assert_allclose(
        model.linear_predictor(
            data, offset=np.log(data["exposure"]) if offset else None
        ),
        fit["linear_predictors"],
        atol=1e-8,
    )
    np.testing.assert_allclose(model.edf_total_, fit["edf_total"], rtol=1e-8)
    new_offset = np.log(newdata["exposure"]) if offset else None
    np.testing.assert_allclose(
        model.linear_predictor(newdata, offset=new_offset),
        fit["newdata_link"]["fit"],
        atol=1e-8,
    )
    X = np.column_stack([np.ones(len(newdata)), model._convert_from_df(newdata).A])
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, model.covariance_matrix_, X))
    np.testing.assert_allclose(se, fit["newdata_link"]["se"], rtol=1e-6)


def test_overlap_deletes_columns_of_the_interaction():
    # te(x1, x2) contains linear functions of x1 and of x2, which none of the
    # penalties act on. Two of its columns are deleted; the main effects are
    # kept intact, as in mgcv. Which two does not change the fitted values,
    # which agree with mgcv's in test_overlapping_terms_match_mgcv_at_fixed_sp.
    model = _fit_overlap("fit_overlap_gaussian", _data(), smoothing="fixed", sp=[1] * 4)
    assert [len(t.columns) for t in model.smooth_terms_] == [9, 9, 22]
    assert len(model.coef_) == len(model.feature_names_) == 40
    term = "te(x1, x2, bs='ps', k=5)"
    kept = [name for name in model.feature_names_ if name.startswith(term)]
    deleted = [i for i in range(1, 25) if f"{term}[{i}]" not in kept]
    assert deleted == [20, 24]
    effect = model.partial_effect(_newdata(), "te(x1,x2)")
    assert np.all(np.isfinite(effect.to_numpy()))


@pytest.mark.parametrize("seed", range(4))
def test_deleted_columns_do_not_depend_on_the_eigenbasis(seed, monkeypatch):
    # The flat directions span a space of dimension two here, of which an
    # eigendecomposition can return any orthonormal basis (it differs between
    # BLAS libraries). The deleted columns must not depend on it.
    import glum._gam_identifiability as identifiability

    eigh = np.linalg.eigh
    rng = np.random.default_rng(seed)

    def rotated_eigh(a):
        # Rotate the eigenvectors of (numerically) zero eigenvalues.
        values, vectors = eigh(a)
        null = values <= 1e-12 * max(values.max(), 0.0)
        rotation = np.linalg.qr(rng.normal(size=(null.sum(), null.sum())))[0]
        vectors = vectors.copy()
        vectors[:, null] = vectors[:, null] @ rotation
        return values, vectors

    base = _fit_overlap("fit_overlap_gaussian", _data(), smoothing="fixed", sp=[1] * 4)
    monkeypatch.setattr(identifiability.np.linalg, "eigh", rotated_eigh)
    rotated = _fit_overlap(
        "fit_overlap_gaussian", _data(), smoothing="fixed", sp=[1] * 4
    )
    assert rotated.feature_names_ == base.feature_names_
    np.testing.assert_allclose(_all_coef(rotated), _all_coef(base), atol=1e-8)


@pytest.mark.parametrize("case", OVERLAP_CASES)
def test_overlapping_terms_reml_close_to_mgcv(case):
    # The REML criterion depends slightly on which columns keep the model
    # identifiable, so the estimates differ a little from mgcv's.
    fit = _load(case)["fits"]["reml_newton"]
    model = _fit_overlap(case, _data())
    offset = OVERLAP_CASES[case][2]
    data = _data()
    np.testing.assert_allclose(
        model.linear_predictor(
            data, offset=np.log(data["exposure"]) if offset else None
        ),
        fit["linear_predictors"],
        atol=1e-3,
    )
    np.testing.assert_allclose(model.edf_total_, fit["edf_total"], atol=0.05)


def test_parametric_term_overlapping_a_smooth():
    # The linear term duplicates the unpenalized part of s(x1), so the fitted
    # values are those of the model without it.
    data = _data()
    both = GeneralizedAdditiveRegressor(
        formula="y_gaussian ~ x1 + s(x1)", smoothing="fixed", sp=[3.0]
    ).fit(data)
    smooth_only = GeneralizedAdditiveRegressor(
        formula="y_gaussian ~ s(x1)", smoothing="fixed", sp=[3.0]
    ).fit(data)
    assert len(both.smooth_terms_[0].columns) == 8
    np.testing.assert_allclose(
        both.linear_predictor(data), smooth_only.linear_predictor(data), atol=1e-8
    )
    np.testing.assert_allclose(both.edf_total_, smooth_only.edf_total_, rtol=1e-8)


@pytest.mark.parametrize(
    "scales", [(0.0, 0.0), (18.0, -3.0), (-10.0, 25.0), (15.0, -25.0)]
)
def test_logdet_weighted_sum_is_accurate_for_disparate_weights(scales):
    # Penalties of the form of a tensor product, A (x) I and I (x) B, whose
    # weighted sum has the eigenvalues w1 a_i + w2 b_j in closed form. Their
    # ratio can exceed what eigenvalues of the sum resolve accurately.
    from glum._gam import _logdet_weighted_sum

    rng = np.random.default_rng(3)
    # Like a penalty, A has a null space; the sum is still positive definite.
    a = np.concatenate([[0.0], rng.uniform(0.01, 5, size=3)])
    b = np.sort(rng.uniform(0.01, 5, size=3))
    Qa = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    Qb = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    A, B = (Qa * a) @ Qa.T, (Qb * b) @ Qb.T
    matrices = [np.kron(A, np.eye(3)), np.kron(np.eye(4), B)]
    weights = np.exp(np.array(scales))
    expected = np.sum(np.log(weights[0] * a[:, None] + weights[1] * b[None, :]))
    result = _logdet_weighted_sum(matrices, weights)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("drop_first", [True, False])
@pytest.mark.parametrize("kernel", [True, False])
def test_row_quadratic_forms_match_dense_computation(
    monkeypatch, intercept, drop_first, kernel
):
    # x_i' A x_i for a split matrix with dense, sparse and categorical parts,
    # including missing levels, against the expanded dense matrix.
    import scipy.sparse as sps
    import tabmat as tm

    from glum._gam import _row_quadratic_forms

    if not hasattr(tm.MatrixBase, "row_quadratic_forms"):
        if kernel:
            pytest.skip("needs a tabmat version with row_quadratic_forms")
    elif not kernel:
        monkeypatch.delattr(tm.MatrixBase, "row_quadratic_forms")

    rng = np.random.default_rng(4)
    n = 50
    codes = rng.integers(0, 4, size=n)
    codes[:5] = -1
    categories = pd.Categorical.from_codes(codes, categories=list("abcd"))
    X = tm.SplitMatrix(
        [
            tm.DenseMatrix(rng.normal(size=(n, 3))),
            tm.CategoricalMatrix(
                categories, drop_first=drop_first, cat_missing_method="zero"
            ),
            tm.SparseMatrix(
                sps.random(n, 2, density=0.3, format="csc", random_state=1)
            ),
            tm.CategoricalMatrix(
                rng.choice(list("xyz"), size=n), drop_first=drop_first
            ),
        ]
    )
    expanded = X.toarray()
    if intercept:
        expanded = np.column_stack([np.ones(n), expanded])
    B = rng.normal(size=(expanded.shape[1],) * 2)
    A = B + B.T
    expected = np.einsum("ij,jk,ik->i", expanded, A, expanded)
    np.testing.assert_allclose(
        _row_quadratic_forms(X, A, intercept), expected, atol=1e-12
    )


@pytest.mark.parametrize("case", CASES)
def test_performance_iteration_close_to_reml(case):
    # Performance iteration estimates the smoothing parameters of the working
    # linear model of each IRLS step. For the Gaussian family with identity
    # link, this is the REML estimate; for other families, it is close to it.
    fit = _load(case)["fits"]["reml_newton"]
    model = _fit(case, optimizer="perf")
    assert model.converged_
    gaussian = CASES[case][1] == "normal"
    np.testing.assert_allclose(
        model.linear_predictor(_data(), offset=_offset(case, _data())),
        fit["linear_predictors"],
        atol=1e-4 if gaussian else 5e-2,
    )
    np.testing.assert_allclose(
        model.edf_total_, fit["edf_total"], rtol=1e-3 if gaussian else 5e-2
    )
    assert model.reml_score_ >= fit["criterion"] - 1e-6
    assert model.reml_score_ <= fit["criterion"] + (1e-3 if gaussian else 5e-2)


def test_performance_iteration_with_fixed_sp():
    # Smoothing parameters fixed through `sp` stay fixed; for the Gaussian
    # family, the others are the REML estimates given them.
    fixed = {"s(x1)": 5.0}
    perf = _fit("fit_gaussian", optimizer="perf", sp=fixed)
    reml = _fit("fit_gaussian", sp=fixed)
    assert perf.smooth_terms_[0].sp == [5.0]
    np.testing.assert_allclose(perf.edf_total_, reml.edf_total_, rtol=1e-4)
    np.testing.assert_allclose(
        perf.linear_predictor(_data()), reml.linear_predictor(_data()), atol=1e-4
    )


def test_performance_iteration_rejects_constraints():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.uniform(size=100), "y": rng.normal(size=100)})
    with pytest.raises(ValueError, match="does not support bounds"):
        GeneralizedAdditiveRegressor(
            formula="y ~ s(x)",
            optimizer="perf",
            monotonic_constraints={"x": "increasing"},
        ).fit(df)


def test_random_effect_with_unused_category():
    # Categories without observations get no column, as for categorical
    # terms, and the penalty of the random effect must match.
    rng = np.random.default_rng(0)
    n = 500
    g = pd.Categorical(rng.choice(list("abc"), n), categories=list("abcd"))
    df = pd.DataFrame({"x": rng.uniform(size=n), "g": g})
    df["y"] = rng.poisson(np.exp(0.5 * np.sin(6 * df["x"]) + 0.3 * df["g"].cat.codes))
    model = GeneralizedAdditiveRegressor(
        formula="y ~ s(x) + s(g, bs='re')", family="poisson"
    ).fit(df)
    term = model.smooth_terms_[1]
    assert len(term.columns) == 3
    assert term.penalties[0].shape == (3, 3)
    assert np.all(np.isfinite(model.predict(df)))
    from formulaic.errors import FactorEvaluationError

    with pytest.raises(FactorEvaluationError, match="Unknown levels"):
        model.predict(df.assign(g=pd.Categorical(["d"] * n, categories=list("abcd"))))
