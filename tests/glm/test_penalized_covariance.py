import gzip
import json
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glum import GeneralizedLinearRegressor, GeneralizedLinearRegressorCV

REFERENCE_DIR = Path(__file__).parent / "gam_reference"

FAMILIES = {
    "fit_gaussian": ("normal", "identity"),
    "fit_poisson": ("poisson", "log"),
    "fit_binomial": ("binomial", "logit"),
    "fit_gamma": ("gamma", "log"),
    "fit_re_gaussian": ("normal", "identity"),
    "fit_by_gaussian": ("normal", "identity"),
    "fit_te_gaussian": ("normal", "identity"),
}


@cache
def _load(name: str) -> dict:
    with gzip.open(REFERENCE_DIR / f"{name}.json.gz", "rt") as f:
        return json.load(f)


@cache
def _data() -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / "data.csv")


def _mgcv_problem(case: str):
    ref = _load(case)
    fit = ref["fits"]["fixed"]
    X = np.asarray(fit["model_matrix"])
    data = _data()
    y = data[ref["formula"].split("~")[0].strip()].to_numpy()
    w = np.ones(len(y)) if ref["weights"] is None else data[ref["weights"]].to_numpy()
    offset = (
        np.log(data["exposure"].to_numpy())
        if "offset" in ref["formula"]
        else np.zeros(len(y))
    )
    S = np.zeros((X.shape[1], X.shape[1]))
    for smooth in ref["smooths"]:
        cols = slice(smooth["first_para"] - 1, smooth["last_para"])
        for j, S_j in enumerate(smooth["S"]):
            S[cols, cols] += fit["sp"][smooth["first_sp"] - 1 + j] * np.asarray(S_j)
    return X, y, w, offset, S, fit


@pytest.mark.parametrize("case", FAMILIES)
def test_penalized_covariance_matches_mgcv(case):
    # A GLM with P2 = S / sum(w) is mgcv's penalized model for fixed
    # smoothing parameters, so penalized=True must give mgcv's Vp.
    family, link = FAMILIES[case]
    X, y, w, offset, S, fit = _mgcv_problem(case)
    model = GeneralizedLinearRegressor(
        family=family,
        link=link,
        alpha=1,
        P2=S / w.sum(),
        fit_intercept=False,
        gradient_tol=1e-12,
    ).fit(X, y, sample_weight=w, offset=offset, store_covariance_matrix=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vcov = model.covariance_matrix(
            X,
            y,
            sample_weight=w,
            offset=offset,
            dispersion=fit["scale"],
            penalized=True,
            robust=False,
        )
    Vp = np.asarray(fit["Vp"])
    np.testing.assert_allclose(vcov, Vp, atol=1e-7 * np.abs(Vp).max())


@pytest.mark.parametrize(
    "case", ["fit_re_gaussian", "fit_by_gaussian", "fit_te_gaussian"]
)
def test_penalized_dispersion_uses_edf(case):
    # Without prior weights, the Pearson dispersion with the effective degrees
    # of freedom is mgcv's scale estimate for the Gaussian family.
    X, y, w, offset, S, fit = _mgcv_problem(case)
    model = GeneralizedLinearRegressor(
        alpha=1, P2=S / w.sum(), fit_intercept=False, gradient_tol=1e-12
    ).fit(X, y)
    vcov = model.covariance_matrix(X, y, penalized=True, robust=False)
    Vp = np.asarray(fit["Vp"])
    np.testing.assert_allclose(vcov, Vp, rtol=1e-6, atol=1e-7 * np.abs(Vp).max())


@pytest.mark.parametrize("scale_predictors", [False, True])
def test_ridge_closed_form(scale_predictors):
    rng = np.random.default_rng(1)
    n, p = 200, 5
    X = rng.normal(size=(n, p)) * np.array([1.0, 2.0, 0.5, 3.0, 1.0]) + 1.0
    y = X @ rng.normal(size=p) + rng.normal(size=n)
    alpha = 0.3
    model = GeneralizedLinearRegressor(
        alpha=alpha, scale_predictors=scale_predictors, gradient_tol=1e-12
    ).fit(X, y)
    vcov = model.covariance_matrix(X, y, penalized=True, robust=False)

    Xi = np.column_stack([np.ones(n), X])
    penalty = np.ones(p)
    if scale_predictors:
        # The penalty applies to the coefficients of standardized predictors.
        penalty = X.var(axis=0)
    S = np.diag(np.concatenate([[0.0], n * alpha * penalty]))
    F = Xi.T @ Xi
    H_inv = np.linalg.inv(F + S)
    edf = np.trace(H_inv @ F)
    resid = y - model.predict(X)
    dispersion = resid @ resid / (n - edf)
    np.testing.assert_allclose(vcov, dispersion * H_inv, rtol=1e-8)


def test_unpenalized_model_is_unchanged():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 3))
    y = rng.poisson(np.exp(X @ np.array([0.2, -0.1, 0.3])))
    model = GeneralizedLinearRegressor(family="poisson", alpha=0).fit(X, y)
    np.testing.assert_allclose(
        model.covariance_matrix(X, y, penalized=True),
        model.covariance_matrix(X, y),
    )


def test_penalized_robust_and_clustered():
    rng = np.random.default_rng(3)
    n = 400
    X = rng.normal(size=(n, 4))
    y = rng.poisson(np.exp(X @ np.array([0.2, -0.1, 0.3, 0.0])))
    clusters = rng.integers(0, 20, n)
    model = GeneralizedLinearRegressor(family="poisson", alpha=0.01).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bayes = model.covariance_matrix(X, y, penalized=True, robust=False)
        robust = model.covariance_matrix(X, y, penalized=True, robust=True)
        clustered = model.covariance_matrix(X, y, penalized=True, clusters=clusters)
    for vcov in [robust, clustered]:
        assert vcov.shape == bayes.shape
        np.testing.assert_allclose(vcov, vcov.T, atol=1e-12)
    # The model is correctly specified, so robust and model-based standard
    # errors are similar.
    np.testing.assert_allclose(np.diag(robust), np.diag(bayes), rtol=0.3)


def test_penalized_covariance_shrinks_with_alpha():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    y = X @ np.array([1.0, 0.5, 0.0]) + rng.normal(size=150)
    variances = []
    for alpha in [0.01, 0.1, 1.0]:
        model = GeneralizedLinearRegressor(alpha=alpha).fit(X, y)
        variances.append(
            np.diag(model.covariance_matrix(X, y, penalized=True, robust=False))[1:]
        )
    assert np.all(np.diff(np.array(variances), axis=0) < 0)


def test_penalized_covariance_with_alpha_search_and_cv():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, 0.5, 0.0]) + rng.normal(size=200)

    path = GeneralizedLinearRegressor(alpha=[1.0, 0.1], alpha_search=True).fit(X, y)
    single = GeneralizedLinearRegressor(alpha=0.1).fit(X, y)
    np.testing.assert_allclose(
        path.covariance_matrix(X, y, penalized=True),
        single.covariance_matrix(X, y, penalized=True),
        rtol=1e-5,
    )

    cv = GeneralizedLinearRegressorCV(l1_ratio=0, alphas=[1.0, 0.1, 0.01]).fit(X, y)
    refit = GeneralizedLinearRegressor(alpha=cv.alpha_).fit(X, y)
    np.testing.assert_allclose(
        cv.covariance_matrix(X, y, penalized=True),
        refit.covariance_matrix(X, y, penalized=True),
        rtol=1e-5,
    )


def test_penalized_covariance_requires_pure_l2():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.0, 0.5, 0.0]) + rng.normal(size=100)
    model = GeneralizedLinearRegressor(alpha=0.1, l1_ratio=0.5).fit(X, y)
    with pytest.raises(NotImplementedError, match="l1_ratio=0"):
        model.covariance_matrix(X, y, penalized=True)


def test_default_still_warns_for_penalized_models():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 3))
    y = X @ np.array([1.0, 0.5, 0.0]) + rng.normal(size=100)
    model = GeneralizedLinearRegressor(alpha=0.1).fit(X, y)
    with pytest.warns(UserWarning, match="penalized=True"):
        model.covariance_matrix(X, y)
