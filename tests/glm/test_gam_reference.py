# Checks of the mgcv reference results in tests/glm/gam_reference against glum.
#
# These tests pin down the conventions a GAM implementation must follow to
# match mgcv (see tests/glm/gam_reference/README.md). They use only existing
# glum functionality: a fixed-smoothing-parameter GAM is a GLM with a 2D P2.

import gzip
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic.transforms.cubic_spline import cubic_spline
from scipy.interpolate import BSpline

from glum import GeneralizedLinearRegressor, TweedieDistribution
from glum._glm import get_family, get_link

REFERENCE_DIR = Path(__file__).parent / "gam_reference"

FIT_CASES = [
    "fit_gaussian",
    "fit_poisson",
    "fit_binomial",
    "fit_gamma",
    "fit_tweedie",
    "fit_re_gaussian",
    "fit_re_poisson",
    "fit_by_gaussian",
    "fit_te_gaussian",
]

BASIS_CASES = ["basis_ps", "basis_ps_k20_m31", "basis_cr", "basis_cc"]

# mgcv family name -> (glum family, glum link)
FAMILIES = {
    "gaussian": ("normal", "identity"),
    "poisson": ("poisson", "log"),
    "binomial": ("binomial", "logit"),
    "Gamma": ("gamma", "log"),
    "Tweedie(1.5)": (TweedieDistribution(1.5), "log"),
}


@cache
def _load(name):
    with gzip.open(REFERENCE_DIR / f"{name}.json.gz", "rt") as f:
        return json.load(f)


@cache
def _data():
    return pd.read_csv(REFERENCE_DIR / "data.csv")


def _model_inputs(case):
    data = _data()
    y = data[case["formula"].split(" ~")[0]].to_numpy()
    w = data[case["weights"]].to_numpy() if case["weights"] else np.ones(len(data))
    offset = (
        np.log(data["exposure"].to_numpy()) if "offset(" in case["formula"] else None
    )
    X = np.asarray(case["fits"]["fixed"]["model_matrix"])
    return X, y, w, offset


def _penalties(case, fit):
    # Return the total penalty sum_j sp_j S_j and the per-penalty pieces, each
    # embedded in a (n_coef, n_coef) matrix.
    p = len(fit["coefficients"])
    total = np.zeros((p, p))
    pieces = []
    for sm in case["smooths"]:
        cols = slice(sm["first_para"] - 1, sm["last_para"])
        for j, S_j in enumerate(sm["S"]):
            sp = fit["sp"][sm["first_sp"] - 1 + j]
            S_full = np.zeros((p, p))
            S_full[cols, cols] = np.asarray(S_j)
            total += sp * S_full
            pieces.append((sm, sp, S_full))
    return total, pieces


def _fisher_information(case, fit, X, w):
    family, link = FAMILIES[case["family"]["family"]]
    family = get_family(family)
    link = get_link(link, family)
    eta = np.asarray(fit["linear_predictors"])
    mu = link.inverse(eta)
    weights = w * link.inverse_derivative(eta) ** 2 / family.unit_variance(mu)
    return X.T @ (weights[:, None] * X), mu, family


@pytest.mark.parametrize("name", FIT_CASES)
def test_fixed_sp_fit_matches_glm_with_p2(name):
    # A GAM with fixed smoothing parameters is a GLM with
    # P2 = sum_j sp_j S_j / sum(w) and alpha = 1.
    case = _load(name)
    fit = case["fits"]["fixed"]
    X, y, w, offset = _model_inputs(case)
    S, _ = _penalties(case, fit)
    family, link = FAMILIES[case["family"]["family"]]

    model = GeneralizedLinearRegressor(
        family=family,
        link=link,
        alpha=1.0,
        P2=S / w.sum(),
        fit_intercept=False,
        gradient_tol=1e-12,
        max_iter=500,
    )
    model.fit(X, y, sample_weight=w, offset=offset)

    np.testing.assert_allclose(model.coef_, fit["coefficients"], rtol=1e-8, atol=1e-10)
    eta = X @ model.coef_ + (0 if offset is None else offset)
    np.testing.assert_allclose(eta, fit["linear_predictors"], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("name", FIT_CASES)
def test_penalized_covariance_and_edf(name):
    # Vp = (F + S)^{-1} scale, Ve = (F + S)^{-1} F (F + S)^{-1} scale and
    # edf = diag((F + S)^{-1} F), with F the Fisher information.
    case = _load(name)
    fit = case["fits"]["fixed"]
    X, _, w, _ = _model_inputs(case)
    S, _ = _penalties(case, fit)
    F, _, _ = _fisher_information(case, fit, X, w)

    # mgcv evaluates the weights at its last PIRLS iterate, so small entries
    # agree only to about 1e-8 of the largest entry.
    H_inv = np.linalg.inv(F + S)
    for actual, desired in [
        (H_inv * fit["scale"], fit["Vp"]),
        (H_inv @ F @ H_inv * fit["scale"], fit["Ve"]),
    ]:
        desired = np.asarray(desired)
        atol = 1e-8 * np.abs(desired).max()
        np.testing.assert_allclose(actual, desired, rtol=1e-7, atol=atol)
    np.testing.assert_allclose(np.diag(H_inv @ F), fit["edf"], rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("name", ["fit_gaussian", "fit_gamma", "fit_tweedie"])
def test_fletcher_scale_estimate(name):
    # Pearson / (n - edf) / (1 + mean(V'(mu) (y - mu) / V(mu))), where the
    # mean ignores prior weights.
    case = _load(name)
    fit = case["fits"]["fixed"]
    X, y, w, _ = _model_inputs(case)
    _, mu, family = _fisher_information(case, fit, X, w)

    variance = family.unit_variance(mu)
    pearson = np.sum(w * (y - mu) ** 2 / variance) / (len(y) - np.sum(fit["edf"]))
    s_bar = np.mean(family.unit_variance_derivative(mu) * (y - mu) / variance)
    np.testing.assert_allclose(pearson / (1 + s_bar), fit["scale"], rtol=1e-10)


@pytest.mark.parametrize(
    "name, optimizer",
    [
        ("fit_gaussian", "reml_newton"),
        ("fit_re_gaussian", "reml_newton"),
        ("fit_by_gaussian", "reml_newton"),
        ("fit_poisson", "reml_efs"),
        ("fit_binomial", "reml_efs"),
        ("fit_re_poisson", "reml_efs"),
    ],
)
def test_efs_fixed_point_at_reml_solution(name, optimizer):
    # At the REML solution, the extended Fellner-Schall update leaves each
    # smoothing parameter unchanged:
    # rank_j - sp_j tr((F + S)^{-1} S_j) = sp_j b' S_j b / scale.
    # This is exact for the Gaussian family. For other families it holds for
    # mgcv's EFS solution up to its convergence tolerance. Smoothing parameters
    # at the upper bound (log10 sp > 5) are skipped.
    case = _load(name)
    fit = case["fits"][optimizer]
    X, _, w, _ = _model_inputs(case)
    S, pieces = _penalties(case, fit)
    F, _, _ = _fisher_information(case, fit, X, w)
    coef = np.asarray(fit["coefficients"])
    H_inv = np.linalg.inv(F + S)
    rtol = 1e-3 if case["family"]["family"] == "gaussian" else 2e-2

    checked = 0
    for sm, sp, S_j in pieces:
        if len(sm["S"]) > 1 or np.log10(sp) > 5:
            continue
        lhs = sm["rank"] - sp * np.trace(H_inv @ S_j)
        rhs = sp * coef @ S_j @ coef / fit["scale"]
        np.testing.assert_allclose(rhs, lhs, rtol=rtol)
        checked += 1
    assert checked > 0


def test_gaussian_reml_scale():
    # For the Gaussian family, the REML scale is RSS / (n - edf).
    case = _load("fit_gaussian")
    fit = case["fits"]["reml_newton"]
    X, y, w, _ = _model_inputs(case)
    rss = np.sum(w * (y - np.asarray(fit["linear_predictors"])) ** 2)
    np.testing.assert_allclose(
        rss / (len(y) - np.sum(fit["edf"])), fit["scale"], rtol=1e-8
    )


@pytest.mark.parametrize("name", BASIS_CASES)
def test_sum_to_zero_constraint_absorption(name):
    # The constraint is unweighted: C = colMeans(X_raw). numpy's complete QR of
    # C' gives the same null space basis as mgcv, signs included.
    basis = _load(name)
    X_raw = np.asarray(basis["raw"]["X"])
    S_raw = np.asarray(basis["raw"]["S"])
    C = np.asarray(basis["raw"]["C"])
    np.testing.assert_allclose(C, X_raw.mean(axis=0, keepdims=True), atol=1e-14)

    Q, _ = np.linalg.qr(C.T, mode="complete")
    Z = Q[:, C.shape[0] :]
    np.testing.assert_allclose(X_raw @ Z, basis["absorbed"]["X"], atol=1e-12)
    np.testing.assert_allclose(
        Z.T @ S_raw @ Z, basis["absorbed"]["S"], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(basis["newdata_X_raw"]) @ Z,
        basis["newdata_X_absorbed"],
        atol=1e-12,
    )


@pytest.mark.parametrize("name", ["basis_ps", "basis_ps_k20_m31"])
def test_pspline_basis_and_penalty(name):
    # bs="ps" with m = (m1, m2): B-splines of degree m1 + 1 on equally spaced
    # knots, with an order-m2 difference penalty.
    basis = _load(name)
    x = _data()[basis["covariate"]].to_numpy()[: basis["n"]]
    m1, m2 = basis["m"]
    degree = m1 + 1
    k = basis["bs_dim"]

    # The range is widened by 0.1% on each side and split into k - degree
    # intervals, with `degree` extra knots beyond each end.
    lo, hi = x.min(), x.max()
    lo, hi = lo - 0.001 * (hi - lo), hi + 0.001 * (hi - lo)
    h = (hi - lo) / (k - degree)
    knots = lo + h * np.arange(-degree, k + 1)
    np.testing.assert_allclose(knots, basis["knots"], atol=1e-12)

    X = BSpline.design_matrix(x, knots, degree).toarray()
    np.testing.assert_allclose(X, basis["raw"]["X"], atol=1e-12)
    x_new = pd.read_csv(REFERENCE_DIR / "newdata.csv")[basis["covariate"]].to_numpy()
    X_new = BSpline.design_matrix(x_new, knots, degree).toarray()
    np.testing.assert_allclose(X_new, basis["newdata_X_raw"], atol=1e-12)

    D = np.diff(np.eye(k), n=m2, axis=0)
    np.testing.assert_allclose(D.T @ D, basis["raw"]["S"], atol=1e-12)


@pytest.mark.parametrize("name, cyclic", [("basis_cr", False), ("basis_cc", True)])
def test_formulaic_cubic_splines_match_mgcv(name, cyclic):
    # formulaic's cr and cc reproduce mgcv's raw bases, knot placement
    # included. For cc, mgcv's k counts one more than the number of columns.
    basis = _load(name)
    x = _data()[basis["covariate"]].to_numpy()[: basis["n"]]
    df = basis["bs_dim"] - int(cyclic)
    state = {}
    columns = cubic_spline(x, df=df, cyclic=cyclic, _state=state)
    X = np.column_stack(list(columns.values()))

    np.testing.assert_allclose(state["knots"], basis["knots"], atol=1e-12)
    np.testing.assert_allclose(X, basis["raw"]["X"], atol=1e-12)
