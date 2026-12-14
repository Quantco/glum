"""Tests for the treatment of precision weights and frequency weights.

``sample_weight`` are precision weights: ``var(y_i) = phi * v(mu_i) / w_i``. Each
row is one observation, so rescaling them must not change any inference.

``freq_weight`` are frequency weights: a row with frequency weight ``f_i`` stands
for ``f_i`` identical rows. Every output must match an unweighted fit on the
expanded data.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from glum import GeneralizedLinearRegressor, GeneralizedLinearRegressorCV
from glum._distribution import (
    BinomialDistribution,
    GammaDistribution,
    InverseGaussianDistribution,
    NormalDistribution,
    TweedieDistribution,
)

FAMILIES = [
    "normal",
    "poisson",
    "gamma",
    "binomial",
    "inverse.gaussian",
    "negative.binomial",
    TweedieDistribution(1.5),
]


def _family_id(family):
    return family if isinstance(family, str) else f"tweedie_{family.power}"


def _make_data(family, n=150, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    eta = 0.3 + X @ np.array([0.3, -0.2, 0.1])
    if family == "normal":
        y = eta + rng.normal(size=n)
    elif family == "binomial":
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    elif family in ("gamma", "inverse.gaussian"):
        y = rng.gamma(shape=4, scale=np.exp(eta) / 4)
    else:  # count-like or Tweedie
        y = rng.poisson(np.exp(eta)).astype(float) * rng.uniform(0.5, 1.5, n)
        if family in ("poisson", "negative.binomial"):
            y = np.round(y)
    return X, y, rng


def _fit(family, X, y, **kwargs):
    model = GeneralizedLinearRegressor(
        family=family, alpha=0, gradient_tol=1e-12, max_iter=1000
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(X, y, **kwargs)


@pytest.mark.parametrize("family", FAMILIES, ids=_family_id)
@pytest.mark.parametrize("with_sample_weight", [False, True])
def test_freq_weight_equals_row_expansion(family, with_sample_weight):
    X, y, rng = _make_data(family)
    n = len(y)
    freq = rng.integers(0, 4, n).astype(float)
    sw = rng.uniform(0.5, 2, n) if with_sample_weight else None
    clusters = rng.integers(0, 8, n)

    idx = np.repeat(np.arange(n), freq.astype(int))
    X_exp, y_exp, cl_exp = X[idx], y[idx], clusters[idx]
    sw_exp = None if sw is None else sw[idx]

    weighted = _fit(family, X, y, sample_weight=sw, freq_weight=freq)
    expanded = _fit(family, X_exp, y_exp, sample_weight=sw_exp)

    np.testing.assert_allclose(weighted.coef_, expanded.coef_, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(weighted.intercept_, expanded.intercept_, rtol=1e-6)

    # Use the same mu on both sides, so that only the weight treatment differs.
    mu = expanded.predict(X)
    family_instance = expanded.family_instance
    np.testing.assert_allclose(
        family_instance.dispersion(y, mu, sw, ddof=4, freq_weight=freq),
        family_instance.dispersion(y_exp, mu[idx], sw_exp, ddof=4),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        family_instance.log_likelihood(y, mu, sw, freq_weight=freq),
        family_instance.log_likelihood(y_exp, mu[idx], sw_exp),
        rtol=1e-10,
    )

    for kwargs in [{"robust": False}, {"robust": True}, {}]:
        cov_weighted = weighted.covariance_matrix(
            X,
            y,
            sample_weight=sw,
            freq_weight=freq,
            mu=mu,
            clusters=clusters if not kwargs else None,
            **kwargs,
        )
        cov_expanded = expanded.covariance_matrix(
            X_exp,
            y_exp,
            sample_weight=sw_exp,
            mu=mu[idx],
            clusters=cl_exp if not kwargs else None,
            **kwargs,
        )
        np.testing.assert_allclose(cov_weighted, cov_expanded, rtol=1e-8)

    for crit in ["aic", "aicc", "bic"]:
        # Information criteria require the training data, so compare the
        # weighted model against the expanded model evaluated on its own data.
        np.testing.assert_allclose(
            getattr(weighted, crit)(X, y, sw, freq_weight=freq),
            getattr(expanded, crit)(X_exp, y_exp, sw_exp),
            rtol=1e-6,
        )

    np.testing.assert_allclose(
        weighted.score(X, y, sw, freq_weight=freq),
        expanded.score(X_exp, y_exp, sw_exp),
        rtol=1e-8,
    )


@pytest.mark.parametrize("family", FAMILIES, ids=_family_id)
def test_inference_invariant_to_scale_of_sample_weight(family):
    X, y, rng = _make_data(family)
    sw = rng.uniform(0.5, 1.5, len(y))
    clusters = rng.integers(0, 8, len(y))

    model = _fit(family, X, y, sample_weight=sw)
    results = []
    for total in [len(y), 20.0, 1.0]:
        sw_scaled = sw * total / sw.sum()
        out = [
            model.covariance_matrix(X, y, sample_weight=sw_scaled, robust=False),
            model.covariance_matrix(X, y, sample_weight=sw_scaled, robust=True),
            model.covariance_matrix(X, y, sample_weight=sw_scaled, clusters=clusters),
        ]
        # For families with a fixed dispersion, the precision weights are part
        # of the model (var(y_i) = v(mu_i) / w_i), so the likelihood is not
        # invariant to their scale. Where the dispersion is estimated, it is.
        if family in ("normal", "gamma", "inverse.gaussian") or isinstance(
            family, TweedieDistribution
        ):
            out.append(np.array([model.aic(X, y, sw_scaled)]))
            out.append(np.array([model.bic(X, y, sw_scaled)]))
        results.append(out)

    for other in results[1:]:
        for a, b in zip(results[0], other):
            assert np.all(np.isfinite(b))
            np.testing.assert_allclose(a, b, rtol=1e-8)


def test_issue_1050_reproducer():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    w = rng.uniform(0.5, 1.5, n)
    y = (
        1
        + X.to_numpy() @ np.array([0.5, -0.3, 0.2, 0.0])
        + rng.normal(size=n) / np.sqrt(w)
    )

    ses = []
    for total in (200.0, 20.0, 6.0, 1.0):
        ws = w * total / w.sum()
        m = GeneralizedLinearRegressor(family="normal", alpha=0).fit(
            X, y, sample_weight=ws
        )
        ses.append(
            [
                m.std_errors(X, y, sample_weight=ws, robust=robust)
                for robust in (False, True)
            ]
        )

    for other in ses[1:]:
        np.testing.assert_allclose(other, ses[0], rtol=1e-6)


@pytest.mark.parametrize(
    "sm_family, family",
    [
        (sm.families.Gaussian(), "normal"),
        (sm.families.Poisson(), "poisson"),
        (sm.families.Gamma(sm.families.links.Log()), "gamma"),
        (sm.families.Binomial(), "binomial"),
    ],
    ids=["normal", "poisson", "gamma", "binomial"],
)
@pytest.mark.parametrize("weight_type", ["var", "freq", "both"])
def test_compare_statsmodels(sm_family, family, weight_type):
    X, y, rng = _make_data(family, n=200)
    sw = rng.uniform(0.5, 1.5, len(y)) if weight_type in ("var", "both") else None
    freq = (
        rng.integers(1, 4, len(y)).astype(float)
        if weight_type in ("freq", "both")
        else None
    )

    sm_kwargs = {}
    if sw is not None:
        sm_kwargs["var_weights"] = sw
    if freq is not None:
        sm_kwargs["freq_weights"] = freq
    sm_model = sm.GLM(y, sm.add_constant(X), family=sm_family, **sm_kwargs)
    sm_fit = sm_model.fit(tol=1e-12)

    model = _fit(family, X, y, sample_weight=sw, freq_weight=freq)
    coef = np.concatenate([[model.intercept_], model.coef_])
    np.testing.assert_allclose(coef, sm_fit.params, rtol=1e-6)

    # statsmodels uses the Pearson dispersion estimate for every family in
    # the non-robust covariance; glum does the same unless a dispersion is given.
    np.testing.assert_allclose(
        model.std_errors(
            X,
            y,
            sample_weight=sw,
            freq_weight=freq,
            robust=False,
            dispersion=sm_fit.scale,
        ),
        sm_fit.bse,
        rtol=1e-6,
    )
    if family in ("normal", "gamma"):
        np.testing.assert_allclose(
            model.family_instance.dispersion(
                y, model.predict(X), sw, ddof=4, freq_weight=freq
            ),
            sm_fit.scale,
            rtol=1e-6,
        )

    # statsmodels divides the log likelihood of every family by the scale.
    # glum ignores the dispersion of families where it is fixed at one.
    for scale in [0.7, 2.0] if family in ("normal", "gamma") else [1.0]:
        np.testing.assert_allclose(
            model.family_instance.log_likelihood(
                y,
                sm_fit.fittedvalues,
                sample_weight=sw,
                dispersion=scale,
                freq_weight=freq,
            ),
            sm_model.loglike(sm_fit.params, scale=scale),
            rtol=1e-10,
        )

    if freq is None:
        # statsmodels' GLM applies no finite-sample correction to HC1.
        n_obs, n_params = len(y), X.shape[1] + 1
        np.testing.assert_allclose(
            model.std_errors(X, y, sample_weight=sw, robust=True),
            sm_model.fit(tol=1e-12, cov_type="HC1").bse
            * np.sqrt(n_obs / (n_obs - n_params)),
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "family",
    [
        NormalDistribution(),
        GammaDistribution(),
        InverseGaussianDistribution(),
        TweedieDistribution(1.5),
        TweedieDistribution(0),
        TweedieDistribution(2),
        TweedieDistribution(3),
    ],
)
def test_log_likelihood_precision_weights_scale_dispersion(family):
    """Observation i follows the distribution with dispersion phi / w_i."""
    rng = np.random.default_rng(1)
    n = 50
    mu = rng.uniform(1, 2, n)
    if isinstance(family, TweedieDistribution) and family.power == 1.5:
        y = rng.poisson(mu).astype(float)
    elif isinstance(family, NormalDistribution) or (
        isinstance(family, TweedieDistribution) and family.power == 0
    ):
        y = mu + rng.normal(size=n)
    else:
        y = rng.gamma(4, mu / 4)
    w = rng.uniform(0.2, 3, n)
    w[:3] = 0  # rows without information do not contribute
    f = rng.integers(0, 3, n).astype(float)
    phi = 1.3

    expected = sum(
        f[i] * family.log_likelihood(y[i : i + 1], mu[i : i + 1], None, phi / w[i])
        for i in range(n)
        if w[i] > 0 and f[i] > 0
    )
    actual = family.log_likelihood(y, mu, w, phi, freq_weight=f)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("family", ["normal", "poisson", "gamma"])
def test_zero_weight_rows_are_dropped(family):
    X, y, rng = _make_data(family)
    n = len(y)
    sw = rng.uniform(0.5, 1.5, n)
    clusters = rng.integers(0, 6, n)
    keep = np.ones(n, dtype=bool)
    keep[:20] = False
    # Put all dropped rows into a cluster of their own.
    clusters[~keep] = 99

    for weight_name in ["sample_weight", "freq_weight"]:
        weights = sw.copy() if weight_name == "sample_weight" else np.ones(n)
        weights[~keep] = 0
        full = _fit(family, X, y, **{weight_name: weights})
        sub = _fit(family, X[keep], y[keep], **{weight_name: weights[keep]})
        np.testing.assert_allclose(full.coef_, sub.coef_, rtol=1e-7)

        mu_full = sub.predict(X)
        for kwargs in [{"robust": False}, {"robust": True}, {"clusters": None}]:
            cl_full = clusters if "clusters" in kwargs else None
            cl_sub = clusters[keep] if "clusters" in kwargs else None
            kwargs = {k: v for k, v in kwargs.items() if k != "clusters"}
            np.testing.assert_allclose(
                full.covariance_matrix(
                    X,
                    y,
                    mu=mu_full,
                    clusters=cl_full,
                    **{weight_name: weights},
                    **kwargs,
                ),
                sub.covariance_matrix(
                    X[keep],
                    y[keep],
                    mu=mu_full[keep],
                    clusters=cl_sub,
                    **{weight_name: weights[keep]},
                    **kwargs,
                ),
                rtol=1e-8,
            )


def test_freq_weight_none_equals_ones():
    X, y, _ = _make_data("poisson")
    a = _fit("poisson", X, y)
    b = _fit("poisson", X, y, freq_weight=np.ones(len(y)))
    np.testing.assert_allclose(a.coef_, b.coef_)
    for robust in [True, False]:
        np.testing.assert_allclose(
            a.covariance_matrix(X, y, robust=robust),
            b.covariance_matrix(X, y, robust=robust, freq_weight=np.ones(len(y))),
        )
    np.testing.assert_allclose(a.aic(X, y), b.aic(X, y, freq_weight=np.ones(len(y))))


def test_store_covariance_matrix_with_freq_weight():
    X, y, rng = _make_data("normal")
    sw = rng.uniform(0.5, 1.5, len(y))
    freq = rng.integers(1, 4, len(y)).astype(float)
    clusters = rng.integers(0, 6, len(y))

    model = GeneralizedLinearRegressor(alpha=0, gradient_tol=1e-12).fit(
        X,
        y,
        sample_weight=sw,
        freq_weight=freq,
        store_covariance_matrix=True,
        clusters=clusters,
    )
    stored = model.covariance_matrix_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recomputed = model.covariance_matrix(
            X, y, sample_weight=sw, freq_weight=freq, clusters=clusters
        )
    np.testing.assert_allclose(stored, recomputed, rtol=1e-10)

    model_cv = GeneralizedLinearRegressorCV(
        alphas=[1e-6, 1e-8], l1_ratio=0, cv=3, gradient_tol=1e-12
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_cv.fit(
            X, y, sample_weight=sw, freq_weight=freq, store_covariance_matrix=True
        )
        recomputed_cv = model_cv.covariance_matrix(
            X, y, sample_weight=sw, freq_weight=freq
        )
    np.testing.assert_allclose(model_cv.covariance_matrix_, recomputed_cv, rtol=1e-10)


def test_cv_freq_weight_uses_product_in_objective():
    X, y, rng = _make_data("poisson")
    sw = rng.uniform(0.5, 1.5, len(y))
    freq = rng.integers(1, 4, len(y)).astype(float)

    kwargs = {"alphas": [1e-1, 1e-2], "l1_ratio": 0.5, "cv": 3, "gradient_tol": 1e-10}
    a = GeneralizedLinearRegressorCV(family="poisson", **kwargs).fit(
        X, y, sample_weight=sw, freq_weight=freq
    )
    b = GeneralizedLinearRegressorCV(family="poisson", **kwargs).fit(
        X, y, sample_weight=sw * freq
    )
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-10)
    np.testing.assert_allclose(a.deviance_path_, b.deviance_path_, rtol=1e-10)


def test_wald_test_and_coef_table_pass_freq_weight():
    X, y, rng = _make_data("normal")
    freq = rng.integers(1, 4, len(y)).astype(float)
    idx = np.repeat(np.arange(len(y)), freq.astype(int))
    weighted = _fit("normal", X, y, freq_weight=freq)
    expanded = _fit("normal", X[idx], y[idx])

    table_w = weighted.coef_table(X, y, freq_weight=freq)
    table_e = expanded.coef_table(X[idx], y[idx])
    np.testing.assert_allclose(table_w["se"], table_e["se"], rtol=1e-8)

    R = np.array([[0, 1, 0, 0], [0, 0, 1, -1]])
    wald_w = weighted.wald_test(X, y, R=R, freq_weight=freq)
    wald_e = expanded.wald_test(X[idx], y[idx], R=R)
    np.testing.assert_allclose(wald_w.test_statistic, wald_e.test_statistic, rtol=1e-6)


@pytest.mark.parametrize(
    "freq_weight, match",
    [
        (-np.ones(10), "Frequency weights must be non-negative"),
        (np.ones(9), "Frequency weights must have the same length"),
        (np.zeros(10), "Frequency weights must not all be zero"),
    ],
)
def test_freq_weight_validation(freq_weight, match):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(10, 2)), rng.normal(size=10)
    with pytest.raises(ValueError, match=match):
        GeneralizedLinearRegressor().fit(X, y, freq_weight=freq_weight)


def test_freq_and_sample_weight_must_overlap():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(10, 2)), rng.normal(size=10)
    sw = np.r_[np.ones(5), np.zeros(5)]
    freq = np.r_[np.zeros(5), np.ones(5)]
    with pytest.raises(ValueError, match="must not be all zero"):
        GeneralizedLinearRegressor().fit(X, y, sample_weight=sw, freq_weight=freq)


def test_too_few_observations_raises():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(10, 2)), rng.normal(size=10)
    sw = np.r_[np.ones(3), np.zeros(7)]
    model = GeneralizedLinearRegressor(alpha=0).fit(X, y, sample_weight=sw)
    with pytest.raises(ValueError, match="must exceed the number of parameters"):
        model.covariance_matrix(X, y, sample_weight=sw)


def test_clusters_need_not_be_codes():
    X, y, rng = _make_data("normal")
    codes = rng.integers(0, 5, len(y))
    labels = np.array(["a", "b", "c", "d", "e"])[codes]
    model = _fit("normal", X, y)
    np.testing.assert_allclose(
        model.covariance_matrix(X, y, clusters=codes * 7 + 3),
        model.covariance_matrix(X, y, clusters=codes),
    )
    np.testing.assert_allclose(
        model.covariance_matrix(X, y, clusters=labels),
        model.covariance_matrix(X, y, clusters=codes),
    )


def test_custom_family_without_freq_weight_argument():
    """Families overriding the pre-freq_weight signatures keep working."""

    class LegacyNormal(NormalDistribution):
        def dispersion(self, y, mu, sample_weight=None, ddof=1, method="pearson"):
            return super().dispersion(y, mu, sample_weight, ddof, method)

        def log_likelihood(self, y, mu, sample_weight=None, dispersion=None):
            return super().log_likelihood(y, mu, sample_weight, dispersion)

    X, y, rng = _make_data("normal")
    sw = rng.uniform(0.5, 1.5, len(y))
    legacy = _fit(LegacyNormal(), X, y, sample_weight=sw)
    reference = _fit("normal", X, y, sample_weight=sw)

    np.testing.assert_allclose(
        legacy.std_errors(X, y, sample_weight=sw, robust=False),
        reference.std_errors(X, y, sample_weight=sw, robust=False),
    )
    np.testing.assert_allclose(legacy.aic(X, y, sw), reference.aic(X, y, sw))


def test_binomial_log_likelihood_accepts_lists():
    y, mu, w, f = [0.0, 1.0, 1.0], [0.2, 0.6, 0.9], [1.0, 2.0, 0.5], [1.0, 1.0, 3.0]
    expected = sum(
        fi * wi * (yi * np.log(mi) + (1 - yi) * np.log(1 - mi))
        for yi, mi, wi, fi in zip(y, mu, w, f)
    )
    np.testing.assert_allclose(
        BinomialDistribution().log_likelihood(y, mu, w, freq_weight=f), expected
    )
