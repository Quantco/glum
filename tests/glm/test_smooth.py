import gzip
import json
import pickle
from functools import cache
from pathlib import Path

import formulaic
import numpy as np
import pandas as pd
import pytest
import tabmat as tm

from glum import (
    GeneralizedAdditiveRegressor,
    GeneralizedLinearRegressor,
    basis_and_penalty,
)
from glum._smooth import SMOOTH_TRANSFORMS, collect_smooth_terms

REFERENCE_DIR = Path(__file__).parent / "gam_reference"

# Basis fixtures: (file, formula term)
BASIS_CASES = {
    "basis_ps": ("x1", dict(bs="ps", k=10)),
    "basis_ps_k20_m31": ("x1", dict(bs="ps", k=20, m=(3, 1))),
    "basis_cr": ("x1", dict(bs="cr", k=10)),
    "basis_cc": ("xc", dict(bs="cc", k=10)),
}


@cache
def _load(name: str) -> dict:
    with gzip.open(REFERENCE_DIR / f"{name}.json.gz", "rt") as f:
        return json.load(f)


@cache
def _data() -> pd.DataFrame:
    df = pd.read_csv(REFERENCE_DIR / "data.csv")
    df["g"] = df["g"].astype("category")
    df["g2"] = df["g2"].astype("category")
    return df


def _term(covariate: str, kwargs: dict) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    return f"s({covariate}, {args})"


def _model_matrix(formula: str, data: pd.DataFrame):
    return formulaic.model_matrix(formula, data, context=dict(SMOOTH_TRANSFORMS))


@pytest.mark.parametrize("case", BASIS_CASES)
def test_basis_and_penalty_raw(case):
    ref = _load(case)
    covariate, kwargs = BASIS_CASES[case]
    x = _data()[covariate].to_numpy()[: ref["n"]]
    basis, S = basis_and_penalty(x, constraint=False, scale_penalty=False, **kwargs)
    np.testing.assert_allclose(basis(x), np.asarray(ref["raw"]["X"]), atol=1e-12)
    np.testing.assert_allclose(S, np.asarray(ref["raw"]["S"]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("case", BASIS_CASES)
def test_basis_and_penalty_absorbed_and_scaled(case):
    ref = _load(case)
    covariate, kwargs = BASIS_CASES[case]
    x = _data()[covariate].to_numpy()[: ref["n"]]
    basis, S = basis_and_penalty(x, **kwargs)
    np.testing.assert_allclose(basis(x), np.asarray(ref["absorbed"]["X"]), atol=1e-12)
    S_ref = np.asarray(ref["scaled"]["S"])
    np.testing.assert_allclose(S, S_ref, rtol=1e-9, atol=1e-9 * np.abs(S_ref).max())
    assert (
        np.linalg.matrix_rank(S, tol=1e-8 * np.abs(S).max()) == ref["absorbed"]["rank"]
    )


@pytest.mark.parametrize("case", BASIS_CASES)
def test_basis_and_penalty_new_data(case):
    # The basis must keep the training knots and constraint on new data,
    # including outside the training range and after pickling.
    ref = _load(case)
    covariate, kwargs = BASIS_CASES[case]
    x = _data()[covariate].to_numpy()[: ref["n"]]
    basis, _ = basis_and_penalty(x, **kwargs)
    basis = pickle.loads(pickle.dumps(basis))
    newdata = pd.read_csv(REFERENCE_DIR / "newdata.csv")
    np.testing.assert_allclose(
        basis(newdata[covariate]), np.asarray(ref["newdata_X_absorbed"]), atol=1e-12
    )
    np.testing.assert_allclose(
        basis(ref["extrapolation_x"]),
        np.asarray(ref["extrapolation_X_absorbed"]),
        atol=1e-10,
    )


def test_basis_and_penalty_glm_matches_gam():
    # A GLM with the basis and penalty reproduces the GAM with the same
    # smoothing parameter, also for predictions on a few new values. Adding an
    # L1 penalty with l1_ratio=0.5 only requires doubling the penalties.
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({"x": rng.uniform(0, 1, n)})
    df["y"] = rng.poisson(np.exp(np.sin(2 * np.pi * df["x"])))
    new = pd.DataFrame({"x": [0.1, 0.35, 0.8]})
    sp = 2.0
    gam = GeneralizedAdditiveRegressor(
        formula="y ~ s(x)",
        family="poisson",
        smoothing="fixed",
        sp=[sp],
        gradient_tol=1e-9,
    ).fit(df)
    basis, S = basis_and_penalty(df["x"])
    ridge = GeneralizedLinearRegressor(
        family="poisson", alpha=1, P2=sp * S / n, gradient_tol=1e-9
    ).fit(basis(df["x"]), df["y"])
    np.testing.assert_allclose(ridge.predict(basis(new["x"])), gam.predict(new))
    elastic_net = GeneralizedLinearRegressor(
        family="poisson",
        alpha=1,
        l1_ratio=0.5,
        P1=np.zeros(S.shape[0]),
        P2=2 * sp * S / n,
        gradient_tol=1e-9,
    ).fit(basis(df["x"]), df["y"])
    np.testing.assert_allclose(
        elastic_net.predict(basis(new["x"])), gam.predict(new), rtol=1e-6
    )


@pytest.mark.parametrize("case", BASIS_CASES)
def test_formula_basis_predicts_new_data(case):
    # The stateful transform must reuse the training knots, constraint and
    # penalty scaling on new data, including outside the training range.
    ref = _load(case)
    covariate, kwargs = BASIS_CASES[case]
    train = _data().iloc[: ref["n"]]
    mm = _model_matrix(f"{_term(covariate, kwargs)} - 1", train)
    np.testing.assert_allclose(
        mm.to_numpy(), np.asarray(ref["absorbed"]["X"]), atol=1e-12
    )

    newdata = pd.read_csv(REFERENCE_DIR / "newdata.csv")
    new = mm.model_spec.get_model_matrix(newdata, context=dict(SMOOTH_TRANSFORMS))
    np.testing.assert_allclose(
        new.to_numpy(), np.asarray(ref["newdata_X_absorbed"]), atol=1e-12
    )

    extrapolation = pd.DataFrame({covariate: ref["extrapolation_x"]})
    extra = mm.model_spec.get_model_matrix(
        extrapolation, context=dict(SMOOTH_TRANSFORMS)
    )
    np.testing.assert_allclose(
        extra.to_numpy(), np.asarray(ref["extrapolation_X_absorbed"]), atol=1e-10
    )


@pytest.mark.parametrize(
    "case",
    [
        "fit_gaussian",
        "fit_binomial",
        "fit_re_gaussian",
        "fit_by_gaussian",
        "fit_te_gaussian",
        "fit_select_gaussian",
    ],
)
def test_formula_model_matrix_and_penalties_match_mgcv(case):
    ref = _load(case)
    formula = ref["formula"].split("~", 1)[1].replace('"', "'")
    formula = formula.replace("c(6, 6)", "6")
    if (ref["extra_args"] or {}).get("select"):
        formula = formula.replace("')", "', select=True)")
    X = tm.from_formula(
        formula,
        _data(),
        include_intercept=True,
        ensure_full_rank=True,
        context=dict(SMOOTH_TRANSFORMS),
    )
    np.testing.assert_allclose(
        X.toarray(), np.asarray(ref["fits"]["fixed"]["model_matrix"]), atol=1e-11
    )

    terms = collect_smooth_terms(X.model_spec, X.model_spec.column_names)
    assert len(terms) == len(ref["smooths"])
    for term, smooth in zip(terms, ref["smooths"]):
        columns = np.arange(smooth["first_para"] - 1, smooth["last_para"])
        np.testing.assert_array_equal(term.columns, columns)
        assert len(term.penalties) == len(smooth["S"])
        for S, S_ref in zip(term.penalties, smooth["S"]):
            S_ref = np.asarray(S_ref)
            np.testing.assert_allclose(S, S_ref, atol=1e-9 * np.abs(S_ref).max())
        if isinstance(smooth["rank"], list):
            # mgcv reports the rank of each penalty; check them one by one.
            for S, rank in zip(term.penalties, smooth["rank"]):
                assert np.linalg.matrix_rank(S, tol=1e-8 * np.abs(S).max()) == rank
        else:
            assert term.rank == smooth["rank"]
        assert term.null_space_dim == smooth["null_space_dim"]


def test_factor_by_labels():
    X = tm.from_formula(
        "g2 + s(x1, by=g2)",
        _data(),
        include_intercept=True,
        ensure_full_rank=True,
        context=dict(SMOOTH_TRANSFORMS),
    )
    terms = collect_smooth_terms(X.model_spec, X.model_spec.column_names)
    assert [t.label for t in terms] == ["s(x1):g2a", "s(x1):g2b", "s(x1):g2c"]
    # Each level's smooth is zero outside the level.
    Xd = X.toarray()
    g2 = _data()["g2"].to_numpy()
    for term, level in zip(terms, ["a", "b", "c"]):
        assert np.all(Xd[g2 != level][:, term.columns] == 0)


def test_random_effect_keeps_all_levels():
    X = tm.from_formula(
        "s(g, bs='re')",
        _data(),
        include_intercept=True,
        ensure_full_rank=True,
        context=dict(SMOOTH_TRANSFORMS),
    )
    terms = collect_smooth_terms(X.model_spec, X.model_spec.column_names)
    assert len(terms[0].columns) == _data()["g"].nunique()
    np.testing.assert_array_equal(terms[0].penalties[0], np.eye(8))


def test_smooth_interaction_raises():
    X = tm.from_formula(
        "s(x1):x2",
        _data(),
        include_intercept=True,
        context=dict(SMOOTH_TRANSFORMS),
    )
    with pytest.raises(ValueError, match="interact"):
        collect_smooth_terms(X.model_spec, X.model_spec.column_names)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(bs="cr", m=2), "m is only supported"),
        (dict(bs="xx"), "Unsupported basis"),
        (dict(bs="ps", k=2), "k"),
    ],
)
def test_invalid_smooth_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        basis_and_penalty(_data()["x1"].to_numpy(), **kwargs)


@pytest.mark.parametrize(
    "formula",
    [
        "s(x, bs='ps') - 1",
        "s(x, bs='cr') - 1",
        "s(x, bs='cc') - 1",
        "s(x, by=z) - 1",
        "te(x, w) - 1",
    ],
)
def test_bases_from_distinct_values_match_direct_evaluation(formula, monkeypatch):
    # For large data with repeated values, bases are evaluated at the distinct
    # values and expanded. The columns, and the state used for new data, must
    # be the same as from evaluating the bases at every value.
    import glum._smooth as smooth

    rng = np.random.default_rng(5)
    n = 5000
    data = pd.DataFrame(
        {
            "x": rng.integers(0, 40, size=n) / 40,
            "w": rng.integers(0, 25, size=n) / 25,
            "z": rng.normal(size=n),
        }
    )
    newdata = data.sample(300, random_state=0)
    fast = _model_matrix(formula, data)
    monkeypatch.setattr(
        smooth, "_unique_values", lambda x: (np.asarray(x, float), None)
    )
    direct = _model_matrix(formula, data)
    np.testing.assert_allclose(fast.to_numpy(), direct.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(
        fast.model_spec.get_model_matrix(newdata, context=dict(SMOOTH_TRANSFORMS)),
        direct.model_spec.get_model_matrix(newdata, context=dict(SMOOTH_TRANSFORMS)),
        atol=1e-12,
    )
