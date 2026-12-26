"""Penalized smooth terms for generalized additive models.

The bases, penalties, identifiability constraints and penalty scaling follow
R's mgcv so that fits can be compared directly. See
`tests/glm/gam_reference/README.md` for the conventions and how they were
verified.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from formulaic.materializers.types import FactorValues
from formulaic.transforms.cubic_spline import cubic_spline
from formulaic.utils.stateful_transforms import stateful_transform
from scipy.interpolate import BSpline

# Marks the transform state of smooth terms in a formulaic model spec.
SMOOTH_STATE_KEY = "__glum_smooth__"

_SUPPORTED_BASES = ("ps", "cr", "cc", "re")


@dataclass
class SmoothTerm:
    """A penalized block of columns in the design matrix.

    Attributes
    ----------
    label : str
        mgcv-style label, e.g. `"s(x1)"`, `"s(x1):g2a"` or `"te(x1,x2)"`.
    expression : str
        The formula expression that created the term, e.g. `"s(x1, k=20)"`.
    columns : numpy.ndarray
        Indices of the term's columns among the features (without intercept).
    penalties : list of numpy.ndarray
        Penalty matrices on the term's coefficients, scaled as in mgcv.
    rank : int
        Rank of the sum of the penalties.
    null_space_dim : int
        Dimension of the unpenalized space of the term.
    sp : list of float or None
        Fixed smoothing parameters per penalty (`None` entries are estimated).
    bs : str
        Basis type.
    edf : float or None
        Effective degrees of freedom of the term (after fitting).
    """

    label: str
    expression: str
    columns: np.ndarray
    penalties: list[np.ndarray]
    rank: int
    null_space_dim: int
    sp: list[Optional[float]] = field(default_factory=list)
    bs: str = "ps"
    variables: tuple[str, ...] = ()
    raw_to_absorbed: Optional[np.ndarray] = None
    edf: Optional[float] = None


# Data conversion


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, nw.Series):
        x = x.to_numpy()
    elif hasattr(x, "to_numpy"):
        x = x.to_numpy()
    return np.asarray(x, dtype=np.float64)


def _to_labels(x) -> np.ndarray:
    if isinstance(x, nw.Series):
        x = x.to_native()
    if isinstance(x, pd.Series) and isinstance(x.dtype, pd.CategoricalDtype):
        return np.asarray(x.astype(object))
    return np.asarray(x, dtype=object)


def _categories(x) -> list:
    if isinstance(x, nw.Series):
        if isinstance(x.dtype, (nw.Categorical, nw.Enum)):
            return list(x.cat.get_categories().to_list())
        x = x.to_native()
    if isinstance(x, pd.Series) and isinstance(x.dtype, pd.CategoricalDtype):
        return list(x.cat.categories)
    if isinstance(x, pd.Categorical):
        return list(x.categories)
    return list(pd.unique(pd.Series(np.asarray(x, dtype=object)).dropna()))


def _is_categorical(x) -> bool:
    if isinstance(x, nw.Series):
        return not x.dtype.is_numeric()
    if isinstance(x, pd.Series):
        return not pd.api.types.is_numeric_dtype(x.dtype)
    return not np.issubdtype(np.asarray(x).dtype, np.number)


def _name(x, default: str) -> str:
    name = getattr(x, "name", None)
    return str(name) if name is not None else default


# Marginal bases


def _place_knots(x: np.ndarray, k: int) -> np.ndarray:
    # mgcv's place.knots: evenly spaced through the sorted unique values.
    u = np.unique(x)
    if len(u) < k:
        raise ValueError(
            f"A smooth with k={k} needs at least {k} unique covariate values; "
            f"got {len(u)}."
        )
    return np.interp(np.linspace(0, len(u) - 1, k), np.arange(len(u)), u)


def _pspline_knots(x: np.ndarray, k: int, m1: int) -> np.ndarray:
    # Equally spaced knots on the range widened by 0.1% on each side, with
    # m1 + 1 extra knots beyond each end (mgcv's smooth.construct.ps).
    nk = k - m1
    if nk < 2:
        raise ValueError(f"bs='ps' needs k > m[0] + 1; got k={k}, m[0]={m1}.")
    xl, xu = float(np.min(x)), float(np.max(x))
    if xu == xl:
        raise ValueError("A smooth needs a covariate with more than one value.")
    xl, xu = xl - (xu - xl) * 0.001, xu + (xu - xl) * 0.001
    dx = (xu - xl) / (nk - 1)
    return np.linspace(xl - dx * (m1 + 1), xu + dx * (m1 + 1), nk + 2 * m1 + 2)


def _pspline_basis(x: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    # B-spline basis with linear extrapolation beyond the boundary knots, as
    # in mgcv's Predict.matrix.pspline.smooth.
    n_basis = len(knots) - degree - 1
    lo, hi = knots[degree], knots[-degree - 1]
    inside = (x >= lo) & (x <= hi)
    out = np.zeros((len(x), n_basis))
    if inside.any():
        out[inside] = BSpline.design_matrix(x[inside], knots, degree).toarray()
    for bound, mask in ((lo, x < lo), (hi, x > hi)):
        if mask.any():
            value = BSpline.design_matrix(np.array([bound]), knots, degree).toarray()
            eye = np.eye(n_basis)
            slope = np.array(
                [
                    BSpline(knots, eye[j], degree).derivative()(bound)
                    for j in range(n_basis)
                ]
            )
            out[mask] = value + (x[mask] - bound)[:, None] * slope[None, :]
    return out


def _difference_penalty(k: int, order: int) -> np.ndarray:
    D = np.diff(np.eye(k), n=order, axis=0)
    return D.T @ D


def _cubic_basis(x: np.ndarray, knots: np.ndarray, cyclic: bool) -> np.ndarray:
    columns = cubic_spline(
        x,
        knots=list(knots[1:-1]),
        lower_bound=float(knots[0]),
        upper_bound=float(knots[-1]),
        cyclic=cyclic,
        extrapolation="extend",
        _state={},
    )
    return np.column_stack(list(columns.values()))


def _cr_penalty(knots: np.ndarray) -> np.ndarray:
    # Integrated squared second derivative of the natural cubic spline
    # parameterized by its values at the knots.
    h = np.diff(knots)
    n = len(knots)
    D = np.zeros((n - 2, n))
    B = np.zeros((n - 2, n - 2))
    for i in range(n - 2):
        D[i, i] = 1 / h[i]
        D[i, i + 1] = -1 / h[i] - 1 / h[i + 1]
        D[i, i + 2] = 1 / h[i + 1]
        B[i, i] = (h[i] + h[i + 1]) / 3
        if i < n - 3:
            B[i, i + 1] = B[i + 1, i] = h[i + 1] / 6
    S = D.T @ np.linalg.solve(B, D)
    return (S + S.T) / 2


def _cc_penalty(knots: np.ndarray) -> np.ndarray:
    # Cyclic version of `_cr_penalty`: k knots give k - 1 coefficients.
    h = np.diff(knots)
    n = len(knots) - 1
    D = np.zeros((n, n))
    B = np.zeros((n, n))
    for i in range(n):
        h_prev = h[i - 1] if i > 0 else h[n - 1]
        h_next = h[i]
        B[i, (i - 1) % n] += h_prev / 6
        B[i, i] += (h_prev + h_next) / 3
        B[i, (i + 1) % n] += h_next / 6
        D[i, (i - 1) % n] += 1 / h_prev
        D[i, i] += -(1 / h_prev + 1 / h_next)
        D[i, (i + 1) % n] += 1 / h_next
    S = D.T @ np.linalg.solve(B, D)
    return (S + S.T) / 2


def _parse_m(bs: str, m) -> tuple[int, int]:
    if bs != "ps":
        if m is not None:
            raise ValueError(f"m is only supported for bs='ps'; got bs={bs!r}.")
        return (2, 2)
    if m is None:
        return (2, 2)
    m = np.atleast_1d(m).astype(int)
    if len(m) == 1:
        return (int(m[0]), int(m[0]))
    return (int(m[0]), int(m[1]))


def _default_k(bs: str, k: Optional[int], tensor: bool) -> int:
    if k is not None and k > 0:
        return int(k)
    return 5 if tensor else 10


def _make_marginal(x: np.ndarray, bs: str, k: int, m) -> dict:
    """Compute the state (knots etc.) of a marginal basis from training data."""
    if bs == "ps":
        m1, m2 = _parse_m(bs, m)
        if m2 >= k:
            raise ValueError(f"bs='ps' needs m[1] < k; got m[1]={m2}, k={k}.")
        return {
            "bs": "ps",
            "knots": _pspline_knots(x, k, m1),
            "degree": m1 + 1,
            "m": (m1, m2),
        }
    if bs in ("cr", "cc"):
        _parse_m(bs, m)
        if k < (4 if bs == "cc" else 3):
            raise ValueError(f"bs={bs!r} needs a larger k; got k={k}.")
        return {"bs": bs, "knots": _place_knots(x, k)}
    raise ValueError(
        f"Unsupported basis {bs!r}; supported bases are {', '.join(_SUPPORTED_BASES)}."
    )


def _marginal_basis(state: dict, x: np.ndarray) -> np.ndarray:
    if state["bs"] == "ps":
        return _pspline_basis(x, np.asarray(state["knots"]), state["degree"])
    return _cubic_basis(x, np.asarray(state["knots"]), cyclic=state["bs"] == "cc")


def _marginal_penalty(state: dict) -> np.ndarray:
    if state["bs"] == "ps":
        k = len(state["knots"]) - state["degree"] - 1
        return _difference_penalty(k, state["m"][1])
    if state["bs"] == "cr":
        return _cr_penalty(np.asarray(state["knots"]))
    return _cc_penalty(np.asarray(state["knots"]))


# Shared helpers


def _penalty_scale(X_raw: np.ndarray, S_raw: np.ndarray) -> float:
    # mgcv's smoothCon(scale.penalty = TRUE), on the unconstrained basis.
    maXX = np.abs(X_raw).sum(axis=1).max() ** 2
    return float(np.abs(S_raw).sum(axis=0).max() / maXX)


def _sum_to_zero(X_raw: np.ndarray) -> np.ndarray:
    # The (unweighted) constraint 1' X b = 0, absorbed as in mgcv: Z spans
    # the orthogonal complement of colMeans(X) and numpy's Householder QR
    # gives the same Z as R, signs included.
    C = X_raw.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(C.T, mode="complete")
    return Q[:, 1:]


def _penalty_rank(penalties: Sequence[np.ndarray]) -> int:
    total = sum(S / max(np.abs(S).max(), 1e-300) for S in penalties)
    return int(
        np.linalg.matrix_rank(total, tol=1e-9 * max(np.abs(total).max(), 1e-300))
    )


def _null_space_penalty(penalties: Sequence[np.ndarray], rank: int) -> np.ndarray:
    total = sum(S / max(np.abs(S).max(), 1e-300) for S in penalties)
    _, vectors = np.linalg.eigh((total + total.T) / 2)
    null = vectors[:, : total.shape[0] - rank]
    return null @ null.T


def _factor_values(columns: dict) -> FactorValues:
    return FactorValues(
        columns,
        kind="numerical",
        spans_intercept=False,
        format="{name}[{field}]",
        encoded=False,
    )


def _check_sp(sp, n_penalties: int) -> Optional[list]:
    if sp is None:
        return None
    sp = list(np.atleast_1d(np.asarray(sp, dtype=float)))
    if len(sp) != n_penalties:
        raise ValueError(
            f"sp must have one value per penalty ({n_penalties}); got {len(sp)}."
        )
    if any(v < 0 for v in sp):
        raise ValueError("sp must be non-negative.")
    return sp


# Formula transforms


@stateful_transform
def s(
    *data,
    k: Optional[int] = None,
    bs: str = "ps",
    m=None,
    by=None,
    sp=None,
    select: bool = False,
    _state: dict = {},  # noqa: B006
):
    """Penalized smooth of one covariate, for use in GAM formulas.

    Parameters
    ----------
    data
        The covariate. For `bs="re"`, a factor, optionally followed by a
        numeric covariate for random slopes.
    k : int, optional
        Basis dimension before the identifiability constraint (default 10).
    bs : str
        `"ps"` (P-splines, default), `"cr"` (cubic regression splines),
        `"cc"` (cyclic cubic regression splines) or `"re"` (random effects).
    m : int or tuple of int, optional
        For `bs="ps"`: `(m1, m2)` gives B-splines of degree `m1 + 1` and an
        order-`m2` difference penalty. Default `(2, 2)`.
    by : optional
        A factor (one smooth per level, each with its own smoothing parameter)
        or a numeric variable (varying coefficient model).
    sp : float or sequence of float, optional
        Fixed smoothing parameters. Estimated if omitted.
    select : bool
        Add a penalty on the null space, so the term can be removed entirely.
    """
    if len(data) == 0:
        raise ValueError("s() needs a covariate.")
    if bs == "re":
        return _random_effect(data, by=by, sp=sp, _state=_state)
    if len(data) > 1:
        raise ValueError(
            "s() smooths a single covariate. Use te() for smooths of several "
            "covariates."
        )
    x_series = data[0]
    x = _to_numpy(x_series)
    by_kind = None if by is None else ("factor" if _is_categorical(by) else "numeric")

    if SMOOTH_STATE_KEY not in _state:
        k_ = _default_k(bs, k, tensor=False)
        marginal = _make_marginal(x, bs, k_, m)
        X_raw = _marginal_basis(marginal, x)
        S_raw = _marginal_penalty(marginal)
        scale = _penalty_scale(X_raw, S_raw)
        # A numeric `by` variable makes the smooth identifiable on its own.
        Z = None if by_kind == "numeric" else _sum_to_zero(X_raw)
        S = S_raw / scale if Z is None else Z.T @ (S_raw / scale) @ Z
        S = (S + S.T) / 2
        penalties = [S]
        rank = _penalty_rank(penalties)
        if select and rank < S.shape[0]:
            penalties.append(_null_space_penalty(penalties, rank))
        variable = _name(x_series, "x")
        state = {
            "kind": "s",
            "bs": bs,
            "marginals": [marginal],
            "Z": Z,
            "penalties": penalties,
            "S_scale": [scale] + [1.0] * (len(penalties) - 1),
            "variables": [variable],
            "by_kind": by_kind,
            "by_name": None if by is None else _name(by, "by"),
            "by_levels": _categories(by) if by_kind == "factor" else None,
            "sp": _check_sp(sp, len(penalties)),
        }
        _state[SMOOTH_STATE_KEY] = state
    state = _state[SMOOTH_STATE_KEY]

    X_raw = _marginal_basis(state["marginals"][0], x)
    X = X_raw if state["Z"] is None else X_raw @ state["Z"]
    n_cols = X.shape[1]

    if state["by_kind"] is None:
        return _factor_values({str(i + 1): X[:, i] for i in range(n_cols)})
    if state["by_kind"] == "numeric":
        z = _to_numpy(by)
        return _factor_values({str(i + 1): X[:, i] * z for i in range(n_cols)})
    labels = _to_labels(by)
    unknown = set(pd.unique(labels)) - set(state["by_levels"]) - {None}
    if unknown:
        raise ValueError(
            f"Unknown levels of the by variable: {sorted(map(str, unknown))}."
        )
    columns = {}
    for level in state["by_levels"]:
        indicator = (labels == level).astype(np.float64)
        for i in range(n_cols):
            columns[f"{level}.{i + 1}"] = X[:, i] * indicator
    return _factor_values(columns)


def _random_effect(data, by, sp, _state: dict):
    if by is not None:
        raise ValueError("by is not supported for bs='re'.")
    g = data[0]
    if SMOOTH_STATE_KEY not in _state:
        levels = _categories(g)
        n_cols = len(levels)
        if len(data) > 2:
            raise ValueError(
                "s(..., bs='re') takes a factor and at most one covariate."
            )
        _state[SMOOTH_STATE_KEY] = {
            "kind": "s",
            "bs": "re",
            "levels": levels,
            "penalties": [np.eye(n_cols)],
            "S_scale": [1.0],
            "variables": [_name(d, f"x{i}") for i, d in enumerate(data)],
            "by_kind": None,
            "sp": _check_sp(sp, 1),
            "Z": None,
        }
    state = _state[SMOOTH_STATE_KEY]
    levels = state["levels"]
    labels = _to_labels(g)
    unknown = set(pd.unique(labels)) - set(levels) - {None}
    if unknown:
        raise ValueError(
            f"Unknown levels in random effect: {sorted(map(str, unknown))}."
        )
    if len(data) == 1:
        # A categorical column, which tabmat stores as a CategoricalMatrix.
        # spans_intercept=False keeps all levels when the materializer
        # ensures full rank: the penalty identifies the coefficients.
        values = pd.Series(pd.Categorical(labels, categories=levels))
        return FactorValues(
            nw.from_native(values, series_only=True),
            kind="categorical",
            spans_intercept=False,
        )
    z = _to_numpy(data[1])
    return _factor_values(
        {str(level): (labels == level).astype(np.float64) * z for level in levels}
    )


@stateful_transform
def te(
    *data,
    k=None,
    bs="cr",
    m=None,
    sp=None,
    select: bool = False,
    _state: dict = {},  # noqa: B006
):
    """Tensor product smooth of several covariates, for use in GAM formulas.

    Each covariate gets a marginal basis and penalty. The tensor product has
    one penalty (and smoothing parameter) per covariate.

    Parameters
    ----------
    data
        Two or more covariates.
    k : int or sequence of int, optional
        Marginal basis dimensions (default 5 each).
    bs : str or sequence of str
        Marginal bases: `"cr"` (default), `"ps"` or `"cc"`.
    m : optional
        Marginal `m` for `bs="ps"` margins (one value or one per margin).
    sp : sequence of float, optional
        Fixed smoothing parameters, one per margin.
    select : bool
        Add a penalty on the null space.
    """
    d = len(data)
    if d < 2:
        raise ValueError("te() needs at least two covariates; use s() for one.")
    xs = [_to_numpy(x) for x in data]

    if SMOOTH_STATE_KEY not in _state:
        ks = list(np.broadcast_to(np.atleast_1d(k if k is not None else -1), d))
        bss = [bs] * d if isinstance(bs, str) else list(bs)
        ms = [m] * d if (m is None or np.isscalar(m)) else list(m)
        if len(bss) != d or len(ms) != d:
            raise ValueError("te(): bs and m must have one entry per covariate.")
        marginals = [
            _make_marginal(x, b, _default_k(b, int(kk), tensor=True), mm)
            for x, b, kk, mm in zip(xs, bss, ks, ms)
        ]
        for mg, x in zip(marginals, xs):
            _reparameterize_marginal(mg, x)
        bases = [_tensor_marginal_basis(mg, x) for mg, x in zip(marginals, xs)]
        X_raw = _row_kronecker(bases)
        marginal_penalties = []
        for mg in marginals:
            Sm = _marginal_penalty(mg)
            if mg.get("XP") is not None:
                Sm = mg["XP"].T @ Sm @ mg["XP"]
            # Normalizing has no effect on the final (scaled) penalties, but
            # keeps the Kronecker products well scaled.
            marginal_penalties.append(Sm / np.linalg.eigvalsh(Sm).max())
        sizes = [B.shape[1] for B in bases]
        S_raw = []
        for j, Sm in enumerate(marginal_penalties):
            factors = [np.eye(n) for n in sizes]
            factors[j] = Sm
            S_raw.append(_kron_all(factors))
        scales = [_penalty_scale(X_raw, S) for S in S_raw]
        Z = _sum_to_zero(X_raw)
        penalties = [Z.T @ (S / sc) @ Z for S, sc in zip(S_raw, scales)]
        penalties = [(S + S.T) / 2 for S in penalties]
        rank = _penalty_rank(penalties)
        if select and rank < penalties[0].shape[0]:
            penalties.append(_null_space_penalty(penalties, rank))
            scales.append(1.0)
        _state[SMOOTH_STATE_KEY] = {
            "kind": "te",
            "bs": "te",
            "marginals": marginals,
            "Z": Z,
            "penalties": penalties,
            "S_scale": scales,
            "variables": [_name(x, f"x{i}") for i, x in enumerate(data)],
            "by_kind": None,
            "sp": _check_sp(sp, len(penalties)),
        }
    state = _state[SMOOTH_STATE_KEY]
    bases = [_tensor_marginal_basis(mg, x) for mg, x in zip(state["marginals"], xs)]
    X = _row_kronecker(bases) @ state["Z"]
    return _factor_values({str(i + 1): X[:, i] for i in range(X.shape[1])})


def _reparameterize_marginal(marginal: dict, x: np.ndarray) -> None:
    # mgcv's te(..., np = TRUE): margins other than cr and cc are
    # reparameterized so that the coefficients are function values at evenly
    # spaced points over the range of the covariate.
    marginal["XP"] = None
    if marginal["bs"] in ("cr", "cc"):
        return
    n_basis = len(marginal["knots"]) - marginal["degree"] - 1
    grid = np.linspace(np.min(x), np.max(x), n_basis)
    U, d, Vt = np.linalg.svd(_marginal_basis(marginal, grid))
    if d[-1] / d[0] < np.finfo(float).eps ** 0.66:
        return
    marginal["XP"] = Vt.T @ (U.T / d[:, None])


def _tensor_marginal_basis(marginal: dict, x: np.ndarray) -> np.ndarray:
    X = _marginal_basis(marginal, x)
    return X if marginal.get("XP") is None else X @ marginal["XP"]


def _row_kronecker(bases: Sequence[np.ndarray]) -> np.ndarray:
    # Row-wise Kronecker product; the first margin varies slowest.
    out = bases[0]
    for B in bases[1:]:
        out = (out[:, :, None] * B[:, None, :]).reshape(out.shape[0], -1)
    return out


def _kron_all(factors: Sequence[np.ndarray]) -> np.ndarray:
    out = factors[0]
    for f in factors[1:]:
        out = np.kron(out, f)
    return out


SMOOTH_TRANSFORMS: dict[str, Any] = {"s": s, "te": te}


# Collecting smooth terms after materialization


def _short_label(state: dict) -> str:
    if state["kind"] == "te":
        return "te(" + ",".join(state["variables"]) + ")"
    return "s(" + ",".join(state["variables"]) + ")"


def collect_smooth_terms(model_spec, feature_names: Sequence[str]) -> list[SmoothTerm]:
    """Find the smooth terms of a materialized formula and their columns."""
    transform_state = getattr(model_spec, "transform_state", {}) or {}
    position = {name: i for i, name in enumerate(feature_names)}
    terms: list[SmoothTerm] = []

    for term, scoped_terms, column_names in model_spec.structure:
        smooth_factors = []
        n_factors = 0
        for scoped_term in scoped_terms:
            for scoped_factor in scoped_term.factors:
                n_factors += 1
                expr = scoped_factor.factor.expr
                state = transform_state.get(expr)
                if isinstance(state, dict) and SMOOTH_STATE_KEY in state:
                    smooth_factors.append((expr, state[SMOOTH_STATE_KEY]))
        if not smooth_factors:
            continue
        if n_factors > 1 or len(scoped_terms) > 1:
            raise ValueError(
                f"Smooth terms cannot be interacted with other terms ({term}). "
                "Use the by argument of s() or te() instead."
            )
        expr, state = smooth_factors[0]
        columns = np.array([position[c] for c in column_names])
        label = _short_label(state)

        if state.get("by_kind") == "factor":
            levels = state["by_levels"]
            n_per_level = len(columns) // len(levels)
            for i, level in enumerate(levels):
                terms.append(
                    SmoothTerm(
                        label=f"{label}:{state['by_name']}{level}",
                        expression=expr,
                        columns=columns[i * n_per_level : (i + 1) * n_per_level],
                        penalties=[np.asarray(S) for S in state["penalties"]],
                        rank=_penalty_rank(state["penalties"]),
                        null_space_dim=_null_dim(state),
                        sp=list(state["sp"])
                        if state["sp"]
                        else [None] * len(state["penalties"]),
                        bs=state["bs"],
                        variables=tuple(state["variables"]),
                        raw_to_absorbed=state.get("Z"),
                    )
                )
            continue
        if state.get("by_kind") == "numeric":
            label = f"{label}:{state['by_name']}"
        terms.append(
            SmoothTerm(
                label=label,
                expression=expr,
                columns=columns,
                penalties=[np.asarray(S) for S in state["penalties"]],
                rank=_penalty_rank(state["penalties"]),
                null_space_dim=_null_dim(state),
                sp=list(state["sp"])
                if state["sp"]
                else [None] * len(state["penalties"]),
                bs=state["bs"],
                variables=tuple(state["variables"]),
                raw_to_absorbed=state.get("Z"),
            )
        )
    return terms


def _null_dim(state: dict) -> int:
    penalties = state["penalties"]
    return penalties[0].shape[0] - _penalty_rank(penalties)


# Public helper


def basis_and_penalty(
    x,
    bs: str = "ps",
    k: Optional[int] = None,
    m: Optional[Union[int, Sequence[int]]] = None,
    constraint: bool = True,
    scale_penalty: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a smooth basis and its penalty matrix for an array.

    This is what `s()` does inside a formula. It is useful with the array
    interface of [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor]:
    pass the basis as features and the penalty (times a smoothing parameter)
    as `P2`.

    Parameters
    ----------
    x : array-like
        The covariate.
    bs : str
        `"ps"` (P-splines), `"cr"` (cubic regression splines) or `"cc"`
        (cyclic cubic regression splines).
    k : int, optional
        Basis dimension before the constraint (default 10).
    m : int or tuple of int, optional
        For `bs="ps"`: B-spline degree minus one and difference order.
    constraint : bool
        Absorb the sum-to-zero constraint (one fewer column).
    scale_penalty : bool
        Scale the penalty as mgcv does, so that smoothing parameters are
        comparable to mgcv's.

    Returns
    -------
    tuple of numpy.ndarray
        The basis (n, k') and the penalty (k', k').

    Examples
    --------
    The basis and penalty can be used to fit a penalized spline with
    :class:`~glum.GeneralizedLinearRegressor`, for example to combine it with
    L1 penalties on other features. glum divides the deviance by the sum of the
    weights, so a smoothing parameter ``sp`` on mgcv's scale corresponds to
    ``P2 = sp * S / n`` with ``alpha=1``. Pass ``penalized=True`` to
    :meth:`~glum.GeneralizedLinearRegressor.covariance_matrix` to get standard
    errors that account for the penalty.

    >>> import numpy as np
    >>> from glum import GeneralizedLinearRegressor, basis_and_penalty
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 1, 500)
    >>> y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 500)
    >>> X, S = basis_and_penalty(x, bs="ps", k=10)
    >>> X.shape, S.shape
    ((500, 9), (9, 9))
    >>> sp = 1.0
    >>> model = GeneralizedLinearRegressor(alpha=1, P2=sp * S / len(x)).fit(X, y)
    >>> covariance = model.covariance_matrix(X, y, penalized=True)
    >>> covariance.shape
    (10, 10)
    """
    x = _to_numpy(x)
    marginal = _make_marginal(x, bs, _default_k(bs, k, tensor=False), m)
    X = _marginal_basis(marginal, x)
    S = _marginal_penalty(marginal)
    if scale_penalty:
        S = S / _penalty_scale(X, S)
    if constraint:
        Z = _sum_to_zero(X)
        X, S = X @ Z, Z.T @ S @ Z
    return X, (S + S.T) / 2
