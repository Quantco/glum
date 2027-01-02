"""Penalized smooth terms for generalized additive models.

The formula interface (`s()`, `te()`) and the conventions for knots,
identifiability constraints and the scale of the penalties are compatible with
R's mgcv package, so that smoothing parameters and fits can be compared. The
bases and penalties are the standard ones: P-splines (Eilers and Marx, 1996),
natural and cyclic cubic regression splines and tensor products of them
(Wood, 2017, chapter 5). `tests/glm/gam_reference/README.md` describes how the
conventions are checked against mgcv's output.
"""

import ast
from collections.abc import Callable, Sequence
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
        Label, e.g. `"s(x1)"`, `"s(log(x1))"`, `"s(x1):g2a"` or `"te(x1,x2)"`.
    expression : str
        The formula expression that created the term, e.g. `"s(x1, k=20)"`.
    columns : numpy.ndarray
        Indices of the term's columns among the features (without intercept).
    penalties : list of numpy.ndarray
        Penalty matrices on the term's coefficients (scaled, see
        `_penalty_scale`).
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
    variables : tuple of str
        The covariates as written in the formula, e.g. `("x1",)` or
        `("log(x1)",)`.
    by, by_level : str or None, and object
        The `by` variable as written in the formula and, for a factor, the level
        that this smooth belongs to (`None` for numeric `by` variables).
    column_keys : tuple of str
        The keys under which the formula transform returns the term's columns
        (empty for random effects).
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
    by: Optional[str] = None
    by_level: Any = None
    column_keys: tuple[str, ...] = ()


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


def _observed_levels(x) -> list:
    # The levels that occur, in the order of the categories: like for
    # categorical terms, tabmat only encodes those.
    observed = set(pd.unique(_to_labels(x)))
    return [level for level in _categories(x) if level in observed]


def _check_no_missing(labels: np.ndarray, what: str) -> None:
    if pd.isna(labels).any():
        raise ValueError(f"The {what} of a smooth term has missing values.")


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
    # k knots at evenly spaced positions in the sorted unique values, with
    # linear interpolation between neighboring values.
    u = np.unique(x)
    if len(u) < k:
        raise ValueError(
            f"A smooth with k={k} needs at least {k} unique covariate values; "
            f"got {len(u)}."
        )
    return np.interp(np.linspace(0, len(u) - 1, k), np.arange(len(u)), u)


def _pspline_knots(x: np.ndarray, k: int, m1: int) -> np.ndarray:
    # Equally spaced knots on the range of x widened by 0.1% on each side, and
    # m1 + 1 extra knots beyond each end, so that k B-splines of degree m1 + 1
    # cover the range.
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
    # B-spline basis. Beyond the outermost interior knots, each basis function
    # is continued linearly with its value and slope at that knot.
    n_basis = len(knots) - degree - 1
    lo, hi = knots[degree], knots[-degree - 1]
    inside = (x >= lo) & (x <= hi)
    out = np.zeros((len(x), n_basis))
    if inside.any():
        out[inside] = BSpline.design_matrix(x[inside], knots, degree).toarray()
    outside = ~inside
    if outside.any():
        splines = BSpline(knots, np.eye(n_basis), degree)
        slopes = splines.derivative()
        bound = np.where(x[outside] < lo, lo, hi)
        out[outside] = splines(bound) + (x[outside] - bound)[:, None] * slopes(bound)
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


def _cubic_penalty(knots: np.ndarray, cyclic: bool) -> np.ndarray:
    # Integrated squared second derivative of the cubic spline interpolating
    # its coefficients at the knots. With gamma the second derivatives at the
    # interior knots, continuity of the first derivative gives B gamma = D beta,
    # so the penalty is D' B^{-1} D (Wood, 2017, section 5.3.1). A cyclic spline
    # has one coefficient fewer because the first and last knot coincide, and
    # its matrices wrap around.
    h = np.diff(knots)
    if cyclic:
        n = len(h)
        row = np.arange(n)
        left, mid, right = (row - 1) % n, row, (row + 1) % n
        h_left, h_right = h[left], h
        n_coef = n
    else:
        n = len(h) - 1
        row = np.arange(n)
        left, mid, right = row, row + 1, row + 2
        h_left, h_right = h[:-1], h[1:]
        n_coef = n + 2
    D = np.zeros((n, n_coef))
    np.add.at(D, (row, left), 1 / h_left)
    np.add.at(D, (row, mid), -1 / h_left - 1 / h_right)
    np.add.at(D, (row, right), 1 / h_right)
    B = np.diag((h_left + h_right) / 3)
    if cyclic:
        np.add.at(B, (row, right), h_right / 6)
        np.add.at(B, (right, row), h_right / 6)
    else:
        off_diagonal = np.diag(h_right[:-1] / 6, 1)
        B += off_diagonal + off_diagonal.T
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
    unique, inverse = _unique_values(x)
    if inverse is None:
        return _basis_at(state, x)
    return _basis_at(state, unique)[inverse]


def _basis_at(state: dict, x: np.ndarray) -> np.ndarray:
    if state["bs"] == "ps":
        return _pspline_basis(x, np.asarray(state["knots"]), state["degree"])
    return _cubic_basis(x, np.asarray(state["knots"]), cyclic=state["bs"] == "cc")


def _unique_values(x: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
    # The distinct values of x and the index of each value among them, if
    # there are clearly fewer distinct values than values. Bases are then
    # evaluated at the distinct values only, which is much cheaper for large
    # data sets, where covariates repeat.
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 1000:
        return x, None
    unique, inverse = np.unique(x, return_inverse=True)
    if len(unique) > len(x) // 2:
        return x, None
    return unique, inverse.reshape(-1)


def _marginal_penalty(state: dict) -> np.ndarray:
    if state["bs"] == "ps":
        k = len(state["knots"]) - state["degree"] - 1
        return _difference_penalty(k, state["m"][1])
    return _cubic_penalty(np.asarray(state["knots"]), cyclic=state["bs"] == "cc")


# Shared helpers


def _penalty_scale(X_raw: np.ndarray, S_raw: np.ndarray) -> float:
    # Penalties are divided by this factor to put them on the scale of X'X, so
    # that smoothing parameters are comparable across terms (and with mgcv):
    # the 1-norm of the penalty over the squared infinity-norm of the
    # unconstrained basis.
    return float(np.linalg.norm(S_raw, 1) / np.linalg.norm(X_raw, np.inf) ** 2)


def _sum_to_zero(X_raw: np.ndarray, counts: Optional[np.ndarray] = None) -> np.ndarray:
    # The constraint 1' X b = 0 makes the smooth sum to zero over the data.
    # It is absorbed by reparameterizing b = Z c, where the columns of Z are
    # an orthonormal basis of the complement of the column means of X, from a
    # Householder QR decomposition (Wood, 2017, section 1.8.1). With counts,
    # the rows of X_raw are distinct rows that occur that many times.
    if counts is None:
        C = X_raw.mean(axis=0, keepdims=True)
    else:
        C = (counts @ X_raw / counts.sum())[None, :]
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


def _output_keys(state: dict) -> list[list[str]]:
    # The keys of the columns a smooth transform returns before deleting any
    # (see `drop_smooth_columns`), one list per term: per level of a factor
    # `by` variable, otherwise a single one.
    n_cols = state["penalties"][0].shape[0]
    if state.get("by_kind") == "factor":
        return [
            [f"{level}.{i + 1}" for i in range(n_cols)] for level in state["by_levels"]
        ]
    return [[str(i + 1) for i in range(n_cols)]]


def _without_dropped(columns: dict, state: dict) -> dict:
    dropped = set(state.get("dropped", ()))
    return {key: value for key, value in columns.items() if key not in dropped}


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
        A factor (one smooth per level that occurs in the training data, each
        with its own smoothing parameter) or a numeric variable (varying
        coefficient model). A factor must not have missing values.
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

    # Evaluate the basis at the distinct values of x only (all of them if
    # they barely repeat) and expand it at the end.
    unique, inverse = _unique_values(x)
    if SMOOTH_STATE_KEY not in _state:
        k_ = _default_k(bs, k, tensor=False)
        marginal = _make_marginal(x, bs, k_, m)
        X_raw = _basis_at(marginal, unique)
        counts = (
            None if inverse is None else np.bincount(inverse, minlength=len(unique))
        )
        S_raw = _marginal_penalty(marginal)
        # The largest absolute row sum, which is the same over distinct rows.
        scale = _penalty_scale(X_raw, S_raw)
        # A numeric `by` variable makes the smooth identifiable on its own.
        Z = None if by_kind == "numeric" else _sum_to_zero(X_raw, counts)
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
            "by_levels": _observed_levels(by) if by_kind == "factor" else None,
            "sp": _check_sp(sp, len(penalties)),
        }
        _state[SMOOTH_STATE_KEY] = state
    state = _state[SMOOTH_STATE_KEY]

    X = _basis_at(state["marginals"][0], unique)
    if state["Z"] is not None:
        X = X @ state["Z"]
    if inverse is not None:
        X = X[inverse]
    n_cols = X.shape[1]

    if state["by_kind"] is None:
        return _factor_values(
            _without_dropped({str(i + 1): X[:, i] for i in range(n_cols)}, state)
        )
    if state["by_kind"] == "numeric":
        z = _to_numpy(by)
        return _factor_values(
            _without_dropped({str(i + 1): X[:, i] * z for i in range(n_cols)}, state)
        )
    labels = _to_labels(by)
    _check_no_missing(labels, "by variable")
    unknown = set(pd.unique(labels)) - set(state["by_levels"])
    if unknown:
        raise ValueError(
            f"Unknown levels of the by variable: {sorted(map(str, unknown))}."
        )
    columns = {}
    for level in state["by_levels"]:
        indicator = (labels == level).astype(np.float64)
        for i in range(n_cols):
            columns[f"{level}.{i + 1}"] = X[:, i] * indicator
    return _factor_values(_without_dropped(columns, state))


def _random_effect(data, by, sp, _state: dict):
    if by is not None:
        raise ValueError("by is not supported for bs='re'.")
    g = data[0]
    if SMOOTH_STATE_KEY not in _state:
        levels = _observed_levels(g)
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
    _check_no_missing(labels, "factor of a random slope")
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
    return _factor_values(
        _without_dropped({str(i + 1): X[:, i] for i in range(X.shape[1])}, state)
    )


def _reparameterize_marginal(marginal: dict, x: np.ndarray) -> None:
    # Reparameterize the margins of a tensor product so that their
    # coefficients are the values of the marginal function at evenly spaced
    # points over the range of the covariate, which makes the marginal
    # penalties comparable (Wood, 2017, section 5.6.2). The coefficients of
    # cubic regression splines already are function values at the knots.
    marginal["XP"] = None
    if marginal["bs"] in ("cr", "cc"):
        return
    n_basis = len(marginal["knots"]) - marginal["degree"] - 1
    grid = np.linspace(np.min(x), np.max(x), n_basis)
    X_grid = _marginal_basis(marginal, grid)
    if np.linalg.cond(X_grid) > 1e10:
        return
    marginal["XP"] = np.linalg.inv(X_grid)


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


def _covariates(expr: str, state: dict) -> tuple[tuple[str, ...], Optional[str]]:
    # The covariates and the `by` variable as written in the formula. The names of
    # the evaluated data are not enough: `log(x)` may have none, or that of `x`.
    names, by = tuple(state["variables"]), state.get("by_name")
    try:
        call = ast.parse(expr, mode="eval").body
    except SyntaxError:
        # For example, column names quoted with backticks.
        return names, by
    if not isinstance(call, ast.Call) or len(call.args) != len(names):
        return names, by
    names = tuple(ast.unparse(arg) for arg in call.args)
    for keyword in call.keywords:
        if keyword.arg == "by" and by is not None:
            by = ast.unparse(keyword.value)
    return names, by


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
        columns = np.array([position[c] for c in column_names], dtype=int)
        variables, by = _covariates(expr, state)
        label = f"{state['kind']}({','.join(variables)})"
        if state["bs"] == "re":
            terms.append(
                _smooth_term(label, expr, columns, state, variables, by, keys=None)
            )
            continue
        all_keys = _output_keys(state)
        if state.get("by_kind") == "factor":
            # One smooth per level, each with its own smoothing parameters.
            start = 0
            for level, keys in zip(state["by_levels"], all_keys):
                n_kept = len(_without_dropped(dict.fromkeys(keys), state))
                terms.append(
                    _smooth_term(
                        f"{label}:{by}{level}",
                        expr,
                        columns[start : start + n_kept],
                        state,
                        variables,
                        by,
                        keys=keys,
                        by_level=level,
                    )
                )
                start += n_kept
        else:
            if state.get("by_kind") == "numeric":
                label = f"{label}:{by}"
            terms.append(
                _smooth_term(
                    label, expr, columns, state, variables, by, keys=all_keys[0]
                )
            )
    return terms


def _smooth_term(
    label: str,
    expr: str,
    columns: np.ndarray,
    state: dict,
    variables: tuple[str, ...],
    by: Optional[str],
    keys: Optional[list[str]],
    by_level: Any = None,
) -> SmoothTerm:
    # `keys` are the keys of all columns of the term, including any deleted
    # for identifiability (see `drop_smooth_columns`).
    penalties = [np.asarray(S) for S in state["penalties"]]
    Z = state.get("Z")
    kept_keys: list[str] = []
    if keys is not None:
        dropped = set(state.get("dropped", ()))
        keep = [i for i, key in enumerate(keys) if key not in dropped]
        kept_keys = [keys[i] for i in keep]
        if len(keep) < len(keys):
            # Restrict the penalties (and the map from the basis to the
            # coefficients) to the remaining columns.
            penalties = [S[np.ix_(keep, keep)] for S in penalties]
            Z = (np.eye(len(keys)) if Z is None else Z)[:, keep]
    rank = _penalty_rank(penalties)
    return SmoothTerm(
        label=label,
        expression=expr,
        columns=columns,
        penalties=penalties,
        rank=rank,
        null_space_dim=penalties[0].shape[0] - rank,
        sp=list(state["sp"]) if state["sp"] else [None] * len(penalties),
        bs=state["bs"],
        variables=variables,
        by=by,
        by_level=by_level,
        raw_to_absorbed=Z,
        column_keys=tuple(kept_keys),
    )


def drop_smooth_columns(
    model_spec, terms: Sequence[SmoothTerm], drops: dict, feature_names
):
    """Return a model spec whose smooth terms omit some of their columns.

    Parameters
    ----------
    model_spec : formulaic.ModelSpec
        The spec of the materialized formula.
    terms : list of SmoothTerm
        The smooth terms collected from `model_spec`.
    drops : dict
        For each term to change, its index in `terms` and the positions of the
        columns to delete among the term's columns.
    feature_names : sequence of str
        The column names of the materialized formula.

    The deleted columns are recorded in the transform state of their smooths,
    so that materializing the spec on new data omits them as well.
    """
    transform_state = dict(model_spec.transform_state)
    dropped_names: set[str] = set()
    for i, positions in drops.items():
        term = terms[i]
        expr = term.expression
        outer = dict(transform_state[expr])
        state = dict(outer[SMOOTH_STATE_KEY])
        keys = set(state.get("dropped", ()))
        keys.update(term.column_keys[k] for k in positions)
        state["dropped"] = sorted(keys)
        outer[SMOOTH_STATE_KEY] = state
        transform_state[expr] = outer
        dropped_names.update(feature_names[term.columns[k]] for k in positions)
    structure = [
        type(entry)(
            entry.term,
            entry.scoped_terms,
            [name for name in entry.columns if name not in dropped_names],
        )
        for entry in model_spec.structure
    ]
    return model_spec.update(structure=structure, transform_state=transform_state)


# Public helper


@dataclass(frozen=True)
class _SplineBasis:
    """A spline basis with fixed knots and constraint, callable on new data."""

    marginal: dict
    Z: Optional[np.ndarray]

    def __call__(self, x) -> np.ndarray:
        X = _marginal_basis(self.marginal, _to_numpy(x))
        return X if self.Z is None else X @ self.Z


def basis_and_penalty(
    x,
    bs: str = "ps",
    k: Optional[int] = None,
    m: Optional[Union[int, Sequence[int]]] = None,
    constraint: bool = True,
    scale_penalty: bool = True,
) -> tuple[Callable[[Any], np.ndarray], np.ndarray]:
    """Construct a spline basis and its penalty matrix from training data.

    This is what `s()` does inside a formula. It is useful with the array
    interface of [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor]:
    evaluate the basis to get the features and pass the penalty (times a
    smoothing parameter) as `P2`.

    Parameters
    ----------
    x : array-like
        The training values of the covariate. They determine the knots, the
        constraint and the scale of the penalty.
    bs : str
        `"ps"` (P-splines), `"cr"` (cubic regression splines) or `"cc"`
        (cyclic cubic regression splines).
    k : int, optional
        Basis dimension before the constraint (default 10).
    m : int or tuple of int, optional
        For `bs="ps"`: B-spline degree minus one and difference order.
    constraint : bool
        Absorb the constraint that the smooth sums to zero over the training
        data (one fewer column).
    scale_penalty : bool
        Scale the penalty as mgcv does, so that smoothing parameters are
        comparable to mgcv's.

    Returns
    -------
    basis : callable
        `basis(x)` returns the features for the values `x`, an array with one
        row per value and k' columns. The knots and the constraint are those of
        the training data, so use the same `basis` for fitting and for
        predicting on new data. It can be pickled along with the model.
    penalty : numpy.ndarray
        The penalty matrix (k', k').

    Examples
    --------
    The basis and penalty can be used to fit a penalized spline with
    [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor], for example
    to combine it with L1 penalties on other features. glum divides the deviance
    by the sum of the weights, so a smoothing parameter `sp` on mgcv's scale
    corresponds to `P2 = sp * S / n` with `alpha=1` (and `l1_ratio=0`). Pass
    `penalized=True` to
    [`covariance_matrix`][glum.GeneralizedLinearRegressor.covariance_matrix] to
    get standard errors that account for the penalty.

    >>> import numpy as np
    >>> from glum import GeneralizedLinearRegressor, basis_and_penalty
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 1, 500)
    >>> y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 500)
    >>> basis, S = basis_and_penalty(x, bs="ps", k=10)
    >>> X = basis(x)
    >>> X.shape, S.shape
    ((500, 9), (9, 9))
    >>> sp = 1.0
    >>> model = GeneralizedLinearRegressor(alpha=1, P2=sp * S / len(x)).fit(X, y)
    >>> covariance = model.covariance_matrix(X, y, penalized=True)
    >>> covariance.shape
    (10, 10)

    Use the same basis to predict on new data:

    >>> model.predict(basis([0.25, 0.75])).shape
    (2,)
    """
    x = _to_numpy(x)
    marginal = _make_marginal(x, bs, _default_k(bs, k, tensor=False), m)
    S = _marginal_penalty(marginal)
    Z = None
    if constraint or scale_penalty:
        X = _marginal_basis(marginal, x)
        if scale_penalty:
            S = S / _penalty_scale(X, S)
        if constraint:
            Z = _sum_to_zero(X)
            S = Z.T @ S @ Z
    return _SplineBasis(marginal, Z), (S + S.T) / 2
