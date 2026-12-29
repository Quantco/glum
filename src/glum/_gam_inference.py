"""Approximate significance tests for the smooth terms of a GAM.

Two tests are implemented, both at fixed smoothing parameters:

- For smooths with an unpenalized null space, the Wald-type test of Wood (2013a)
  on the term's fitted values. It uses a pseudo-inverse of their covariance
  matrix whose rank is the term's effective degrees of freedom, which may be
  fractional.
- For fully penalized smooths (random effects and smooths with `select=True`),
  the test of Wood (2013b). It compares a Wald statistic based on the Bayesian
  covariance matrix with its distribution under the frequentist sampling
  model.

Both statistics are referred to weighted sums of chi-squared variables, whose
tail probabilities are computed with Imhof's (1961) inversion formula.

References
----------
- Wood, S. N. (2013a). On p-values for smooth components of an extended
  generalized additive model. Biometrika 100(1), 221-228.
- Wood, S. N. (2013b). A simple test for random effects in regression models.
  Biometrika 100(4), 1005-1010.
- Imhof, J. P. (1961). Computing the distribution of quadratic forms in normal
  variables. Biometrika 48(3/4), 419-426.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
from scipy import linalg, optimize, stats

_EPS = np.finfo(float).eps
# Relative size below which a weight of the reference distribution of the
# random effect test counts as zero (and does not add to its degrees of
# freedom).
_ZERO_WEIGHT_TOL = 1e-9
# Gauss-Legendre rule used on each segment of the Imhof integral, and the
# number of segments evaluated at once.
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(12)
_SEGMENTS_PER_BATCH = 4096
_MAX_SEGMENTS = 200_000


@dataclass
class SmoothTestResult:
    statistic: float
    p_value: float
    ref_df: float


# The result for a smooth about which the data carry no information.
_NO_TEST = SmoothTestResult(statistic=np.nan, p_value=np.nan, ref_df=0.0)


class PenaltyBlock(NamedTuple):
    """The coefficients of one smooth term and its total penalty."""

    columns: np.ndarray
    penalty: np.ndarray
    is_random: bool


def chi2_mixture_sf(q: float, weights, dfs=None) -> float:
    """Return `P(sum_i weights[i] * X_i > q)` for independent `X_i ~ chi2(dfs[i])`.

    The weights may be negative, and the degrees of freedom need not be
    integers.
    """
    weights = np.asarray(weights, dtype=float)
    dfs = np.ones_like(weights) if dfs is None else np.asarray(dfs, dtype=float)
    nonzero = weights != 0
    weights, dfs = weights[nonzero], dfs[nonzero]
    if len(weights) == 0:
        return float(q < 0)
    if np.all(weights > 0):
        if q <= 0:
            return 1.0
        if len(weights) == 1:
            return float(stats.chi2.sf(q / weights[0], dfs[0]))
    return _imhof_sf(q, weights, dfs)


def _imhof_sf(q: float, weights: np.ndarray, dfs: np.ndarray, tol=1e-9) -> float:
    # Imhof (1961): P(Q > q) = 1/2 + (1/pi) int_0^inf sin(theta(u)) / (u rho(u)) du
    # with theta(u) = sum_i dfs_i atan(w_i u) / 2 - q u / 2 and
    # rho(u) = prod_i (1 + w_i^2 u^2)^(dfs_i / 4).
    def phase_and_log_modulus(u):
        wu = np.multiply.outer(u, weights)
        theta = 0.5 * (np.arctan(wu) @ dfs) - 0.5 * q * u
        return theta, 0.25 * (np.log1p(wu**2) @ dfs)

    # Truncate where the integrand's envelope 1 / (u rho(u)) integrates to less
    # than tol beyond the cut (a bound from Imhof's paper).
    half_df = 0.5 * float(np.sum(dfs))
    cut = 1.0 / np.max(np.abs(weights))
    while np.log(np.pi * half_df * cut) + phase_and_log_modulus(cut)[1] < -np.log(tol):
        cut *= 2

    # theta changes by at most `speed` per unit of u, so segments of length
    # pi / speed contain at most half an oscillation of the integrand. Extra,
    # geometrically spaced breakpoints resolve the region near zero.
    speed = 0.5 * (abs(q) + float(np.abs(weights) @ dfs))
    n_segments = max(int(np.ceil(cut * speed / np.pi)), 64)
    if n_segments > _MAX_SEGMENTS:
        # With few degrees of freedom, the integrand decays slowly and
        # oscillates too often to resolve, in particular for a large q.
        if q > 0 and np.all(weights > 0):
            return _contour_sf(q, weights, dfs)
        n_segments = _MAX_SEGMENTS
    breaks = np.union1d(
        np.linspace(0.0, cut, n_segments + 1), np.geomspace(cut * 1e-9, cut, 64)
    )
    integral = 0.0
    for start in range(0, len(breaks) - 1, _SEGMENTS_PER_BATCH):
        left = breaks[start : start + _SEGMENTS_PER_BATCH]
        right = breaks[start + 1 : start + _SEGMENTS_PER_BATCH + 1]
        left = left[: len(right)]
        center, half_width = (left + right) / 2, (right - left) / 2
        u = center[:, None] + half_width[:, None] * _GAUSS_NODES
        theta, log_modulus = phase_and_log_modulus(u)
        integrand = np.sin(theta) / (u * np.exp(log_modulus))
        integral += float(half_width @ (integrand @ _GAUSS_WEIGHTS))
    return float(np.clip(0.5 + integral / np.pi, 0.0, 1.0))


def _contour_sf(q: float, weights: np.ndarray, dfs: np.ndarray) -> float:
    # P(Q > q) for q > 0 and positive weights, by inverting the Laplace transform
    # P(Q > q) = 1 / (2 pi i) int exp(K(s) - s q) / s ds, with the cumulant
    # generating function K(s) = -sum_i dfs_i log(1 - 2 w_i s) / 2. The path
    # crosses the real axis between the pole at 0 and the first singularity of K
    # at 1 / (2 max w), at the minimum of the integrand (its saddle point), and
    # then bends around the singularities to the right, where exp(-s q) decays.
    # The integrand does not oscillate near the saddle point, so this has a small
    # relative error also for tiny probabilities.
    upper = 0.5 / np.max(weights)
    if stats.chi2.sf(2 * q * upper, np.sum(dfs)) == 0:
        # An upper bound on the probability: all weights at their maximum.
        return 0.0

    def slope(s):
        return np.sum(dfs * weights / (1 - 2 * weights * s)) - q - 1 / s

    saddle = optimize.brentq(slope, upper * 1e-12, upper * (1 - 1e-12), xtol=1e-300)
    curvature = (
        np.sum(2 * dfs * weights**2 / (1 - 2 * weights * saddle) ** 2) + 1 / saddle**2
    )
    width = 1 / np.sqrt(curvature)

    # The upper half of the path, s = saddle + width (i t + t^2 / 2) with
    # t = sinh(v); the lower half is its mirror image. The trapezoidal rule
    # converges exponentially fast. Stop where exp(-s q) is negligible.
    v = np.arange(0.0, np.arcsinh(np.sqrt(100 / (width * q))) + 0.02, 0.02)
    t = np.sinh(v)
    s = saddle + width * (1j * t + t**2 / 2)
    ds = width * (1j + t) * np.cosh(v)
    log_integrand = -0.5 * (np.log(1 - 2 * np.multiply.outer(s, weights)) @ dfs) - s * q
    values = (np.exp(log_integrand) / s * ds).imag
    values[0] /= 2
    return float(np.clip(np.sum(values) * 0.02 / np.pi, 0.0, 1.0))


def _tail_probability(
    statistic: float, weights: np.ndarray, residual_df: Optional[float]
) -> float:
    # P(sum_i weights_i chi2_1 > statistic), or, if the scale is estimated with
    # residual_df degrees of freedom, the same with the statistic divided by an
    # independent chi2(residual_df) / residual_df variable.
    if residual_df is None:
        return chi2_mixture_sf(statistic, weights)
    residual_df = max(residual_df, 1.0)
    return chi2_mixture_sf(
        0.0,
        np.append(weights, -statistic / residual_df),
        np.append(np.ones(len(weights)), residual_df),
    )


def _upper_root(gram: np.ndarray) -> np.ndarray:
    # An upper triangular R with R'R = gram, or a square root from the
    # eigendecomposition if gram is singular.
    try:
        return linalg.cholesky(gram, lower=False)
    except linalg.LinAlgError:
        values, vectors = np.linalg.eigh(gram)
        return np.sqrt(np.clip(values, 0, None))[:, None] * vectors.T


def smooth_test(
    coef: np.ndarray,
    gram: np.ndarray,
    V: np.ndarray,
    rank: float,
    residual_df: Optional[float],
) -> SmoothTestResult:
    """Test that a smooth with an unpenalized null space is zero (Wood, 2013a).

    Parameters
    ----------
    coef : the smooth's coefficients.
    gram : the smooth's block of the Fisher information `X' W X`.
    V : the Bayesian covariance matrix of the smooth's coefficients.
    rank : the rank of the test, usually the smooth's effective degrees of
        freedom (the variant `2 tr(A) - tr(AA)`).
    residual_df : the residual degrees of freedom if the scale is estimated,
        otherwise `None`.
    """
    # The test concerns the fitted values f = X b of the smooth. With
    # R'R = X' W X, the weighted norm of f equals the norm of z = R b, so we
    # work with z and its covariance R V R'.
    R = _upper_root(gram)
    z = R @ coef
    variances, axes = np.linalg.eigh(R @ V @ R.T)
    variances, axes = variances[::-1], axes[:, ::-1]
    # Fix the arbitrary signs of the eigenvectors, which enter the statistic
    # for a fractional rank.
    axes = axes * np.where(axes[0] < 0, -1.0, 1.0)

    if variances[0] <= 0:
        return _NO_TEST
    n_axes = int(np.sum(variances > variances[0] * len(variances) * _EPS))
    ref_df = min(rank, n_axes)
    # z in the coordinates of the principal axes, scaled to unit variance.
    u = (axes[:, :n_axes].T @ z) / np.sqrt(variances[:n_axes])

    # A rank below one would discard the whole signal; use one instead.
    whole = max(int(np.floor(ref_df)), 1)
    fraction = max(ref_df - whole, 0.0)
    if fraction == 0:
        statistic = float(np.sum(u[:whole] ** 2))
        if residual_df is None:
            p_value = stats.chi2.sf(statistic, whole)
        else:
            p_value = stats.f.sf(statistic / whole, whole, residual_df)
        return SmoothTestResult(statistic, float(p_value), float(ref_df))

    # For a fractional rank whole + fraction, the last full axis and the next
    # one enter through the quadratic form of
    # B = [[1, c], [c, fraction]] with c = sqrt(fraction (1 - fraction) / 2).
    # The statistic then has expectation ref_df under the null hypothesis, and
    # its distribution is a mixture of chi-squared variables whose last two
    # weights are the eigenvalues of B. The sign of c is arbitrary, so we
    # average the p-values of both signs.
    head = float(np.sum(u[: whole - 1] ** 2))
    pair = u[whole - 1 : whole + 1]
    c = np.sqrt(fraction * (1 - fraction) / 2)
    B = np.array([[1.0, c], [c, fraction]])
    weights = np.concatenate([np.ones(whole - 1), np.linalg.eigvalsh(B)[::-1]])
    statistics = [head + pair @ (B * [[1, sign], [sign, 1]]) @ pair for sign in (1, -1)]
    p_value = np.mean([_tail_probability(t, weights, residual_df) for t in statistics])
    return SmoothTestResult(float(statistics[0]), float(min(p_value, 1.0)), ref_df)


def _block_pinv(penalty: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((penalty + penalty.T) / 2)
    keep = values > values.max() * len(values) * _EPS
    return (vectors[:, keep] / values[keep]) @ vectors[:, keep].T


def random_effect_test(
    index: int,
    coef: np.ndarray,
    fisher: np.ndarray,
    Vp: np.ndarray,
    scale: float,
    blocks: list[PenaltyBlock],
    residual_df: Optional[float],
) -> SmoothTestResult:
    """Test that a fully penalized smooth is zero (Wood, 2013b).

    Parameters
    ----------
    index : position of the tested smooth in `blocks`.
    coef : all coefficients (intercept first).
    fisher : the Fisher information `X' W X` (without the dispersion).
    Vp : the Bayesian covariance matrix.
    scale : the dispersion.
    blocks : the coefficient indices and total penalty (smoothing parameters
        included) of each smooth, and whether it is a random effect.
    residual_df : the residual degrees of freedom if the scale is estimated,
        otherwise `None`.
    """
    p = len(coef)
    tested = blocks[index].columns
    is_integrated = [b.is_random and i != index for i, b in enumerate(blocks)]
    others = [b for b, integrated in zip(blocks, is_integrated) if integrated]

    # The other random effects are treated as random: their contribution
    # F_{.o} S_o^- F_{o.} (with S_o^- the inverse of their penalty, which is
    # their prior precision) is added to the information.
    extra = np.zeros((p, p))
    is_other = np.zeros(p, dtype=bool)
    for block in others:
        cross = fisher[:, block.columns]
        extra += cross @ _block_pinv(block.penalty) @ cross.T
        is_other[block.columns] = True
    rest = np.flatnonzero(~is_other)

    # Precision of the remaining coefficients, with the smooth penalties.
    precision = fisher + extra
    for block, integrated in zip(blocks, is_integrated):
        if not integrated:
            precision[np.ix_(block.columns, block.columns)] += block.penalty
    precision = precision[np.ix_(rest, rest)]
    position = np.searchsorted(rest, tested)
    C = linalg.cho_solve(linalg.cho_factor(precision), np.eye(len(rest)))
    C = C[np.ix_(position, position)]

    b = coef[tested]
    statistic = float(b @ linalg.solve(C, b, assume_a="pos")) / scale

    # Under the sampling model, b has the covariance Vp G Vp / scale, with G the
    # information including the other random effects. The statistic is then a
    # mixture of chi-squared variables, weighted by the eigenvalues of
    # C^{-1} Cov(b) / scale.
    G = fisher + extra
    Ve = (Vp @ G @ Vp / scale)[np.ix_(tested, tested)]
    weights = linalg.eigh((Ve + Ve.T) / (2 * scale), C, eigvals_only=True)
    weights = np.clip(weights, 0, None)
    if not np.any(weights > 0):
        return _NO_TEST
    ref_df = int(np.sum(weights > weights.max() * _ZERO_WEIGHT_TOL))
    p_value = _tail_probability(statistic, weights, residual_df)
    return SmoothTestResult(statistic, p_value, float(ref_df))
