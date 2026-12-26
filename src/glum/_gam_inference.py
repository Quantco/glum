"""Approximate significance tests for smooth terms, following mgcv's summary.gam.

Smooths with an unpenalized null space use the test of Wood (2013a), based on
a rank-truncated pseudo-inverse of the term's covariance matrix with a
fractional rank given by its effective degrees of freedom. Fully penalized
smooths (random effects, smooths with `select=True`) use the test of Wood
(2013b). Both refer the statistic to a weighted sum of chi-squared variables,
whose distribution is computed by Imhof's (1961) method (mgcv uses Davies'
algorithm, which computes the same probabilities).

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
from typing import Optional

import numpy as np
from scipy import linalg, stats
from scipy.linalg import lapack

_EPS = np.finfo(float).eps


@dataclass
class SmoothTestResult:
    statistic: float
    p_value: float
    ref_df: float


def chi2_mixture_sf(q: float, weights, dfs=None) -> float:
    """`P(sum_i weights_i * chi2(dfs_i) > q)` by Imhof's method.

    Weights may be negative.
    """
    weights = np.asarray(weights, dtype=float)
    dfs = np.ones_like(weights) if dfs is None else np.asarray(dfs, dtype=float)
    keep = weights != 0
    weights, dfs = weights[keep], dfs[keep]
    if len(weights) == 0:
        return float(q < 0)
    if np.all(weights > 0) and q <= 0:
        return 1.0
    if len(weights) == 1 and weights[0] > 0:
        return float(stats.chi2.sf(q / weights[0], dfs[0]))

    return _imhof_sf(q, weights, dfs)


def _imhof_sf(q: float, weights: np.ndarray, dfs: np.ndarray, tol=1e-9) -> float:
    # P(Q > q) = 1/2 + 1/pi int_0^inf sin(theta(u)) / (u rho(u)) du, with a
    # composite Gauss-Legendre rule on [0, upper], where upper bounds the
    # tail by tol.
    total_df = float(np.sum(dfs))

    def log_rho(u):
        return 0.25 * np.sum(dfs * np.log1p(np.multiply.outer(u, weights) ** 2), -1)

    upper = 1.0 / np.max(np.abs(weights))
    while np.log(np.pi * total_df / 2 * upper) + log_rho(upper) < -np.log(tol):
        upper *= 2
    # theta'(u) is bounded by this, so segments of length pi / frequency hold
    # at most half an oscillation.
    frequency = 0.5 * (abs(q) + np.sum(dfs * np.abs(weights)))
    n_segments = int(np.clip(np.ceil(upper * frequency / np.pi), 64, 200_000))
    edges = np.union1d(
        np.linspace(0.0, upper, n_segments + 1),
        np.geomspace(upper * 1e-9, upper, 64),
    )
    nodes, node_weights = np.polynomial.legendre.leggauss(12)
    value = 0.0
    for start in range(0, len(edges) - 1, 4096):
        lo = edges[start : start + 4096]
        hi = edges[start + 1 : start + 4097]
        lo = lo[: len(hi)]
        half = (hi - lo) / 2
        u = (lo + hi)[:, None] / 2 + half[:, None] * nodes[None, :]
        wu = np.multiply.outer(u, weights)
        theta = 0.5 * np.sum(dfs * np.arctan(wu), -1) - 0.5 * q * u
        rho = np.exp(0.25 * np.sum(dfs * np.log1p(wu**2), -1))
        f = np.sin(theta) / (u * rho)
        value += float(np.sum(half * (f @ node_weights)))
    return float(np.clip(0.5 + value / np.pi, 0.0, 1.0))


def _root(gram: np.ndarray) -> np.ndarray:
    # A matrix R with R'R = gram.
    try:
        return linalg.cholesky(gram, lower=False)
    except linalg.LinAlgError:
        values, vectors = np.linalg.eigh(gram)
        return np.sqrt(np.clip(values, 0, None))[:, None] * vectors.T


def _mroot(S: np.ndarray) -> np.ndarray:
    # A matrix B with B B' = S for a positive semi-definite S, by pivoted
    # Cholesky with a zero tolerance, as mgcv's mroot.
    S = np.array((S + S.T) / 2, dtype=float, order="F")
    c, piv, rank, _ = lapack.dpstrf(S, lower=0, tol=0.0)
    L = np.triu(c)[:rank]
    order = np.argsort(piv - 1)
    return L[:, order].T


def smooth_test(
    coef: np.ndarray,
    gram: np.ndarray,
    V: np.ndarray,
    rank: float,
    residual_df: Optional[float],
) -> SmoothTestResult:
    """Wood's (2013a) test for one smooth (mgcv's `testStat` with `type=0`).

    Parameters
    ----------
    coef : the smooth's coefficients.
    gram : the smooth's block of the Fisher information `X' W X` (mgcv uses
        the R factor of the weighted design matrix).
    V : the Bayesian covariance matrix of the smooth's coefficients.
    rank : the effective degrees of freedom used as the rank (`edf1`).
    residual_df : the residual degrees of freedom if the scale is estimated,
        otherwise `None`.
    """
    R = _root(gram)
    Vr = R @ V @ R.T
    values, vectors = np.linalg.eigh((Vr + Vr.T) / 2)
    values, vectors = values[::-1], vectors[:, ::-1]
    signs = np.sign(vectors[0])
    signs[signs == 0] = 1
    vectors = vectors * signs

    k = max(0, int(np.floor(rank)))
    nu = abs(rank - k)
    k1 = k + 1 if nu > 0 else k
    r_est = int(np.sum(values > values.max() * _EPS**0.9))
    if r_est < k1:
        k1 = k = r_est
        nu = 0.0
        rank = r_est

    vec = vectors[:, :k1].copy()
    if nu > 0 and k > 0:
        if k > 1:
            vec[:, : k - 1] = vec[:, : k - 1] / np.sqrt(values[: k - 1])
        b12 = np.sqrt(max(0.5 * nu * (1 - nu), 0.0))
        ev = np.diag(values[k - 1 : k1] ** -0.5)
        B = ev @ np.array([[1.0, b12], [b12, nu]]) @ ev
        b_values, b_vectors = np.linalg.eigh(B)
        rB = b_vectors @ np.diag(np.sqrt(b_values)) @ b_vectors.T
        vec1 = vec.copy()
        vec1[:, k - 1 : k1] = (rB @ np.diag([-1.0, 1.0]) @ vec[:, k - 1 : k1].T).T
        vec[:, k - 1 : k1] = (rB @ vec[:, k - 1 : k1].T).T
    else:
        if k == 0:
            # mgcv keeps the first eigenvector here (R's 1:0 indexing).
            vec = vectors[:, :1] / np.sqrt(values[0])
        else:
            vec = vec / np.sqrt(values[:k])
        vec1 = vec
        if k == 1:
            rank = 1

    Rp = R @ coef
    d = float(np.sum((vec.T @ Rp) ** 2))
    d1 = float(np.sum((vec1.T @ Rp) ** 2))

    rank1 = rank
    p_value = 2.0
    if nu > 0:
        if k1 == 1:
            rank1 = 1
            weights = np.ones(1)
        else:
            weights = np.ones(k1)
            rp = nu + 1
            weights[k - 1] = (rp + np.sqrt(rp * (2 - rp))) / 2
            weights[k1 - 1] = rp - weights[k - 1]
        if residual_df is None:
            p_value = (chi2_mixture_sf(d, weights) + chi2_mixture_sf(d1, weights)) / 2
        else:
            k0 = max(1, round(residual_df))
            dfs = np.concatenate([np.ones(len(weights)), [k0]])
            p_value = (
                chi2_mixture_sf(0.0, np.concatenate([weights, [-d / k0]]), dfs)
                + chi2_mixture_sf(0.0, np.concatenate([weights, [-d1 / k0]]), dfs)
            ) / 2
    if p_value > 1:
        if residual_df is None:
            p_value = (stats.chi2.sf(d, rank1) + stats.chi2.sf(d1, rank1)) / 2
        else:
            p_value = (
                stats.f.sf(d / rank1, rank1, residual_df)
                + stats.f.sf(d1 / rank1, rank1, residual_df)
            ) / 2
    return SmoothTestResult(d, float(min(1.0, p_value)), float(rank))


def _penalty_pinv_mgcv(S: np.ndarray) -> np.ndarray:
    # Generalized inverse of a random-effect penalty, as in mgcv's recov.
    if S.shape[0] == 1:
        return 1 / S
    if np.max(np.abs(np.diag(np.diag(S)) - S)) == 0:
        d = np.diag(S).copy()
        keep = d > d.max() * _EPS**0.8
        d[keep] = 1 / d[keep]
        d[~keep] = 0
        return np.diag(d)
    values, vectors = np.linalg.eigh((S + S.T) / 2)
    keep = values > values.max() * _EPS**0.8
    inv = np.zeros_like(values)
    inv[keep] = 1 / values[keep]
    return (vectors * inv) @ vectors.T


def random_effect_test(
    index: int,
    coef: np.ndarray,
    fisher: np.ndarray,
    Vp: np.ndarray,
    scale: float,
    blocks: list[tuple[np.ndarray, np.ndarray, bool]],
    residual_df: Optional[float],
) -> SmoothTestResult:
    """Wood's (2013b) test for a fully penalized smooth (mgcv's `reTest`).

    Parameters
    ----------
    index : position of the tested smooth in `blocks`.
    coef : all coefficients (intercept first).
    fisher : the Fisher information `X' W X` (without the dispersion).
    Vp : the Bayesian covariance matrix.
    scale : the dispersion.
    blocks : for each smooth, its coefficient indices, its total penalty
        (smoothing parameters included) and whether it is a random effect.
    residual_df : the residual degrees of freedom if the scale is estimated,
        otherwise `None`.
    """
    p = len(coef)
    other_re = [
        i for i, (_, _, is_random) in enumerate(blocks) if is_random and i != index
    ]
    re_mask = np.zeros(p, dtype=bool)
    for i in other_re:
        re_mask[blocks[i][0]] = True
    keep = ~re_mask

    S1 = np.zeros((p, p))
    S2 = np.zeros((p, p))
    for i, (cols, S, _) in enumerate(blocks):
        target = S2 if i in other_re else S1
        target[np.ix_(cols, cols)] += S
    S1 = S1[np.ix_(keep, keep)]

    # mgcv uses the R factor of the weighted design matrix. Random effects
    # are often collinear with the intercept, so the Fisher information can
    # be singular: use an eigen root that zeroes its null space.
    values, vectors = np.linalg.eigh((fisher + fisher.T) / 2)
    values[values < values.max() * p * _EPS] = 0
    R = np.sqrt(values)[:, None] * vectors.T
    if other_re:
        # L'L = I + R2 S2^- R2', so that L R has the cross products of the
        # model with the other random effects integrated out.
        S2_pinv = _penalty_pinv_mgcv(S2[np.ix_(re_mask, re_mask)])
        values, vectors = np.linalg.eigh((S2_pinv + S2_pinv.T) / 2)
        S2_root = np.sqrt(np.clip(values, 0, None))[:, None] * vectors.T
        Z = S2_root @ R[:, re_mask].T
        L = linalg.cholesky(np.eye(p) + Z.T @ Z, lower=False)
        A = L @ R[:, keep]
        LR = L @ R
        Ve = LR.T @ LR
        Ve = Vp @ Ve @ Vp / scale
    else:
        A = R
        Ve = Vp @ fisher @ Vp / scale
    Ve = (Ve + Ve.T) / 2

    S1_root = _mroot(S1).T if np.any(S1) else np.zeros((0, int(keep.sum())))
    LRB = np.vstack([A, S1_root])
    mapped = np.cumsum(keep) - 1
    cols = blocks[index][0]
    tested = np.zeros(LRB.shape[1], dtype=bool)
    tested[mapped[cols]] = True
    LRB = np.hstack([LRB[:, ~tested], LRB[:, tested]])
    n_tested = int(tested.sum())
    R_full = linalg.qr(LRB, mode="r")[0][: LRB.shape[1]]
    Rm = R_full[-n_tested:, -n_tested:]

    b = coef[cols]
    statistic = float(np.sum((Rm @ b) ** 2) / scale)
    RB = Rm @ _mroot(Ve[np.ix_(cols, cols)])
    ev = np.linalg.eigvalsh(RB.T @ RB / scale)
    ev[ev < 0] = 0
    rank = int(np.sum(ev > ev.max() * _EPS**0.8))
    if residual_df is None:
        p_value = chi2_mixture_sf(statistic, ev)
    else:
        k = max(1, round(residual_df))
        p_value = chi2_mixture_sf(
            0.0,
            np.concatenate([ev, [-statistic / k]]),
            np.concatenate([np.ones(len(ev)), [k]]),
        )
    return SmoothTestResult(statistic, p_value, float(rank))
