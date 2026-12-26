"""Identifiability of GAMs whose terms overlap.

Smooth terms can share part of their function space. A tensor product
`te(x, z)` contains functions of `x` alone, so with `s(x)` in the same model
some combinations of coefficients do not change the fitted values. The same
happens when the level-wise smooths of a factor `by` variable are combined
with the smooth they vary around, or when a parametric term duplicates part of
a smooth (`x + s(x)`).

Such a combination is harmless if a penalty acts on it: the penalty then
determines the coefficients. If it is also unpenalized, the penalized
likelihood is flat along it and the coefficients are not identifiable. For each
such flat direction, we delete one column of a smooth term (that is, fix its
coefficient at zero). The fitted values do not depend on which column is
deleted. We take it from the term with the most covariates, so that main
effects stay intact when they overlap with interactions, and within that term
the column with the largest coefficient in the direction, which keeps the
remaining columns well conditioned.
"""

from collections.abc import Sequence

import numpy as np

from ._smooth import SmoothTerm

# Relative size of an eigenvalue of a penalty below which its eigenvector
# counts as unpenalized.
_NULL_SPACE_TOL = 1e-8
# Relative size of an eigenvalue of the Gram matrix of the unpenalized
# directions below which a direction counts as flat. This is the square of a
# relative singular value of 1e-6.
_FLAT_TOL = 1e-12
# Only terms whose columns carry at least this fraction of the largest
# coefficient of a flat direction are considered for deleting a column.
_PIVOT_TOL = 0.1


def flat_direction_drops(
    terms: Sequence[SmoothTerm],
    gram: np.ndarray,
    unpenalized: np.ndarray,
    offset: int,
) -> dict[int, np.ndarray]:
    """Find the columns of smooth terms to delete so that no direction is flat.

    Parameters
    ----------
    terms : the smooth terms.
    gram : `X' W X` of the design matrix, with the intercept column first if
        `offset` is 1.
    unpenalized : boolean mask over the coefficients (intercept first if
        `offset` is 1) of those without any penalty, such as the intercept and
        unpenalized parametric terms. Smooth terms must not be included.
    offset : 1 if the coefficients start with the intercept, otherwise 0.

    Returns
    -------
    dict
        For each term with columns to delete, its index in `terms` and the
        positions of those columns among the term's columns.
    """
    p = gram.shape[0]
    # Basis of all unpenalized directions: the unpenalized coefficients and the
    # null spaces of the penalties of the smooth terms.
    blocks = [np.eye(p)[:, unpenalized]]
    priority = np.full(p, -1)
    for term in terms:
        cols = term.columns + offset
        priority[cols] = len(term.variables)
        null_space = _penalty_null_space(term)
        block = np.zeros((p, null_space.shape[1]))
        block[cols] = null_space
        blocks.append(block)
    N = np.hstack(blocks)
    if N.shape[1] == 0:
        return {}

    # Flat directions are unpenalized directions d = N u with X d = 0, that is,
    # with u in the null space of N' X' W X N.
    values, vectors = np.linalg.eigh(N.T @ gram @ N)
    directions = N @ vectors[:, values <= _FLAT_TOL * max(values.max(), 0.0)]

    # For each direction, delete the smooth column that carries most of it
    # among the terms with the most covariates that carry a good part of it,
    # and eliminate that coefficient from the remaining directions.
    candidate = priority >= 0
    chosen = []
    for k in range(directions.shape[1]):
        d = directions[:, k]
        size = np.abs(d) * candidate
        if size.max() == 0:
            continue
        eligible = size > _PIVOT_TOL * size.max()
        preferred = eligible & (priority == priority[eligible].max())
        j = int(np.argmax(np.where(preferred, size, 0.0)))
        chosen.append(j)
        candidate[j] = False
        directions[:, k + 1 :] -= np.outer(d / d[j], directions[j, k + 1 :])

    drops: dict[int, np.ndarray] = {}
    for i, term in enumerate(terms):
        positions = np.flatnonzero(np.isin(term.columns + offset, chosen))
        if len(positions):
            drops[i] = positions
    return drops


def _penalty_null_space(term: SmoothTerm) -> np.ndarray:
    # Orthonormal basis of the null space of the sum of the term's penalties.
    total = sum(S / np.abs(S).max() for S in term.penalties)
    values, vectors = np.linalg.eigh((total + total.T) / 2)
    return vectors[:, values <= _NULL_SPACE_TOL * max(values.max(), 0.0)]
