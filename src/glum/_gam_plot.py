"""Plots of the smooth terms of a GAM."""

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import narwhals.stable.v2 as nw
import numpy as np
from scipy import stats

from ._smooth import SmoothTerm, _observed_levels

_Z = stats.norm.ppf(0.975)


def plot_partial_effect(
    model,
    X,
    terms: Sequence[SmoothTerm],
    *,
    data_variables: set[str],
    ax,
    n_grid: int,
    context: Optional[Mapping[str, Any]],
):
    """Plot smooth terms that share a formula expression.

    `data_variables` are the columns of `X` that the expression uses.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError as e:
        raise ImportError("Plotting smooth terms needs matplotlib.") from e

    term = terms[0]
    data = nw.from_native(X, eager_only=True)
    covariates = sorted(data_variables - {term.by})
    n_expected = 2 if term.bs == "te" else 1
    if len(covariates) != n_expected or len(term.variables) != n_expected:
        raise ValueError(
            f"Cannot plot {term.label}. Only smooths of one covariate and tensor "
            "products of two covariates are supported, each a function of a single "
            "column. Use partial_effect instead."
        )
    if term.by is not None and term.by not in data_variables:
        raise ValueError(
            f"Cannot plot {term.label}, because its by variable is not a column. Use "
            "partial_effect instead."
        )

    def evaluate(values: dict[str, Any], by_level=None):
        n = len(next(iter(values.values())))
        if term.by is not None:
            # A numeric by variable multiplies the smooth, so show it at one.
            values[term.by] = [1.0 if by_level is None else by_level] * n
        grid = nw.from_dict(values, backend=data.implementation).to_native()
        # Several terms can share a label, but not an expression. The grid has a
        # single level of a factor by variable, so the other levels add zero.
        return model.partial_effect(grid, term.expression, context=context)

    if ax is None:
        ax = plt.gca()

    if term.bs == "re":
        levels = _observed_levels(data[covariates[0]])
        effect = evaluate({covariates[0]: levels})
        effect = effect.set_axis([str(level) for level in levels]).sort_values("fit")
        position = np.arange(len(effect))
        ax.errorbar(effect["fit"], position, xerr=_Z * effect["se"], fmt="o")
        ax.axvline(0.0, color="gray", linewidth=0.8)
        ax.set_yticks(position, list(effect.index))
        ax.set_xlabel(term.label)
        ax.set_ylabel(covariates[0])
        return ax

    def grid_values(variable: str, n: int) -> np.ndarray:
        x = data[variable].to_numpy()
        return np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), n)

    if term.bs == "te":
        # Keep the order of the covariates in the formula for simple names.
        if set(term.variables) == set(covariates):
            covariates = list(term.variables)
        x, y = (grid_values(variable, min(n_grid, 100)) for variable in covariates)
        xx, yy = np.meshgrid(x, y)
        effect = evaluate({covariates[0]: xx.ravel(), covariates[1]: yy.ravel()})
        z = effect["fit"].to_numpy().reshape(xx.shape)
        # Symmetric limits, so that the neutral color means no effect.
        limit = max(float(np.max(np.abs(z))), 1e-12)
        ticks = MaxNLocator(20, symmetric=True).tick_values(-limit, limit)
        filled = ax.contourf(xx, yy, z, levels=ticks, cmap="RdBu_r")
        ax.figure.colorbar(filled, ax=ax, label=term.label)
        ax.set_xlabel(covariates[0])
        ax.set_ylabel(covariates[1])
        return ax

    x = grid_values(covariates[0], n_grid)
    for t in terms:
        effect = evaluate({covariates[0]: x}, t.by_level)
        fit, width = effect["fit"].to_numpy(), _Z * effect["se"].to_numpy()
        (line,) = ax.plot(x, fit, label=None if len(terms) == 1 else str(t.by_level))
        ax.fill_between(
            x, fit - width, fit + width, color=line.get_color(), alpha=0.2, linewidth=0
        )
    if len(terms) > 1:
        ax.legend(title=term.by)
    ax.set_xlabel(covariates[0])
    ax.set_ylabel(term.label if len(terms) == 1 else term.expression)
    return ax
