"""Figures for the generalized additive models tutorial."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": "#191919",
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "font.size": 10,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def _grid(reference: dict, variable: str, values) -> pd.DataFrame:
    # Data that varies one covariate and holds the others at reference values.
    grid = pd.DataFrame(reference, index=range(len(values)))
    grid[variable] = values
    return grid


def _centered(truth, values, data_values):
    # Smooths sum to zero over the data, so center the true curve the same way.
    return truth(values) - truth(data_values).mean()


def plot_smooth_effects(model, df, reference, panels):
    """Plot smooths with 95% bands and the true curves.

    `panels` is a list of (variable, grid values, true function, axis label).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 3.6), sharey=True)
    for ax, (variable, values, truth, label) in zip(axes, panels):
        effect = model.partial_effect(
            _grid(reference, variable, values), f"s({variable})"
        )
        ax.fill_between(
            values,
            effect["fit"] - 1.96 * effect["se"],
            effect["fit"] + 1.96 * effect["se"],
            color=BLUE,
            alpha=0.2,
            linewidth=0,
            label="95% band",
        )
        ax.plot(values, effect["fit"], color=BLUE, label="Estimate")
        ax.plot(
            values,
            _centered(truth, values, df[variable]),
            color=GRAY,
            linestyle="--",
            linewidth=1.5,
            label="Truth (centered)",
        )
        ax.set_title(f"s({variable})", loc="left")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Effect on the log claim rate")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    plt.show()


def plot_random_effects(model, df, reference, variable, true_effects):
    """Plot the estimated random effects with 95% intervals and the truth."""
    levels = list(true_effects)
    grid = pd.DataFrame(reference, index=range(len(levels)))
    grid[variable] = levels
    effects = model.partial_effect(grid, f"s({variable})").set_axis(levels)
    # The intercept absorbs the mean of the true effects.
    effects["truth"] = pd.Series(true_effects) - np.mean(list(true_effects.values()))
    counts = df[variable].value_counts()
    effects = effects.sort_values("fit")
    position = np.arange(len(effects))

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.errorbar(
        effects["fit"],
        position,
        xerr=1.96 * effects["se"],
        fmt="o",
        color=BLUE,
        elinewidth=2,
        markersize=7,
        label="Estimate with 95% interval",
    )
    ax.scatter(
        effects["truth"],
        position,
        marker="D",
        s=40,
        facecolors="white",
        edgecolors=GRAY,
        linewidths=1.5,
        zorder=3,
        label="Truth (centered)",
    )
    ax.set_yticks(position, [f"{level} ({counts[level]:,})" for level in effects.index])
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.set_xlabel(f"{variable.capitalize()} effect on the log claim rate")
    ax.set_ylabel(f"{variable.capitalize()} (number of policies)")
    ax.set_title(f"s({variable}, bs='re')", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_surface(model, df, reference, term, x, y, truth):
    """Plot a two-dimensional smooth next to the true surface.

    `x` and `y` are (variable, grid values, axis label) for the two axes.
    """
    (x_name, x_values, x_label), (y_name, y_values, y_label) = x, y
    xx, yy = np.meshgrid(x_values, y_values)
    grid = pd.DataFrame(reference, index=range(xx.size))
    grid[x_name] = xx.ravel()
    grid[y_name] = yy.ravel()
    estimate = model.partial_effect(grid, term)["fit"].to_numpy().reshape(xx.shape)
    true = truth(**{x_name: xx, y_name: yy})
    true = true - truth(**{x_name: df[x_name], y_name: df[y_name]}).mean()
    # A symmetric color scale in steps of 0.05, so that white means no effect.
    limit = np.ceil(np.abs(np.concatenate([estimate.ravel(), true.ravel()])).max() * 20)
    levels = np.arange(-limit, limit + 1) / 20

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, values, title in [
        (axes[0], estimate, f"Estimate: {term}"),
        (axes[1], true, "Truth (centered)"),
    ]:
        filled = ax.contourf(xx, yy, values, levels=levels, cmap="RdBu_r")
        ax.contour(xx, yy, values, levels=levels, colors="white", linewidths=0.4)
        ax.set_title(title, loc="left")
        ax.set_xlabel(x_label)
        ax.grid(False)
        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(y_values))))
    axes[0].set_ylabel(y_label)
    fig.colorbar(filled, ax=axes, label="Effect on the log claim rate", shrink=0.85)
    plt.show()


def plot_reml_profile(sp_grid, scores, contrasts, df, reference, truth):
    """Plot the REML criterion over smoothing parameters of s(age) and the fits.

    `contrasts` is a list of (name, smoothing parameter, fitted model).
    """
    colors = {"Too wiggly": ORANGE, "REML": BLUE, "Too smooth": AQUA}
    # Label placement next to each point: offset in points and alignment.
    offsets = {
        "Too wiggly": ((10, 0), "left"),
        "REML": ((0, 12), "center"),
        "Too smooth": ((0, 12), "center"),
    }
    relative = np.asarray(scores) - np.min(scores)
    ages = np.linspace(18, 85, 200)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    left.plot(sp_grid, relative, color=GRAY, linewidth=1.5)
    for name, sp, fit in contrasts:
        score = fit.reml_score_ - np.min(scores)
        left.scatter(
            sp,
            score,
            color=colors[name],
            s=60,
            zorder=3,
            edgecolors="white",
            linewidths=1.5,
        )
        offset, ha = offsets[name]
        left.annotate(
            f"{name}\nedf {fit.smooth_table().loc['s(age)', 'edf']:.1f}",
            (sp, score),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            va="center" if ha == "left" else "bottom",
            color="#191919",
            fontsize=9,
        )
    left.set_xscale("log")
    left.set_ylim(-3, relative.max() * 1.15)
    left.set_xlim(0.3, 3e9)
    left.set_xlabel("Smoothing parameter of s(age)")
    left.set_ylabel("REML criterion (relative to minimum)")
    left.set_title("REML criterion", loc="left")

    grid = _grid(reference, "age", ages)
    for name, _, fit in contrasts:
        right.plot(
            ages,
            fit.partial_effect(grid, "s(age)")["fit"],
            color=colors[name],
            label=name,
        )
    right.plot(
        ages,
        _centered(truth, ages, df["age"]),
        color=GRAY,
        linestyle="--",
        linewidth=1.5,
        label="Truth (centered)",
    )
    right.set_xlabel("Driver age")
    right.set_ylabel("Effect on the log claim rate")
    right.set_title("Fitted s(age)", loc="left")
    right.legend(loc="upper right")
    fig.tight_layout()
    plt.show()
