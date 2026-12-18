import warnings
from typing import Any, Optional, Union

import numpy as np
import sklearn
from packaging.version import Version
from scipy import sparse as sps
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LogisticRegression,
    Ridge,
    TweedieRegressor,
)

from glum_benchmarks.util import (
    benchmark_convergence_tolerance,
    runtime,
)

# scikit-learn 1.10 deprecates `C` of `LogisticRegression` in favor of `alpha = 1 / C`.
# It also adds L1 and elastic net penalties to `TweedieRegressor` and the solvers
# "newton-cd" and "newton-cd-gram", which `LogisticRegression` can use as well.
SKLEARN_GE_1_10 = Version(sklearn.__version__).release >= (1, 10)


def _newton_cd_solver(n_samples: int, n_features: int) -> str:
    """Pick the solver that ``solver="auto"`` picks for ``l1_ratio > 0``.

    We spell the rule out because scikit-learn may change what "auto" selects.
    """
    return "newton-cd-gram" if n_samples >= n_features else "newton-cd"


def _build_and_fit(model_class, model_args, fit_args):
    """Build and fit a sklearn regressor."""
    return model_class(**model_args).fit(**fit_args)


def sklearn_bench(
    dat: dict[str, Union[np.ndarray, sps.spmatrix]],
    distribution: str,
    alpha: float,
    l1_ratio: float,
    iterations: int,
    timeout: Optional[float] = None,
    **kwargs,
):
    """
    Benchmark scikit-learn GLM regressors.

    Parameters
    ----------
    dat
    distribution
    alpha
    l1_ratio
    iterations
    kwargs

    Returns
    -------
    Dict of
    """
    result: dict[str, Any] = {}
    n_samples = dat["X"].shape[0]
    model_class = None

    if distribution == "gaussian":
        if l1_ratio == 0.0:
            # Pure L2 (Ridge): sklearn uses sum-of-squared-errors loss while glum
            # uses mean-squared-error loss. To get the same optimal coefficients,
            # we scale alpha by n_samples to compensate for the 1/n factor in glum.
            model_class = Ridge
            model_args = {
                "alpha": alpha * n_samples,
                "fit_intercept": True,
                "tol": benchmark_convergence_tolerance,
                "solver": "auto",
            }
        elif l1_ratio == 1.0:
            # Pure L1
            model_class = Lasso
            model_args = {
                "alpha": alpha,
                "fit_intercept": True,
                "tol": benchmark_convergence_tolerance,
                "precompute": True,
            }
        else:
            model_class = ElasticNet
            model_args = {
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "fit_intercept": True,
                "tol": benchmark_convergence_tolerance,
                "precompute": True,
            }
    elif distribution == "binomial":
        # sklearn uses sum(loss), glum uses mean(loss), so the sklearn penalty is
        # alpha * n_samples, i.e. C = 1 / (alpha * n_samples).
        if SKLEARN_GE_1_10:
            strength_kwargs = {"alpha": alpha * n_samples}
        else:
            strength_kwargs = {"C": 1.0 / (alpha * n_samples) if alpha > 0 else 1e10}

        # Newton-Cholesky is best choice for n_samples >> n_features
        if l1_ratio == 0.0:
            solver = "newton-cholesky"
        elif SKLEARN_GE_1_10:
            solver = _newton_cd_solver(*dat["X"].shape)
        else:
            # For saga to work, we need to scale the features
            solver = "saga"

        model_class = LogisticRegression
        model_args = {
            **strength_kwargs,
            "l1_ratio": l1_ratio,
            "solver": solver,
            "fit_intercept": True,
            "tol": benchmark_convergence_tolerance,
        }
    else:
        if "tweedie" in distribution:
            power = float(distribution.split("-p=")[1])
        elif distribution == "poisson":
            power = 1.0
        elif distribution == "gamma":
            power = 2.0

        # Before 1.10, sklearn's TweedieRegressor only supports L2 regularization
        if l1_ratio > 0 and not SKLEARN_GE_1_10:
            warnings.warn(
                f"sklearn < 1.10 only supports L2 regularization for {distribution}, "
                "skipping."
            )
            return result

        # Use Newton-Cholesky as it is best choice for n_samples >> n_features and
        # one-hot encoded categorical features. With an L1 penalty, use the
        # Newton solver with a coordinate descent inner solver.
        model_class = TweedieRegressor
        model_args = {
            "power": power,
            "alpha": alpha,
            "fit_intercept": True,
            "tol": benchmark_convergence_tolerance,
            "solver": "newton-cholesky",
        }
        if l1_ratio > 0:
            model_args["l1_ratio"] = l1_ratio
            model_args["solver"] = _newton_cd_solver(*dat["X"].shape)

    fit_args = {"X": dat["X"], "y": dat["y"]}

    try:
        result["runtime"], m = runtime(
            _build_and_fit,
            iterations,
            model_class,
            model_args,
            fit_args,
            timeout=timeout,
        )
    except ValueError as e:
        warnings.warn(f"Problem failed with this error: {e}")
        return result

    if distribution == "binomial":
        intercept = m.intercept_[0] if m.intercept_.ndim > 0 else m.intercept_
        coef = m.coef_.ravel()
        n_iter = m.n_iter_[0] if hasattr(m.n_iter_, "__len__") else m.n_iter_
    else:
        intercept = m.intercept_
        coef = m.coef_
        # Ridge has n_iter_=None (closed-form), treat as 0 iterations (direct solve)
        n_iter = getattr(m, "n_iter_", None)
        n_iter = 0 if n_iter is None else n_iter

    result["intercept"] = intercept
    result["coef"] = coef
    result["n_iter"] = n_iter
    # For convergence detection: get max_iter from model
    result["max_iter"] = getattr(m, "max_iter", None)

    return result
