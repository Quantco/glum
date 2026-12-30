"""Generalized additive models: penalized smooth terms with automatic smoothing."""

import copy
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

import formulaic
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import tabmat as tm
from scipy import linalg, optimize, special
from sklearn.utils.validation import check_is_fitted

from ._distribution import (
    BinomialDistribution,
    ExponentialDispersionModel,
    GammaDistribution,
    InverseGaussianDistribution,
    NegativeBinomialDistribution,
    NormalDistribution,
    PoissonDistribution,
    TweedieDistribution,
    get_one_over_variance,
)
from ._formula import (
    _build_monotonic_constraints,
    _resolve_monotonic_constraints_from_model_spec,
    capture_context,
)
from ._gam_identifiability import flat_direction_drops
from ._gam_inference import PenaltyBlock, random_effect_test, smooth_test
from ._glm import (
    GeneralizedLinearRegressor,
    _group_sum,
    get_family,
    keyword_finiteness,
)
from ._linalg import _safe_sandwich_dot
from ._link import IdentityLink, Link, LogitLink, LogLink
from ._smooth import (
    SMOOTH_TRANSFORMS,
    SmoothTerm,
    collect_smooth_terms,
    drop_smooth_columns,
)
from ._typing import ArrayLike
from ._utils import (
    _one_over_var_inf_to_val,
    ignore_tabmat_copy_warning,
    safe_toarray,
    standardize,
    unstandardize,
)
from ._validation import (
    check_array_tabmat_compliant,
    check_bounds,
    check_inequality_constraints,
    check_weights,
)

# Bounds on log smoothing parameters during estimation. Penalties are scaled
# relative to X'X (see `_smooth._penalty_scale`), so exp(15) already shrinks a
# term to its null space for all practical purposes.
_LOG_SP_MAX = 15.0
_LOG_SP_MIN = -25.0
# Largest change of a log smoothing parameter in one EFS step.
_MAX_LOG_STEP = 5.0


def _merge_context(context: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    merged = dict(SMOOTH_TRANSFORMS)
    if context:
        merged.update(context)
    return merged


def _has_known_dispersion(family: ExponentialDispersionModel) -> bool:
    if isinstance(
        family,
        (PoissonDistribution, BinomialDistribution, NegativeBinomialDistribution),
    ):
        return True
    return isinstance(family, TweedieDistribution) and family.power == 1


def _has_log_likelihood(family: ExponentialDispersionModel) -> bool:
    # REML needs the log likelihood, which is not available for all families.
    if isinstance(family, TweedieDistribution):
        return family.power <= 2 or family.power == 3
    return hasattr(family, "log_likelihood")


class GeneralizedAdditiveRegressor(GeneralizedLinearRegressor):
    """Generalized additive model with penalized smooth terms.

    Smooth terms are declared in the formula with `s()` (one covariate) and
    `te()` (tensor products of several covariates). Each smooth has a
    penalty on its wiggliness and a smoothing parameter that is estimated by
    restricted maximum likelihood (REML), using the extended Fellner-Schall
    method of Wood and Fasiolo (2017). Bases, penalties and identifiability
    constraints follow R's mgcv, so that smoothing parameters and fits are
    comparable.

    The objective for fixed smoothing parameters $\\lambda_j$ is the
    penalized deviance

    $$
    D(\\beta) + \\sum_j \\lambda_j \\beta' S_j \\beta + \\alpha \\sum_i s_i
    \\lVert \\beta_{\\text{parametric}} \\rVert^2,
    $$

    where $S_j$ are the smooth penalties and the last term is an optional
    ridge penalty on the parametric (non-smooth) coefficients.

    Parameters
    ----------
    formula : formulaic.FormulaSpec
        A formula with smooth terms, e.g.
        `"y ~ s(age) + s(income, k=20, bs='cr') + te(lat, lon) + C(region)"`.
        Smooth terms:

        - `s(x, k=10, bs="ps", m=None, by=None, sp=None, select=False)`:
          `bs` is `"ps"` (P-splines), `"cr"` (cubic regression splines),
          `"cc"` (cyclic cubic) or `"re"` (random effect of a factor).
          `by` gives one smooth per level of a factor, or a varying
          coefficient for a numeric variable.
        - `te(x, z, ..., k=5, bs="cr", m=None, sp=None, select=False)`:
          tensor product smooth with one smoothing parameter per covariate.

        Terms may overlap, as in `s(x) + s(z) + te(x, z)`, where the tensor
        product also contains functions of `x` or `z` alone. Combinations of
        coefficients that do not change the fitted values and are not
        penalized are then removed by deleting columns of the term with the
        most covariates, so that main effects stay intact. The fitted values
        do not depend on which columns are deleted.

    family, link
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].
        The family needs a log likelihood, which rules out the generalized
        hyperbolic secant distribution and Tweedie distributions with a power
        above 2 other than 3.
    fit_intercept : bool, optional (default=True)
        Whether to fit an intercept. Smooth terms are constrained to sum to
        zero over the training data, so they need an intercept.
    smoothing : {"reml", "fixed"}, optional (default="reml")
        How smoothing parameters are chosen. `"reml"` estimates them (except
        those fixed through `sp`). `"fixed"` uses `sp` for all of them.
    optimizer : {"bfgs", "efs", "perf"}, optional (default="bfgs")
        How the REML criterion is optimized. `"efs"` uses extended
        Fellner-Schall updates only. These are cheap and exact at the optimum
        for the Gaussian family with identity link, but for other families
        they ignore the dependence of the IRLS weights on the smoothing
        parameters. `"bfgs"` starts from the EFS solution and minimizes the
        exact Laplace-approximate REML criterion with L-BFGS-B and analytic
        gradients, which matches mgcv's default `method = "REML"`.
        `"perf"` uses performance iteration (Gu, 1992; Wood, 2017, section
        6.3), which estimates the smoothing parameters of the working linear
        model of each penalized IRLS step. Each step needs a single pass over
        the data, which makes it much faster for large data sets. The result
        is close to, but not exactly, the REML estimate for families other
        than the Gaussian with identity link, as with mgcv's `bam`. It does
        not support bounds or monotonic constraints.
    sp : sequence of float or mapping, optional (default=None)
        Fixed smoothing parameters, either one value per penalty in the order
        of `smooth_terms_` or a mapping from term labels (`"s(x1)"`) to a
        value or a list of values. Values given in the formula (`s(x, sp=1)`)
        take precedence.
    alpha : float, optional (default=0)
        Ridge penalty on the parametric coefficients, on glum's scale (that
        is, relative to the deviance divided by the sum of weights).
    max_outer_iter : int, optional (default=200)
        Maximum number of smoothing parameter updates.
    outer_tol : float, optional (default=1e-6)
        Convergence tolerance on the change of log smoothing parameters and of
        the REML score.
    drop_first : bool, optional (default=True)
        Drop the first level of categorical parametric terms. Parametric terms
        are not penalized, so this is needed with an intercept. Random effects
        (`s(g, bs="re")`) always keep all levels.
    robust : bool, optional (default=False)
        Whether `fit` stores and `covariance_matrix` returns a sandwich (robust)
        estimate instead of the Bayesian posterior covariance.
    gradient_tol : float, optional (default=1e-8)
        Gradient tolerance of the inner (IRLS) solver.
    solver, max_iter, step_size_tol, lower_bounds, upper_bounds
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].
        Only the IRLS solvers are supported.
    monotonic_constraints : dict, optional
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].
        A constraint on a variable applies to its `bs="ps"` smooths, which
        are then monotone. Other smooths of the variable, such as `te()`, are
        not supported.
    expected_information, interaction_separator, categorical_format
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].
    cat_missing_method, cat_missing_name, copy_X, check_input
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].
    force_all_finite, verbose
        As for [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor].

    Attributes
    ----------
    smooth_terms_ : list of SmoothTerm
        The smooth terms with their columns, penalties, estimated smoothing
        parameters (`sp`) and effective degrees of freedom (`edf`).
    sp_ : numpy.ndarray
        All smoothing parameters, in the order of `smooth_terms_`, on mgcv's
        scale.
    edf_ : numpy.ndarray
        Effective degrees of freedom per coefficient (intercept first if
        `fit_intercept`).
    edf_total_ : float
        Total effective degrees of freedom.
    scale_ : float
        Estimated (or known) dispersion.
    reml_score_ : float
        Negative log restricted likelihood (Laplace approximation), as mgcv
        reports for `method = "REML"`.
    covariance_matrix_ : numpy.ndarray
        Bayesian posterior covariance of the coefficients (mgcv's `Vp`), or a
        sandwich estimate if fitted with `robust=True` or `clusters`.
    n_outer_iter_ : int
        Number of smoothing parameter updates.

    References
    ----------
    - Wood, S. N. (2017). Generalized Additive Models: An Introduction with R,
      2nd ed. CRC Press.
    - Wood, S. N. and Fasiolo, M. (2017). A generalized Fellner-Schall method
      for smoothing parameter optimization with application to Tweedie
      location, scale and shape models. Biometrics 73(4).
    - Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with
      B-splines and penalties. Statistical Science 11(2).
    - Wood, S. N. (2011). Fast stable restricted maximum likelihood and
      marginal likelihood estimation of semiparametric generalized linear
      models. Journal of the Royal Statistical Society B 73(1).
    - Fletcher, D. J. (2012). Estimating overdispersion when fitted values are
      very small. Biometrika 99(1).
    """

    def __init__(
        self,
        *,
        formula: Optional[formulaic.FormulaSpec] = None,
        family: Union[str, ExponentialDispersionModel] = "normal",
        link: Union[str, Link] = "auto",
        fit_intercept: bool = True,
        smoothing: str = "reml",
        optimizer: str = "bfgs",
        sp: Optional[Union[Sequence[float], Mapping[str, Any]]] = None,
        alpha: float = 0.0,
        max_outer_iter: int = 200,
        outer_tol: float = 1e-6,
        solver: str = "auto",
        max_iter: int = 100,
        gradient_tol: Optional[float] = 1e-8,
        step_size_tol: Optional[float] = None,
        lower_bounds: Optional[np.ndarray] = None,
        upper_bounds: Optional[np.ndarray] = None,
        monotonic_constraints: Optional[Mapping[str, str]] = None,
        drop_first: bool = True,
        robust: bool = False,
        expected_information: bool = False,
        interaction_separator: str = ":",
        categorical_format: str = "{name}[{category}]",
        cat_missing_method: str = "fail",
        cat_missing_name: str = "(MISSING)",
        copy_X: Optional[bool] = None,
        check_input: bool = True,
        force_all_finite: bool = True,
        verbose: int = 0,
    ):
        self.smoothing = smoothing
        self.optimizer = optimizer
        self.sp = sp
        self.max_outer_iter = max_outer_iter
        self.outer_tol = outer_tol
        super().__init__(
            alpha=alpha,
            family=family,
            link=link,
            fit_intercept=fit_intercept,
            solver=solver,
            max_iter=max_iter,
            gradient_tol=gradient_tol,
            step_size_tol=step_size_tol,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            monotonic_constraints=monotonic_constraints,
            drop_first=drop_first,
            robust=robust,
            expected_information=expected_information,
            formula=formula,
            interaction_separator=interaction_separator,
            categorical_format=categorical_format,
            cat_missing_method=cat_missing_method,
            cat_missing_name=cat_missing_name,
            copy_X=copy_X,
            check_input=check_input,
            force_all_finite=force_all_finite,
            verbose=verbose,
        )

    # Formula handling

    def _convert_from_df(self, df, context: Optional[Mapping[str, Any]] = None):
        return super()._convert_from_df(df, context=_merge_context(context))

    def _validate_hyperparameters(self) -> None:
        if self.formula is None:
            raise ValueError(
                "GeneralizedAdditiveRegressor requires a formula with smooth terms."
            )
        if self.smoothing not in ("reml", "fixed"):
            raise ValueError(
                f"smoothing must be 'reml' or 'fixed'; got {self.smoothing!r}."
            )
        if self.optimizer not in ("bfgs", "efs", "perf"):
            raise ValueError(
                f"optimizer must be 'bfgs', 'efs' or 'perf'; got {self.optimizer!r}."
            )
        if not isinstance(self.max_outer_iter, int) or self.max_outer_iter < 1:
            raise ValueError("max_outer_iter must be a positive integer.")
        if not self.outer_tol > 0:
            raise ValueError("outer_tol must be positive.")
        if not isinstance(self.alpha, (int, float, np.number)) or self.alpha < 0:
            raise ValueError("alpha must be a non-negative number.")
        if self.solver not in ("auto", "irls-ls", "irls-cd", "irls-ls-monotonic"):
            raise ValueError(
                "GeneralizedAdditiveRegressor supports the solvers 'auto', 'irls-ls', "
                f"'irls-cd' and 'irls-ls-monotonic'; got {self.solver!r}."
            )
        super()._validate_hyperparameters()
        if not _has_log_likelihood(get_family(self.family)):
            raise ValueError(
                "GeneralizedAdditiveRegressor needs a family with a log likelihood, "
                "such as the binomial, negative binomial or Tweedie with power <= 2 "
                f"or power = 3; got {self.family!r}."
            )

    # Fitting

    def fit(
        self,
        X: ArrayLike,
        y: Optional[ArrayLike] = None,
        sample_weight: Optional[ArrayLike] = None,
        offset: Optional[ArrayLike] = None,
        *,
        store_covariance_matrix: bool = True,
        clusters: Optional[np.ndarray] = None,
        weights_sum: Optional[float] = None,
        context: Optional[Union[int, Mapping[str, Any]]] = None,
    ):
        """Fit the generalized additive model.

        Parameters
        ----------
        X : DataFrame
            Training data, containing the variables of the formula.
        y : array-like, optional
            Target values, if the formula is one-sided.
        sample_weight : array-like, optional
            Prior weights. As in mgcv, the variance of observation `i` is
            `scale * V(mu_i) / sample_weight_i`. Observations with zero weight
            do not count as observations.
        offset : array-like, optional
            Added to the linear predictor.
        store_covariance_matrix : bool, optional (default=True)
            Ignored. The covariance matrix is always stored in
            `covariance_matrix_`, because inference for smooth terms needs it.
        clusters : array-like, optional
            Cluster membership. If given, `covariance_matrix_` is a clustered
            sandwich estimate, as with `robust=True` (see
            [`covariance_matrix`][glum.GeneralizedAdditiveRegressor.covariance_matrix]).
        weights_sum : float, optional
            Unused.
        context : int or mapping, optional
            Additional context for evaluating the formula (see
            [`GeneralizedLinearRegressor.fit`][glum.GeneralizedLinearRegressor.fit]).

        Returns
        -------
        self
        """
        self._validate_hyperparameters()
        self._align_info_logs_emitted: set[str] = set()
        X_input, y_input, weight_input, offset_input = X, y, sample_weight, offset
        if not nw.dependencies.is_into_dataframe(X):
            raise TypeError("GeneralizedAdditiveRegressor requires a data frame X.")

        formula_context = _merge_context(capture_context(context))
        X, y, sample_weight, offset, weights_sum, _, _ = (
            self._set_up_and_check_fit_args(
                X,
                y,
                sample_weight,
                offset,
                force_all_finite=self.force_all_finite,
                context=formula_context,
            )
        )
        assert isinstance(X, tm.MatrixBase)
        self._set_up_for_fit(y)
        self._solver = self._choose_solver()
        if self._solver == "irls-ls-monotonic":
            # The monotonic solver enforces constraints with a growing quadratic
            # penalty and cannot reach very tight gradient tolerances.
            self._gradient_tol = max(self._gradient_tol, 1e-5)

        terms = collect_smooth_terms(self.X_model_spec_, self.feature_names_)
        drops = self._identifiability_drops(X, sample_weight, terms)
        if drops:
            self.X_model_spec_ = drop_smooth_columns(
                self.X_model_spec_, terms, drops, self.feature_names_
            )
            X = self._rematerialize(X_input, X.dtype, formula_context)
            terms = collect_smooth_terms(self.X_model_spec_, self.feature_names_)
        if not terms:
            warnings.warn(
                "The formula has no smooth terms; the model is a GLM.", stacklevel=2
            )
        self._resolve_fixed_sp(terms)

        n_features = X.shape[1]
        dtype = X.dtype
        lower_bounds = check_bounds(self.lower_bounds, n_features, dtype)
        upper_bounds = check_bounds(self.upper_bounds, n_features, dtype)
        A_ineq, b_ineq = self._monotonic_constraints(terms, n_features, dtype)

        X_std, col_means, col_stds, lower_bounds, upper_bounds, A_ineq, _, _ = (
            standardize(
                X,
                sample_weight,
                self._center_predictors,
                False,
                lower_bounds,
                upper_bounds,
                A_ineq,
                np.zeros(n_features, dtype=dtype),
                np.zeros(n_features, dtype=dtype),
            )
        )
        self.col_means_, self.col_stds_ = col_means, col_stds
        inv_col_stds = (
            np.ones(n_features)
            if col_stds is None
            else _one_over_var_inf_to_val(col_stds, 1.0)
        )

        problem = _GamProblem(
            model=self,
            X=X,
            X_std=X_std,
            y=y,
            weights=sample_weight * weights_sum,
            weights_sum=weights_sum,
            offset=offset,
            terms=terms,
            inv_col_stds=inv_col_stds,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            A_ineq=A_ineq,
            b_ineq=b_ineq,
        )
        coef = self._get_start_coef(
            X_std,
            y,
            sample_weight,
            offset,
            col_means,
            col_stds,
            dtype=[np.float64, np.float32],
        )
        result = problem.run(coef)

        self.intercept_ = result["intercept"]
        self.coef_ = result["coef"]
        self.sp_ = result["sp"]
        self.scale_ = result["scale"]
        self.edf_ = result["edf"]
        self.edf_total_ = float(np.sum(result["edf"]))
        self.reml_score_ = result["reml"]
        self.n_outer_iter_ = result["n_outer_iter"]
        self.converged_ = result["converged"]
        self._Vp = result["Vp"]
        self.covariance_matrix_ = result["Vp"]
        self._Ve = result["Ve"]
        self._penalty_matrix = result["S"]
        self._fisher = result["F"]
        self.smooth_terms_ = result["terms"]
        self._num_obs = len(y)
        self._num_weighted_obs = problem.n
        # Kept for the information criteria, which could not reproduce the fitted
        # means without the offset.
        mu = result["mu"]
        if _has_known_dispersion(self._family_instance):
            weighted = problem.weights > 0
            self._log_likelihood = float(
                self._family_instance.log_likelihood(  # type: ignore[attr-defined]
                    y[weighted],
                    mu[weighted],
                    sample_weight=problem.weights[weighted],
                    dispersion=self.scale_,
                )
            )
        else:
            # The same precision-weighted likelihood as in the REML criterion.
            deviance = self._family_instance.deviance(
                y, mu, sample_weight=problem.weights
            )
            self._log_likelihood = problem.log_likelihood(
                mu, float(deviance), self.scale_
            )
        if self.robust or clusters is not None:
            self.covariance_matrix_ = self.covariance_matrix(
                X_input,
                y_input,
                weight_input,
                offset_input,
                clusters=clusters,
                context=capture_context(context),
            )
        if self.smoothing == "reml" and not self.converged_:
            warnings.warn(
                "Smoothing parameter estimation did not converge after "
                f"{self.max_outer_iter} iterations.",
                stacklevel=2,
            )
        return self

    def _identifiability_drops(
        self, X, sample_weight: np.ndarray, terms: list[SmoothTerm]
    ) -> dict[int, np.ndarray]:
        # Columns of overlapping terms to delete so that the coefficients are
        # identifiable (see `_gam_identifiability`).
        offset = int(self.fit_intercept)
        unpenalized = np.zeros(X.shape[1] + offset, dtype=bool)
        unpenalized[:offset] = True
        if self.alpha == 0:
            unpenalized[offset:] = True
            for term in terms:
                unpenalized[term.columns + offset] = False
        gram = _safe_sandwich_dot(X, sample_weight, intercept=self.fit_intercept)
        return flat_direction_drops(terms, gram, unpenalized, offset)

    def _rematerialize(self, data, dtype, context: Mapping[str, Any]):
        # Materialize the formula again after `X_model_spec_` changed, and
        # validate the result as `_set_up_and_check_fit_args` does.
        X = self.X_model_spec_.get_model_matrix(data, context=context)
        X = check_array_tabmat_compliant(
            X,
            accept_sparse=["csc"] if self.solver == "irls-cd" else ["csc", "csr"],
            dtype=dtype,
            copy=False,
            drop_first=self.drop_first,
            **{keyword_finiteness: self.force_all_finite},
        )
        with ignore_tabmat_copy_warning():
            X = tm.as_tabmat(X)
        self.feature_names_ = X.get_names(type="column", missing_prefix="_col_")
        self.term_names_ = X.get_names(type="term", missing_prefix="_col_")
        self.n_features_in_ = X.shape[1]
        return X

    def _choose_solver(self) -> str:
        if self.solver != "auto":
            return self.solver
        if self.monotonic_constraints is not None:
            return "irls-ls-monotonic"
        if self.lower_bounds is not None or self.upper_bounds is not None:
            return "irls-cd"
        return "irls-ls"

    def _resolve_fixed_sp(self, terms: list[SmoothTerm]) -> None:
        n_penalties = sum(len(t.penalties) for t in terms)
        given: list[Optional[float]] = [None] * n_penalties
        if isinstance(self.sp, Mapping):
            labels = [t.label for t in terms]
            ambiguous = {k for k in self.sp if labels.count(k) > 1}
            ambiguous -= {t.expression for t in terms}
            if ambiguous:
                raise ValueError(
                    f"sp refers to labels of several terms: {sorted(ambiguous)}. Use "
                    "their formula expressions instead."
                )
            known = set(labels) | {t.expression for t in terms}
            unknown = set(self.sp) - known
            if unknown:
                raise ValueError(
                    f"sp refers to unknown smooth terms: {sorted(unknown)}."
                )
            pos = 0
            for t in terms:
                value = self.sp.get(t.label, self.sp.get(t.expression))
                if value is not None:
                    values = list(np.atleast_1d(np.asarray(value, dtype=float)))
                    if len(values) != len(t.penalties):
                        raise ValueError(
                            f"sp for {t.label} needs {len(t.penalties)} values."
                        )
                    given[pos : pos + len(t.penalties)] = values
                pos += len(t.penalties)
        elif self.sp is not None:
            values = list(np.atleast_1d(np.asarray(self.sp, dtype=float)))
            if len(values) != n_penalties:
                raise ValueError(
                    f"sp must have one value per penalty ({n_penalties}); "
                    f"got {len(values)}."
                )
            given = values
        pos = 0
        for t in terms:
            for j in range(len(t.penalties)):
                value = given[pos]
                if t.sp[j] is None and value is not None:
                    t.sp[j] = float(value)
                pos += 1
        if any(v is not None and v < 0 for t in terms for v in t.sp):
            raise ValueError("Smoothing parameters must be non-negative.")
        if self.smoothing == "fixed":
            missing = [t.label for t in terms if any(v is None for v in t.sp)]
            if missing:
                raise ValueError(
                    "smoothing='fixed' needs smoothing parameters (sp) for all "
                    f"smooth terms; missing for {missing}."
                )

    def _monotonic_constraints(self, terms, n_features, dtype):
        if self.monotonic_constraints is None:
            return None, None
        smooth_by_variable: dict[str, list[SmoothTerm]] = {}
        for t in terms:
            if t.bs == "te":
                continue
            for v in t.variables[:1]:
                smooth_by_variable.setdefault(v, []).append(t)
        smooth_exprs = {t.expression for t in terms}
        for var, direction in self.monotonic_constraints.items():
            factors, _ = _resolve_monotonic_constraints_from_model_spec(
                self.X_model_spec_, {var: direction}
            )
            # The sign of a numeric by variable would determine the direction.
            constrained = {
                t.expression
                for t in smooth_by_variable.get(var, [])
                if t.by is None or t.by_level is not None
            }
            unsupported = sorted((set(factors) & smooth_exprs) - constrained)
            if unsupported:
                raise ValueError(
                    f"The monotonic constraint on {var!r} cannot be enforced for "
                    f"{', '.join(unsupported)}. Monotonic constraints are only "
                    "supported for the covariate of s() with bs='ps' and without a "
                    "numeric by variable."
                )

        rows = []
        for var, direction in self.monotonic_constraints.items():
            sign = 1.0 if direction == "increasing" else -1.0
            for t in smooth_by_variable.get(var, []):
                if t.bs != "ps":
                    raise ValueError(
                        f"Monotonic constraints are only supported for bs='ps' "
                        f"smooths; {t.label} uses bs={t.bs!r}."
                    )
                Z = t.raw_to_absorbed
                k_raw = Z.shape[0] if Z is not None else len(t.columns)
                diff = np.diff(np.eye(k_raw), axis=0)  # rows: b[i+1] - b[i]
                block = -sign * diff if Z is None else -sign * diff @ Z
                full = np.zeros((block.shape[0], n_features))
                full[:, t.columns] = block
                rows.append(full)
        # A variable may enter through parametric terms in addition to its smooths.
        factor_constraints, dropped_first = (
            _resolve_monotonic_constraints_from_model_spec(
                self.X_model_spec_, self.monotonic_constraints
            )
        )
        factor_constraints = {
            f: d for f, d in factor_constraints.items() if f not in smooth_exprs
        }
        if factor_constraints:
            A, _ = _build_monotonic_constraints(
                self.feature_names_,
                factor_constraints,
                separator=self.interaction_separator,
                dropped_first=dropped_first,
            )
            rows.append(A)
        A_ineq = np.vstack(rows)
        b_ineq = np.zeros(A_ineq.shape[0])
        return check_inequality_constraints(
            A_ineq, b_ineq, n_features=n_features, dtype=dtype
        )

    # Inference

    def covariance_matrix(
        self,
        X=None,
        y=None,
        sample_weight=None,
        offset=None,
        *,
        mu=None,
        dispersion=None,
        robust=None,
        clusters: Optional[np.ndarray] = None,
        expected_information=None,
        store_covariance_matrix=False,
        skip_checks=False,
        context: Optional[Union[int, Mapping[str, Any]]] = None,
        penalized: Optional[bool] = None,
        kind: str = "bayesian",
    ):
        """Covariance matrix of the coefficients (intercept first).

        By default this is the Bayesian posterior covariance
        $V_p = \\phi (F + S)^{-1}$, with $F$ the Fisher information without
        the dispersion and $S$ the total penalty (mgcv's `Vp`). With
        `kind="frequentist"`, it is $\\phi (F + S)^{-1} F (F + S)^{-1}$
        (mgcv's `Ve`). With `robust=True` or `clusters`, it is a sandwich
        estimate with $(H + S)^{-1}$ as the bread, where $H$ is the observed or
        expected information. This needs `X` and `y`.

        Without any arguments, it is the matrix stored in `covariance_matrix_`,
        which is a sandwich estimate if the model was fitted with `robust=True`
        or `clusters`.

        Parameters
        ----------
        X, y, sample_weight, offset
            Training data. Only needed for robust or clustered estimates.
        mu : array-like, optional
            Fitted means for robust or clustered estimates. Predicted if absent.
        dispersion : float, optional
            The dispersion. Defaults to `scale_`.
        robust : bool, optional
            Defaults to the `robust` attribute (False).
        clusters : array-like, optional
            Cluster membership for clustered standard errors.
        expected_information : bool, optional
            Whether robust and clustered estimates use the expected instead of
            the observed information. Defaults to the `expected_information`
            attribute (False).
        store_covariance_matrix : bool, optional (default=False)
            Whether to store the result in `covariance_matrix_`, which
            `partial_effect` uses.
        skip_checks : bool, optional
            Unused.
        context : int or mapping, optional
            Additional context for evaluating the formula.
        penalized : bool, optional
            Accepted for compatibility with
            [`GeneralizedLinearRegressor.covariance_matrix`][glum.GeneralizedLinearRegressor.covariance_matrix].
            The covariance matrix of a GAM always accounts for the penalty.
        kind : {"bayesian", "frequentist"}
            Type of non-robust covariance matrix.
        """
        if penalized is False:
            raise ValueError(
                "The covariance matrix of a GAM always accounts for the penalty."
            )
        if not hasattr(self, "_penalty_matrix"):
            raise ValueError("The model must be fitted first.")
        if kind not in ("bayesian", "frequentist"):
            raise ValueError(f"kind must be 'bayesian' or 'frequentist'; got {kind!r}.")
        if (
            X is None
            and robust is None
            and clusters is None
            and dispersion is None
            and expected_information is None
            and kind == "bayesian"
        ):
            return self.covariance_matrix_

        _robust = self.robust if robust is None else robust
        if _robust or clusters is not None:
            if X is None:
                raise ValueError("Robust covariance matrices need X (and y).")
            vcov = self._sandwich_covariance(
                X,
                y,
                sample_weight,
                offset,
                mu=mu,
                dispersion=self.scale_ if dispersion is None else dispersion,
                clusters=clusters,
                expected_information=(
                    self.expected_information
                    if expected_information is None
                    else expected_information
                ),
                context=capture_context(context),
            )
        else:
            vcov = self._Vp if kind == "bayesian" else self._Ve
            if dispersion is not None:
                vcov = vcov * (dispersion / self.scale_)
        if store_covariance_matrix:
            self.covariance_matrix_ = vcov
        return vcov

    def _sandwich_covariance(
        self,
        X,
        y,
        sample_weight,
        offset,
        *,
        mu,
        dispersion: float,
        clusters: Optional[np.ndarray],
        expected_information: bool,
        context: Optional[Mapping[str, Any]],
    ) -> np.ndarray:
        if hasattr(self, "y_model_spec_") and y is None:
            y = self.y_model_spec_.get_model_matrix(X, context=_merge_context(context))
            y = y.toarray().ravel()
        Xm = self._convert_from_df(X, context=context)
        y = np.asarray(y, dtype=np.float64)
        w = check_weights(sample_weight, len(y), y.dtype)
        if mu is None:
            mu = self.predict(X, offset=offset, context=context)
        mu = np.asarray(mu, dtype=np.float64)
        args = (self._link_instance, Xm, y, mu, w, dispersion, self.fit_intercept)
        # An observation with zero weight has an infinite variance and contributes
        # zero.
        with np.errstate(divide="ignore"):
            gradient = self._family_instance._score_matrix(*args)
            if expected_information:
                information = self._fisher / dispersion
            else:
                information = self._family_instance._observed_information(*args)
        H_inv = linalg.inv(
            safe_toarray(information) + self._penalty_matrix / dispersion
        )
        n = int(np.count_nonzero(w))
        correction: float
        if clusters is not None:
            # `_group_sum` needs consecutive integers.
            _, clusters = np.unique(np.asarray(clusters), return_inverse=True)
            # Clusters without any weight do not carry any information.
            n_groups = len(np.unique(clusters[w > 0]))
            grouped = _group_sum(clusters, gradient)
            meat = np.asarray(grouped.T @ grouped)
            correction = (n_groups / (n_groups - 1)) * (n - 1) / (n - self.edf_total_)
        else:
            meat = np.asarray(gradient.sandwich(np.ones(len(y))))
            correction = n / (n - self.edf_total_)
        return H_inv @ meat @ H_inv * correction

    def partial_effect(
        self,
        X,
        term: str,
        *,
        include_intercept: bool = False,
        context: Optional[Union[int, Mapping[str, Any]]] = None,
    ) -> pd.DataFrame:
        """Contribution of one smooth term to the linear predictor.

        Parameters
        ----------
        X : DataFrame
            Data at which to evaluate the term. Only the variables of this term
            are needed.
        term : str
            The term's label (`"s(x1)"`, `"s(x1):g2a"`, `"te(x1,x2)"`) or its
            formula expression, such as `"s(x1, k=20)"`. For a factor `by` smooth
            given by its expression, the contributions of all levels are added.
        include_intercept : bool
            Include the uncertainty of the intercept in the standard errors
            (mgcv's `seWithMean`). The returned fit never includes the
            intercept.

        Returns
        -------
        pandas.DataFrame
            Columns `fit` and `se`. The standard errors use
            `covariance_matrix_`: the Bayesian covariance matrix, or a robust
            one if the model was fitted with `robust=True` or `clusters`.
        """
        selected = self._find_smooth_terms(term)
        columns = np.concatenate([t.columns for t in selected])
        # Only evaluate the term itself, so that X does not need the variables of
        # the other terms.
        spec = self._smooth_model_spec(selected[0].expression)
        Xm = spec.get_model_matrix(X, context=_merge_context(capture_context(context)))
        position = {name: i for i, name in enumerate(spec.structure[0].columns)}
        rows = [position[self.feature_names_[column]] for column in columns]
        offset = int(self.fit_intercept)
        Vp = np.asarray(self.covariance_matrix_)
        selector = np.zeros((Xm.shape[1], len(columns)))
        selector[rows, np.arange(len(columns))] = 1.0
        Xt = _matmat(Xm, selector)
        V = Vp[np.ix_(columns + offset, columns + offset)]
        fit = Xt @ self.coef_[columns]
        if include_intercept and self.fit_intercept:
            Xt = np.column_stack([np.ones(len(Xt)), Xt])
            idx = np.concatenate([[0], columns + 1])
            V = Vp[np.ix_(idx, idx)]
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xt, V, Xt))
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame({"fit": fit, "se": se}, index=index)

    def _find_smooth_terms(self, term: str) -> list[SmoothTerm]:
        # The terms with this label or expression, which must belong to a single
        # expression of the formula.
        by_expression = [t for t in self.smooth_terms_ if t.expression == term]
        if by_expression:
            return by_expression
        selected = [t for t in self.smooth_terms_ if t.label == term]
        if not selected:
            labels = [t.label for t in self.smooth_terms_]
            raise ValueError(f"Unknown smooth term {term!r}; available: {labels}.")
        if len(selected) > 1:
            expressions = [t.expression for t in selected]
            raise ValueError(
                f"Several smooth terms have the label {term!r}. Use one of the "
                f"expressions {expressions} instead."
            )
        return selected

    def _smooth_model_spec(self, expression: str):
        # The model spec restricted to a single smooth term.
        terms = [
            entry.term
            for entry in self.X_model_spec_.structure
            if any(
                factor.factor.expr == expression
                for scoped_term in entry.scoped_terms
                for factor in scoped_term.factors
            )
        ]
        return self.X_model_spec_.subset(terms)

    def plot_partial_effect(
        self,
        X,
        term: str,
        *,
        ax=None,
        n_grid: int = 200,
        context: Optional[Union[int, Mapping[str, Any]]] = None,
    ):
        """Plot the contribution of one smooth term to the linear predictor.

        Smooths of one covariate are drawn as curves with pointwise 95% bands, one
        per level for a factor `by` variable given by the term's expression. Random
        effects are drawn as points with 95% intervals, and tensor product smooths
        of two covariates as filled contours. This method needs matplotlib.

        Parameters
        ----------
        X : DataFrame
            Data that determine the range of the covariates, usually the training
            data. Only the variables of this term are needed.
        term : str
            The term's label or its formula expression, as in
            [`partial_effect`][glum.GeneralizedAdditiveRegressor.partial_effect].
        ax : matplotlib.axes.Axes, optional
            The axes to draw on. Uses the current axes if absent.
        n_grid : int, optional (default=200)
            Number of values at which a curve is evaluated. Contours use at most
            100 values per covariate.
        context : int or mapping, optional
            Additional context for evaluating the formula.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from ._gam_plot import plot_partial_effect

        selected = self._find_smooth_terms(term)
        spec = self._smooth_model_spec(selected[0].expression)
        return plot_partial_effect(
            self,
            X,
            selected,
            data_variables={str(v) for v in spec.required_variables},
            ax=ax,
            n_grid=n_grid,
            context=capture_context(context),
        )

    def smooth_table(self) -> pd.DataFrame:
        """Summary of the smooth terms, like the smooth table of mgcv's `summary.gam`.

        Returns
        -------
        pandas.DataFrame
            One row per smooth with columns `edf` (effective degrees of
            freedom), `ref_df` (reference degrees of freedom of the test),
            `F` (if the scale is estimated) or `chi2` (if it is known),
            `p_value`, `sp` (smoothing parameters) and `n_coef`.

        Notes
        -----
        Smoothing parameters are estimated up to a value of `exp(15)` (about
        3.3 million). A smoothing parameter at this bound means that the penalty
        removed everything that it acts on: the smooth is a straight line for the
        default basis, and zero for random effects.

        The p-values are approximate. Smooths with an unpenalized null space
        use the test of Wood (2013a). Fully penalized smooths (random effects
        and smooths with `select=True`) use the test of Wood (2013b). They
        are computed at the estimated smoothing parameters, ignoring their
        uncertainty, and tend to be too small when smoothing parameters are
        selected.
        """
        if not hasattr(self, "_penalty_matrix"):
            raise ValueError("The model must be fitted first.")
        offset = int(self.fit_intercept)
        coef = np.concatenate([[self.intercept_], self.coef_]) if offset else self.coef_
        Vp = np.asarray(self._Vp)
        known_scale = _has_known_dispersion(self._family_instance)
        residual_df = None if known_scale else self._num_weighted_obs - self.edf_total_
        # The alternative effective degrees of freedom 2 tr(A) - tr(AA), with
        # A = (X'WX + S)^{-1} X'WX, per coefficient (Wood, 2017, section 6.1.2).
        F = Vp @ self._fisher / self.scale_
        edf1 = 2 * np.diag(F) - np.einsum("ij,ji->i", F, F)
        blocks = []
        for t in self.smooth_terms_:
            cols = t.columns + offset
            S = sum(lam * S_j for lam, S_j in zip(t.sp, t.penalties))
            blocks.append(PenaltyBlock(cols, S, t.bs == "re"))
        # The ridge penalty on the parametric columns (zero if alpha=0).
        smooth_columns = [b.columns for b in blocks]
        parametric = np.setdiff1d(
            np.arange(offset, len(coef)), np.concatenate([[], *smooth_columns])
        )
        ridge = self._penalty_matrix[np.ix_(parametric, parametric)]
        blocks.append(PenaltyBlock(parametric, ridge, False))

        rows = []
        for i, t in enumerate(self.smooth_terms_):
            cols = blocks[i][0]
            if t.null_space_dim == 0:
                result = random_effect_test(
                    i, coef, self._fisher, Vp, self.scale_, blocks, residual_df
                )
            else:
                rank = min(len(cols), float(np.sum(edf1[cols])))
                result = smooth_test(
                    coef[cols],
                    self._fisher[np.ix_(cols, cols)],
                    Vp[np.ix_(cols, cols)],
                    rank,
                    residual_df,
                )
            statistic = result.statistic
            if not known_scale:
                statistic = statistic / result.ref_df if result.ref_df > 0 else np.nan
            rows.append(
                {
                    "term": t.label,
                    "edf": t.edf,
                    "ref_df": result.ref_df,
                    "chi2" if known_scale else "F": statistic,
                    "p_value": result.p_value,
                    "sp": t.sp if len(t.sp) > 1 else t.sp[0],
                    "n_coef": len(t.columns),
                }
            )
        return pd.DataFrame(rows).set_index("term")

    def _get_info_criteria(self, crit, X, y=None, sample_weight=None, context=None):
        # The log likelihood of the training data is computed in `fit`, where the
        # offset and the sample weights are known. The data are only used to check
        # that they can be the training data.
        check_is_fitted(self, "coef_")
        if X is not None and len(X) != self._num_obs:
            raise ValueError(
                "The same dataset that was used for training should also be used for "
                "the computation of information criteria."
            )
        n = self._num_weighted_obs
        k = self.edf_total_ + (0 if _has_known_dispersion(self._family_instance) else 1)
        aic = -2 * self._log_likelihood + 2 * k
        if crit == "aic":
            return aic
        if crit == "bic":
            return -2 * self._log_likelihood + np.log(n) * k
        return aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else None


class _GamProblem:
    """Penalized IRLS fits nested in smoothing parameter estimation.

    For fixed smoothing parameters, the coefficients minimize the penalized
    deviance `D(b) + b' S b` with `S = sum_j sp_j S_j`
    (plus the ridge on parametric columns). The coefficients do not depend
    on the dispersion, which is profiled out of the REML criterion.
    """

    def __init__(
        self,
        model: GeneralizedAdditiveRegressor,
        X,
        X_std,
        y,
        weights,
        weights_sum,
        offset,
        terms: list[SmoothTerm],
        inv_col_stds,
        lower_bounds,
        upper_bounds,
        A_ineq,
        b_ineq,
    ):
        self.model = model
        self.X = X
        self.X_std = X_std
        self.y = y
        self.weights = weights
        self.weights_sum = weights_sum
        self.offset = offset
        self.terms = terms
        self.inv_col_stds = inv_col_stds
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        self.A_ineq = A_ineq
        self.b_ineq = b_ineq
        self.family = model._family_instance
        self.link = model._link_instance
        self.fit_intercept = model.fit_intercept
        self.n_features = X.shape[1]
        self.offset_idx = int(self.fit_intercept)
        self.p = self.n_features + self.offset_idx
        # Observations with zero weight do not carry any information.
        self.n = int(np.count_nonzero(weights))

        # Flat list of penalties: (term index, penalty matrix)
        self.penalties = [(i, S) for i, t in enumerate(terms) for S in t.penalties]
        self.term_penalties = [
            [j for j, (ti, _) in enumerate(self.penalties) if ti == i]
            for i in range(len(terms))
        ]
        # The penalties of each term in a basis of their joint range space,
        # where their weighted sum is positive definite.
        self.range_penalties = []
        for t in terms:
            U = _range_basis(t.penalties, t.rank)
            self.range_penalties.append([U.T @ S @ U for S in t.penalties])
        self.fixed_values = np.array(
            [
                t.sp[j] if t.sp[j] is not None else np.nan
                for t in terms
                for j in range(len(t.penalties))
            ],
            dtype=float,
        )
        self.fixed = ~np.isnan(self.fixed_values)

        smooth_cols = (
            np.concatenate([t.columns for t in terms]) if terms else np.array([], int)
        )
        parametric = np.ones(self.n_features, dtype=bool)
        parametric[smooth_cols] = False
        # Ridge on parametric columns, on the scale of the deviance (glum's
        # alpha is relative to the deviance divided by the sum of weights).
        self.ridge = np.zeros(self.n_features)
        self.ridge[parametric] = model.alpha * weights_sum

        self.known_scale = _has_known_dispersion(self.family)
        self.gaussian_identity = isinstance(
            self.family, NormalDistribution
        ) and isinstance(self.link, IdentityLink)
        # Canonical links: observed and expected information coincide.
        self.canonical = (
            self.gaussian_identity
            or (
                isinstance(self.family, PoissonDistribution)
                and isinstance(self.link, LogLink)
            )
            or (
                isinstance(self.family, TweedieDistribution)
                and self.family.power == 1
                and isinstance(self.link, LogLink)
            )
            or (
                isinstance(self.family, BinomialDistribution)
                and isinstance(self.link, LogitLink)
            )
        )
        self.log_likelihood = _LogLikelihood(self.family, y, weights)
        self._coef: np.ndarray = np.empty(0)
        self._cache: dict = {}

    # Penalty assembly

    def total_penalty(self, sp: np.ndarray) -> np.ndarray:
        """Total penalty on all coefficients (intercept first)."""
        S = np.zeros((self.p, self.p))
        idx = np.arange(self.n_features) + self.offset_idx
        S[idx, idx] += self.ridge
        for lam, (i, S_j) in zip(sp, self.penalties):
            cols = self.terms[i].columns + self.offset_idx
            S[np.ix_(cols, cols)] += lam * S_j
        return S

    def glum_p2(self, sp: np.ndarray) -> np.ndarray:
        """`P2` for glum's solver: standardized columns, normalized weights."""
        S = self.total_penalty(sp)[self.offset_idx :, self.offset_idx :]
        S = S / self.weights_sum
        S = (self.inv_col_stds[:, None] * S) * self.inv_col_stds[None, :]
        return (S + S.T) / 2

    def term_penalty(self, i: int, sp: np.ndarray) -> np.ndarray:
        return sum(sp[j] * self.penalties[j][1] for j in self.term_penalties[i])

    # Inner fit

    def fit(self, sp: np.ndarray) -> dict:
        """Fit the coefficients for given smoothing parameters (warm start)."""
        key = tuple(np.round(np.log(sp), 12))
        if key in self._cache:
            return self._cache[key]
        # The variance of an observation with zero weight is infinite, which the
        # solver handles correctly, but not without a warning.
        with np.errstate(divide="ignore"):
            coef = self.model._solve(
                X=self.X_std,
                y=self.y,
                sample_weight=self.weights / self.weights_sum,
                P2=self.glum_p2(sp),
                P1=np.zeros(self.n_features),
                coef=self._coef.copy(),
                offset=self.offset,
                lower_bounds=self.lower_bounds,
                upper_bounds=self.upper_bounds,
                A_ineq=self.A_ineq,
                b_ineq=self.b_ineq,
            )
        self._coef = coef
        state = self.evaluate(coef, sp)
        self._cache = {key: state}
        return state

    def unstandardized(self, coef: np.ndarray) -> tuple[float, np.ndarray]:
        # `unstandardize` scales its argument in place, so pass a copy: `coef`
        # is also the starting value of the next fit.
        model = self.model
        coef = np.array(coef, dtype=np.float64)
        if self.fit_intercept:
            intercept, beta = unstandardize(
                model.col_means_, model.col_stds_, coef[0], coef[1:]
            )
        else:
            intercept, beta = unstandardize(
                model.col_means_, model.col_stds_, 0.0, coef
            )
        return float(intercept), np.asarray(beta)

    def linear_predictor(self, intercept: float, beta: np.ndarray) -> np.ndarray:
        eta = self.X.matvec(beta) + intercept
        return eta if self.offset is None else eta + self.offset

    def fisher_weights(self, eta: np.ndarray) -> np.ndarray:
        # Weights of the Fisher information, including the prior weights but
        # not the dispersion.
        mu = self.link.inverse(eta)
        # Multiply by the prior weights, which may be zero, instead of dividing the
        # variance by them.
        inverse_variance = get_one_over_variance(
            self.family, self.link, mu, eta, 1.0, np.ones_like(self.weights)
        )
        return self.weights * self.link.inverse_derivative(eta) ** 2 * inverse_variance

    def evaluate(self, coef: np.ndarray, sp: np.ndarray) -> dict:
        """Quantities at a converged inner fit."""
        intercept, beta = self.unstandardized(coef)
        eta = self.linear_predictor(intercept, beta)
        mu = self.link.inverse(eta)
        W = self.fisher_weights(eta)
        F = _safe_sandwich_dot(self.X, W, intercept=self.fit_intercept)
        S = self.total_penalty(sp)
        b = np.concatenate([[intercept], beta]) if self.fit_intercept else beta
        H_inv = _sym_inverse(F + S)
        edf = np.einsum("ij,ji->i", H_inv, F)
        # The Laplace approximation in the REML criterion, and therefore its
        # gradient and the EFS update, use the observed information (the
        # Hessian of the penalized log likelihood).
        if self.canonical:
            F_obs, H_obs_inv = F, H_inv
        else:
            W_obs = self.observed_weights(eta)
            F_obs = _safe_sandwich_dot(self.X, W_obs, intercept=self.fit_intercept)
            H_obs_inv = _sym_inverse(F_obs + S)
        sign, logdet_H = np.linalg.slogdet(F_obs + S)
        if sign <= 0:
            sign, logdet_H = np.linalg.slogdet(F + S)
            H_obs_inv = H_inv
        rank_S, logdet_S = self.logdet_penalty(sp)
        state = {
            "coef": coef,
            "intercept": intercept,
            "beta": beta,
            "b": b,
            "eta": eta,
            "mu": mu,
            "W": W,
            "F": F,
            "S": S,
            "H_inv": H_inv,
            "H_obs_inv": H_obs_inv,
            "edf": edf,
            "logdet_H": logdet_H if sign > 0 else np.inf,
            "rank_S": rank_S,
            "logdet_S": logdet_S,
            "bSb": float(b @ S @ b),
            "deviance": float(
                self.family.deviance(self.y, mu, sample_weight=self.weights)
            ),
        }
        state["phi"] = self.profile_scale(state)
        state["reml"] = self.reml_score(state, state["phi"])
        return state

    def logdet_penalty(self, sp: np.ndarray) -> tuple[int, float]:
        # Penalties of different terms act on disjoint columns, so the
        # pseudo-determinant is a product over terms (and the ridge).
        ridge = self.ridge[self.ridge > 0]
        rank = len(ridge)
        logdet = float(np.sum(np.log(ridge)))
        for i, term in enumerate(self.terms):
            weights = sp[self.term_penalties[i]]
            if np.all(weights > 0):
                rank += term.rank
                logdet += _logdet_weighted_sum(self.range_penalties[i], weights)
                continue
            S = self.term_penalty(i, sp)
            values = np.linalg.eigvalsh((S + S.T) / 2)[::-1][: term.rank]
            values = values[values > 0]
            rank += len(values)
            logdet += float(np.sum(np.log(values)))
        return rank, logdet

    # REML criterion

    def reml_score(self, state: dict, phi: float) -> float:
        """Laplace approximate negative log restricted likelihood.

        With `H` the Hessian of the penalized negative log likelihood and
        `S_+` the pseudo-determinant of the penalty, this is (Wood, 2011)
        `-l(b) + b'Sb / (2 phi) + log|H / phi| / 2 - log|S / phi|_+ / 2
        - (p - rank(S)) log(2 pi) / 2`.
        """
        ll = self.log_likelihood(state["mu"], state["deviance"], phi)
        rank_S = state["rank_S"]
        return float(
            -ll
            + state["bSb"] / (2 * phi)
            + 0.5 * (state["logdet_H"] - self.p * np.log(phi))
            - 0.5 * (state["logdet_S"] - rank_S * np.log(phi))
            - (self.p - rank_S) / 2 * np.log(2 * np.pi)
        )

    def profile_scale(self, state: dict) -> float:
        """The dispersion that minimizes the REML criterion given the fit."""
        if self.known_scale:
            return 1.0
        n_free = self.n - (self.p - state["rank_S"])
        if self.log_likelihood.scale_in_closed_form:
            # The log likelihood is -n log(phi) / 2 - deviance / (2 phi) plus
            # terms free of phi, so the criterion has a closed-form minimum.
            return (state["deviance"] + state["bSb"]) / max(n_free, 1)
        mu, y, w = state["mu"], self.y, self.weights
        pearson = np.sum(w * (y - mu) ** 2 / self.family.unit_variance(mu))
        start = np.log(max(pearson / max(n_free, 1), 1e-300))
        result = optimize.minimize_scalar(
            lambda log_phi: self.reml_score(state, np.exp(log_phi)),
            bracket=(start - 0.5, start + 0.5),
            tol=1e-10,
        )
        return float(np.exp(result.x))

    def reml_gradient(self, state: dict, sp: np.ndarray) -> np.ndarray:
        """Gradient of the REML criterion with respect to log smoothing parameters.

        The dispersion is profiled out, so by the envelope theorem it is held
        fixed. The last term accounts for the dependence of the Fisher weights
        on the coefficients (zero for the Gaussian family with identity link).
        """
        phi, b, H_inv = state["phi"], state["b"], state["H_obs_inv"]
        grad = np.zeros(len(sp))
        # Derivatives of the coefficients with respect to log(sp_j), as
        # columns: d b / d rho_j = -H^{-1} sp_j S_j b.
        d_coef = np.zeros((self.p, len(sp)))
        for i, term in enumerate(self.terms):
            cols = term.columns + self.offset_idx
            S_pinv = _penalty_pinv(self.term_penalty(i, sp), term.rank)
            H_inv_block = H_inv[np.ix_(cols, cols)]
            for j in self.term_penalties[i]:
                S_j_b = sp[j] * self.penalties[j][1] @ b[cols]
                grad[j] = 0.5 * (
                    b[cols] @ S_j_b / phi
                    + sp[j] * np.sum(H_inv_block * self.penalties[j][1])
                    - sp[j] * np.sum(S_pinv * self.penalties[j][1])
                )
                d_coef[:, j] = -H_inv[:, cols] @ S_j_b
        if not self.gaussian_identity:
            # log|H| also depends on rho_j through the weights, which change
            # with the coefficients: d H / d rho_j includes X' diag(c_j) X with
            # c_j = dW/deta * X d_coef_j, which adds tr(H^{-1} X' diag(c_j) X) / 2
            # = sum_i c_ij h_i / 2, with the leverages h_i = x_i' H^{-1} x_i.
            weight_change = self.weight_derivative(state)[:, None] * (
                self.design_matmat(d_coef)
            )
            grad += 0.5 * (weight_change.T @ self.leverages(H_inv))
        return grad

    def leverages(self, A: np.ndarray) -> np.ndarray:
        # diag([1, X] A [1, X]') (or diag(X A X') without an intercept).
        return _row_quadratic_forms(self.X, A, self.fit_intercept)

    def observed_weights(self, eta: np.ndarray) -> np.ndarray:
        # Weights of the observed information: the Fisher weights minus a
        # term that vanishes for canonical links.
        mu = self.link.inverse(eta)
        d1 = self.link.inverse_derivative(eta)
        d2 = self.link.inverse_derivative2(eta)
        V = self.family.unit_variance(mu)
        dV = self.family.unit_variance_derivative(mu)
        return self.weights * (d1**2 / V - (self.y - mu) * (d2 / V - d1**2 * dV / V**2))

    def weight_derivative(self, state: dict) -> np.ndarray:
        # d W / d eta of the observed weights, by central differences
        # (elementwise, so this is cheap).
        eta = state["eta"]
        h = 1e-5 * np.maximum(1.0, np.abs(eta))
        weights = self.fisher_weights if self.canonical else self.observed_weights
        return (weights(eta + h) - weights(eta - h)) / (2 * h)

    def design_matmat(self, V: np.ndarray) -> np.ndarray:
        # [1, X] @ V (or X @ V without an intercept) for a dense p x m matrix V.
        if self.fit_intercept:
            return _matmat(self.X, V[1:]) + V[0]
        return _matmat(self.X, V)

    # Extended Fellner-Schall

    def efs_step(self, state: dict, sp: np.ndarray) -> np.ndarray:
        """Proposed change of the log smoothing parameters."""
        H_inv, b, phi = state["H_obs_inv"], state["b"], state["phi"]
        step = np.zeros(len(sp))
        for i, term in enumerate(self.terms):
            cols = term.columns + self.offset_idx
            H_inv_block = H_inv[np.ix_(cols, cols)]
            S_pinv = _penalty_pinv(self.term_penalty(i, sp), term.rank)
            for j in self.term_penalties[i]:
                if self.fixed[j]:
                    continue
                S_j = self.penalties[j][1]
                numerator = np.sum(S_pinv * S_j) - np.sum(H_inv_block * S_j)
                denominator = b[cols] @ S_j @ b[cols] / phi
                if numerator > 0 and denominator > 0:
                    step[j] = np.log(numerator / denominator)
                elif numerator > 0:
                    step[j] = _MAX_LOG_STEP
                else:
                    step[j] = -_MAX_LOG_STEP
        step = np.clip(step, -_MAX_LOG_STEP, _MAX_LOG_STEP)
        log_sp = np.log(sp)
        return np.clip(log_sp + step, _LOG_SP_MIN, _LOG_SP_MAX) - log_sp

    def with_fixed(self, sp: np.ndarray) -> np.ndarray:
        # Keep fixed smoothing parameters exact through log and exp.
        sp = np.array(sp, dtype=float)
        sp[self.fixed] = self.fixed_values[self.fixed]
        return sp

    def initial_sp(self) -> np.ndarray:
        # Start with penalties as strong as the information that the data
        # carry about the coefficients they act on: sp_j = tr(F_jj) / tr(S_j),
        # with F the Fisher information at the starting coefficients. The
        # smooths then start with about half of their degrees of freedom.
        intercept, beta = self.unstandardized(self._coef)
        W = self.fisher_weights(self.linear_predictor(intercept, beta))
        F = _safe_sandwich_dot(self.X, W, intercept=self.fit_intercept)
        diag_F = np.diag(F)
        sp = np.ones(len(self.penalties))
        for j, (i, S_j) in enumerate(self.penalties):
            trace_S = np.trace(S_j)
            if trace_S > 0:
                trace_F = np.sum(diag_F[self.terms[i].columns + self.offset_idx])
                sp[j] = trace_F / trace_S
        sp = np.clip(sp, np.exp(_LOG_SP_MIN), np.exp(_LOG_SP_MAX))
        sp[self.fixed] = self.fixed_values[self.fixed]
        return sp

    def run_efs(self, sp: np.ndarray, max_iter: int, tol: float) -> tuple:
        state = self.fit(sp)
        n_iter = 0
        converged = False
        while n_iter < max_iter:
            n_iter += 1
            step = self.efs_step(state, sp)
            for _ in range(10):
                new_sp = self.with_fixed(np.exp(np.log(sp) + step))
                new_state = self.fit(new_sp)
                if new_state["reml"] <= state["reml"] + tol * (abs(state["reml"]) + 1):
                    break
                step = step / 2
            else:
                converged = True
                break
            change = abs(new_state["reml"] - state["reml"])
            sp, state = new_sp, new_state
            if self.model.verbose:
                print(
                    f"EFS iteration {n_iter}: REML {state['reml']:.8f}, "
                    f"log sp {np.round(np.log(sp), 3)}"
                )
            if np.max(np.abs(step), initial=0) < 1e-3 or change < tol * (
                abs(state["reml"]) + 1
            ):
                converged = True
                break
        return sp, state, n_iter, converged

    def run_bfgs(self, sp: np.ndarray, max_iter: int, tol: float) -> tuple:
        free = ~self.fixed
        if not free.any():
            return sp, self.fit(sp), 0, True
        base = np.log(sp)

        def full(rho_free):
            rho = base.copy()
            rho[free] = rho_free
            return self.with_fixed(np.exp(rho))

        def objective(rho_free):
            s = full(rho_free)
            state = self.fit(s)
            return state["reml"], self.reml_gradient(state, s)[free]

        result = optimize.minimize(
            objective,
            base[free],
            jac=True,
            method="L-BFGS-B",
            bounds=[(_LOG_SP_MIN, _LOG_SP_MAX)] * int(free.sum()),
            options={"maxiter": max_iter, "ftol": tol * 1e-3, "gtol": tol},
        )
        sp = full(result.x)
        return sp, self.fit(sp), int(result.nit), bool(result.success)

    # Performance iteration

    def standardized(self, intercept: float, beta: np.ndarray) -> np.ndarray:
        """Coefficients for glum's solver; the inverse of `unstandardized`."""
        model = self.model
        if model.col_stds_ is None:
            scale = np.ones_like(beta)
        else:
            scale = _one_over_var_inf_to_val(model.col_stds_, 1.0)
        coef = beta / scale
        if self.fit_intercept:
            return np.concatenate([[intercept + model.col_means_ @ beta], coef])
        return coef

    def penalized_deviance(self, b: np.ndarray, sp: np.ndarray) -> tuple:
        # The penalized deviance of the coefficients b (intercept first) and
        # the linear predictor.
        intercept = b[0] if self.fit_intercept else 0.0
        eta = self.linear_predictor(intercept, b[self.offset_idx :])
        mu = self.link.inverse(eta)
        deviance = self.family.deviance(self.y, mu, sample_weight=self.weights)
        return float(deviance + b @ self.total_penalty(sp) @ b), eta

    def working_reml(self, rho: np.ndarray, work: dict) -> tuple:
        """REML criterion of the working linear model and its gradient.

        The working model regresses the working response z on the design with
        the IRLS weights W. With the current coefficients `b0` and the working
        residuals `e = z - X b0`, its penalized least squares fit is `b = b0 + d`
        with `d = (G + S)^{-1} (r - S b0)`, `G = X'WX` and `r = X'We`. The
        residual sum of squares plus penalty is
        `Q = e'We - 2 d'r + d'Gd + b'Sb`. Unlike `z'Wz - b'X'Wz`, this does not
        cancel if the working response is large relative to the residuals. The
        criterion is
        `Q / (2 phi) + log|G + S| / 2 - log|S|_+ / 2` plus the terms in the
        dispersion, which is 1 for families with known dispersion and is
        otherwise profiled out as `Q / (n - p + rank(S))`. The gradient
        follows from the envelope theorem for b and phi.
        """
        sp = self.with_fixed(np.exp(rho))
        S = self.total_penalty(sp)
        H = work["G"] + S
        try:
            factor = linalg.cho_factor(H)
        except linalg.LinAlgError:
            return np.inf, np.zeros_like(rho), None
        d = linalg.cho_solve(factor, work["r"] - S @ work["b"])
        b = work["b"] + d
        rss = work["ee"] - 2 * d @ work["r"] + d @ work["G"] @ d
        Q = max(rss + b @ S @ b, 1e-300)
        logdet_H = 2 * np.sum(np.log(np.abs(np.diag(factor[0]))))
        rank_S, logdet_S = self.logdet_penalty(sp)
        if self.known_scale:
            phi = 1.0
            value = Q / 2
        else:
            n_free = max(self.n - (self.p - rank_S), 1)
            phi = Q / n_free
            value = n_free / 2 * (1 + np.log(2 * np.pi * phi))
        value += 0.5 * (logdet_H - logdet_S)
        H_inv = linalg.cho_solve(factor, np.eye(self.p))
        grad = np.zeros(len(sp))
        for i, term in enumerate(self.terms):
            cols = term.columns + self.offset_idx
            S_pinv = _penalty_pinv(self.term_penalty(i, sp), term.rank)
            H_inv_block = H_inv[np.ix_(cols, cols)]
            for j in self.term_penalties[i]:
                S_j = self.penalties[j][1]
                grad[j] = (
                    0.5
                    * sp[j]
                    * (
                        b[cols] @ S_j @ b[cols] / phi
                        + np.sum(H_inv_block * S_j)
                        - np.sum(S_pinv * S_j)
                    )
                )
        return float(value), grad, b

    def run_perf(self, sp: np.ndarray, max_iter: int, tol: float) -> tuple:
        """Performance iteration: alternate IRLS steps and REML for their working model.

        Each step forms the working weights and residuals at the current
        coefficients, computes the cross products of the working model in one
        pass over the data, and estimates the smoothing parameters of the
        working model by minimizing its REML criterion, which does not need
        the data again. The new coefficients are the penalized least squares
        fit of the working model, halved towards the previous ones if they
        increase the penalized deviance at the new smoothing parameters.
        """
        free = ~self.fixed
        intercept, beta = self.unstandardized(self._coef)
        b = np.concatenate([[intercept], beta]) if self.fit_intercept else beta
        old, eta = self.penalized_deviance(b, sp)
        converged = False
        n_iter = 0
        for n_iter in range(1, max_iter + 1):
            mu = self.link.inverse(eta)
            W = self.fisher_weights(eta)
            e = (self.y - mu) / self.link.inverse_derivative(eta)
            We = W * e
            r = self.X.transpose_matvec(We)
            if self.fit_intercept:
                r = np.concatenate([[We.sum()], r])
            work = {
                "G": _safe_sandwich_dot(self.X, W, intercept=self.fit_intercept),
                "r": r,
                "ee": float(We @ e),
                "b": b,
            }
            rho = np.log(sp)

            def objective(rho_free, work=work, rho=rho):
                full = rho.copy()
                full[free] = rho_free
                value, grad, _ = self.working_reml(full, work)
                return value, grad[free]

            if free.any():
                result = optimize.minimize(
                    objective,
                    rho[free],
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(_LOG_SP_MIN, _LOG_SP_MAX)] * int(free.sum()),
                    options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
                )
                rho[free] = result.x
            sp = self.with_fixed(np.exp(rho))
            _, _, b_new = self.working_reml(rho, work)
            if b_new is None:
                break
            # Step halving at the new smoothing parameters.
            current, _ = self.penalized_deviance(b, sp)
            new, eta_new = self.penalized_deviance(b_new, sp)
            for _ in range(20):
                if new <= current + 1e-10 * abs(current):
                    break
                b_new = (b + b_new) / 2
                new, eta_new = self.penalized_deviance(b_new, sp)
            b, eta = b_new, eta_new
            change = abs(new - old)
            old = new
            if change <= tol * 1e-1 * (abs(new) + 1):
                converged = True
                break
        intercept = b[0] if self.fit_intercept else 0.0
        self._coef = self.standardized(intercept, b[self.offset_idx :])
        return sp, self.fit(sp), n_iter, converged

    def run(self, coef: np.ndarray) -> dict:
        model = self.model
        self._coef = coef
        estimate = model.smoothing == "reml" and not self.fixed.all()
        n_outer = 0
        converged = True
        if estimate and model.optimizer == "perf":
            if (
                self.lower_bounds is not None
                or self.upper_bounds is not None
                or self.A_ineq is not None
            ):
                raise ValueError(
                    "optimizer='perf' does not support bounds or monotonic constraints."
                )
            sp, state, n_outer, converged = self.run_perf(
                self.initial_sp(), model.max_outer_iter, model.outer_tol
            )
        elif estimate:
            sp = self.initial_sp()
            sp, state, n_efs, converged = self.run_efs(
                sp, model.max_outer_iter, model.outer_tol
            )
            n_outer += n_efs
            if model.optimizer == "bfgs":
                sp, state, n_bfgs, converged = self.run_bfgs(
                    sp, model.max_outer_iter, model.outer_tol
                )
                n_outer += n_bfgs
        else:
            sp = self.fixed_values
            state = self.fit(sp)

        # The reported dispersion, which also enters the covariance matrices, is
        # Fletcher's estimate, also when the smoothing parameters were estimated
        # with the dispersion profiled out of the REML criterion.
        phi = self.fixed_scale(state)
        H_inv, F = state["H_inv"], state["F"]
        terms = []
        pos = 0
        for t in self.terms:
            t = copy.copy(t)
            n_pen = len(t.penalties)
            t.sp = [float(v) for v in sp[pos : pos + n_pen]]
            t.edf = float(np.sum(state["edf"][t.columns + self.offset_idx]))
            pos += n_pen
            terms.append(t)
        return {
            "intercept": state["intercept"] if self.fit_intercept else 0.0,
            "coef": state["beta"],
            "sp": np.asarray(sp, dtype=float),
            "scale": phi,
            "edf": state["edf"],
            "reml": state["reml"],
            "n_outer_iter": n_outer,
            "converged": converged,
            "Vp": phi * H_inv,
            "Ve": phi * H_inv @ F @ H_inv,
            "S": state["S"],
            "F": F,
            "mu": state["mu"],
            "terms": terms,
        }

    def fixed_scale(self, state: dict) -> float:
        """Fletcher's (2012) estimate of the dispersion."""
        if self.known_scale:
            return 1.0
        mu, y, w = state["mu"], self.y, self.weights
        variance = self.family.unit_variance(mu)
        dof = self.n - np.sum(state["edf"])
        pearson = np.sum(w * (y - mu) ** 2 / variance) / dof
        # Fletcher (2012); for the Gaussian family this is RSS / (n - edf).
        s = self.family.unit_variance_derivative(mu) * (y - mu) / variance
        s_bar = np.sum(s[w > 0]) / self.n
        return float(pearson / (1 + s_bar))


# Linear algebra helpers


def _sym_inverse(H: np.ndarray) -> np.ndarray:
    H = (H + H.T) / 2
    try:
        c, low = linalg.cho_factor(H)
        return linalg.cho_solve((c, low), np.eye(H.shape[0]))
    except linalg.LinAlgError:
        return linalg.pinvh(H)


def _range_basis(penalties: list[np.ndarray], rank: int) -> np.ndarray:
    # Orthonormal basis of the joint range space of the penalties.
    total = sum(S / np.linalg.norm(S) for S in penalties)
    _, vectors = np.linalg.eigh((total + total.T) / 2)
    return vectors[:, ::-1][:, :rank]


def _logdet_weighted_sum(matrices: list[np.ndarray], weights: np.ndarray) -> float:
    """Compute `log det(sum_j w_j M_j)` for a positive definite weighted sum.

    Computing eigenvalues of the sum loses relative accuracy in its small
    eigenvalues when the weighted terms differ by many orders of magnitude, as
    they do for smoothing parameters near their bounds. This makes the REML
    criterion noisy. Instead, split off the directions in which the largest
    term dominates the sum of all others. In a basis ``[R, N]`` of those
    directions and their complement, the sum is ``[[A, B], [B', C]]`` and its
    log determinant ``log det A + log det C + log det(I - C^{-1} B' A^{-1} B)``.
    After scaling by the dominant term, ``A`` is well conditioned; ``C`` is a
    weighted sum of the same form, handled recursively; the last term is a
    small correction. This is the idea of the stable reparameterization of
    Wood (2011, section 3.1).
    """
    r = matrices[0].shape[0]
    if r == 0:
        return 0.0
    sizes = np.array([w * np.linalg.norm(M) for w, M in zip(weights, matrices)])
    k = int(np.argmax(sizes))
    rest = sizes.sum() - sizes[k]
    values, vectors = np.linalg.eigh((matrices[k] + matrices[k].T) / 2)
    # Eigenvalues at the level of rounding errors belong to the null space of
    # M_k; multiplied by a large weight, their errors would swamp the others.
    values[np.abs(values) <= 8 * r * np.finfo(float).eps * values.max()] = 0.0
    dominant = weights[k] * values > rest
    if not dominant.any():
        return _logdet_scaled(sum(w * M for w, M in zip(weights, matrices)))
    R, N = vectors[:, dominant], vectors[:, ~dominant]
    D = weights[k] * values[dominant]
    others = [j for j in range(len(matrices)) if j != k]

    # A = D^(1/2) (I + E) D^(1/2) with ||E|| <= 1.
    root = np.sqrt(D)
    A_scaled = np.eye(len(D))
    for j in others:
        A_scaled += weights[j] * (R.T @ matrices[j] @ R) / np.outer(root, root)
    L_A = linalg.cholesky(A_scaled, lower=True)
    logdet = float(np.sum(np.log(D)) + 2 * np.sum(np.log(np.diag(L_A))))
    if N.shape[1] == 0:
        return logdet

    # M_k does not couple R and N, and restricted to N it is diagonal.
    sub = [N.T @ M @ N for M in matrices]
    sub[k] = np.diag(values[~dominant])
    logdet += _logdet_weighted_sum(sub, weights)
    B = sum(weights[j] * (R.T @ matrices[j] @ N) for j in others)
    if np.all(B == 0):
        return logdet
    # B' A^{-1} B = W' W.
    W = linalg.solve_triangular(L_A, B / root[:, None], lower=True)
    C = sum(w * M for w, M in zip(weights, sub))
    d = np.sqrt(np.diag(C))
    try:
        L_C = linalg.cholesky(C / np.outer(d, d), lower=True)
    except linalg.LinAlgError:
        return _logdet_scaled(sum(w * M for w, M in zip(weights, matrices)))
    Z = linalg.solve_triangular(L_C, (W / d[None, :]).T, lower=True)
    shrink = np.linalg.svd(Z, compute_uv=False) ** 2
    return logdet + float(np.sum(np.log1p(-np.minimum(shrink, 1 - 1e-15))))


def _logdet_scaled(S: np.ndarray) -> float:
    # Log determinant of a positive definite matrix by a Cholesky factorization
    # after symmetric diagonal scaling.
    S = (S + S.T) / 2
    d = np.sqrt(np.diag(S))
    try:
        L = linalg.cholesky(S / np.outer(d, d), lower=True)
    except linalg.LinAlgError:
        values = np.linalg.eigvalsh(S)
        return float(np.sum(np.log(values[values > 0])))
    return float(2 * np.sum(np.log(d)) + 2 * np.sum(np.log(np.diag(L))))


def _penalty_pinv(S: np.ndarray, rank: int) -> np.ndarray:
    values, vectors = np.linalg.eigh((S + S.T) / 2)
    values, vectors = values[::-1][:rank], vectors[:, ::-1][:, :rank]
    values = np.maximum(values, values.max() * 1e-14 if len(values) else 0)
    return (vectors / values) @ vectors.T


def _matmat(X, V: np.ndarray) -> np.ndarray:
    # X @ V for a tabmat matrix X and a dense two-dimensional V.
    if isinstance(X, tm.SplitMatrix):
        out = np.zeros((X.shape[0], V.shape[1]))
        for matrix, indices in zip(X.matrices, X.indices):
            out += _matmat(matrix, V[indices])
        return out
    if isinstance(X, tm.CategoricalMatrix):
        # Row i of a one-hot matrix times V is the row of V of observation i's
        # level. A dropped first level and missing values (code -1) give zero
        # rows, which we point to an appended row of zeros.
        codes = X.indices - 1 if X.drop_first else X.indices
        codes = np.where(codes < 0, V.shape[0], codes)
        return np.vstack([V, np.zeros((1, V.shape[1]))])[codes]
    return np.asarray(X.matvec(np.ascontiguousarray(V))).reshape(X.shape[0], -1)


def _row_quadratic_forms(X, A: np.ndarray, intercept: bool) -> np.ndarray:
    """Return `x_i' A x_i` for the rows `x_i` of `[1, X]` (or `X`) and a symmetric A.

    One-hot (categorical) parts of X are not expanded: their contributions are
    entries of A, and of the product of the other columns with A, at the level
    of each row. The rows are processed in chunks to bound the memory.
    """
    offset = int(intercept)
    if isinstance(X, tm.SplitMatrix):
        parts = list(zip(X.matrices, X.indices))
    else:
        parts = [(X, np.arange(X.shape[1]))]
    dense, categorical = [], []
    for matrix, columns in parts:
        columns = np.asarray(columns, dtype=np.intp) + offset
        if isinstance(matrix, tm.CategoricalMatrix):
            # A dropped first level and missing values (code -1) have no column.
            codes = matrix.indices - 1 if matrix.drop_first else matrix.indices
            categorical.append((columns, codes))
        elif isinstance(matrix, tm.DenseMatrix):
            # The underlying array, whose row slices are views.
            dense.append((columns, np.asarray(matrix.toarray())))
        else:
            dense.append((columns, matrix))
    # Order the columns of A as [intercept, dense columns, one-hot columns], so
    # that the product with the dense columns is a contiguous block.
    dense_columns = np.concatenate(
        [np.zeros(offset, dtype=np.intp)] + [columns for columns, _ in dense]
    )
    order = np.concatenate([dense_columns] + [columns for columns, _ in categorical])
    position = np.empty(A.shape[0], dtype=np.intp)
    position[order] = np.arange(len(order))
    A_rows = A[np.ix_(dense_columns, order)]
    n = X.shape[0]
    chunk = max(1, (1 << 25) // (8 * A.shape[0]))
    out = np.empty(n)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        rows = np.arange(stop - start)
        # Y = D A[dense columns] for the dense columns D of the chunk, including
        # the intercept as a column of ones. Row slices of dense arrays are
        # views, which matrix products accept without copying.
        blocks = []
        first = offset
        for _, matrix in dense:
            if isinstance(matrix, np.ndarray):
                block = matrix[start:stop]
            else:
                block = np.asarray(matrix[start:stop].toarray())
            blocks.append((first, block))
            first += block.shape[1]
        if blocks:
            first, block = blocks[0]
            Y = block @ A_rows[first : first + block.shape[1]]
            for first, block in blocks[1:]:
                Y += block @ A_rows[first : first + block.shape[1]]
        else:
            Y = np.zeros((stop - start, len(order)))
        if offset:
            Y += A_rows[0]
        h = Y[:, 0].copy() if offset else np.zeros(stop - start)
        for first, block in blocks:
            h += np.einsum("ij,ij->i", Y[:, first : first + block.shape[1]], block)
        levels = []
        for columns, codes in categorical:
            code = codes[start:stop]
            valid = code >= 0
            column = columns[np.where(valid, code, 0)]
            levels.append((column, valid))
            h += 2 * np.where(valid, Y[rows, position[column]], 0.0)
        for k, (column_k, valid_k) in enumerate(levels):
            for m, (column_m, valid_m) in enumerate(levels[k:], start=k):
                both = valid_k & valid_m
                weight = 1.0 if m == k else 2.0
                h += weight * np.where(both, A[column_k, column_m], 0.0)
        out[start:stop] = h
    return out


class _LogLikelihood:
    """Log likelihood as a function of the fitted means and the dispersion.

    Prior weights are precision weights: the variance of observation `i` is
    `phi * V(mu_i) / w_i`. For families with known dispersion, they multiply the
    log densities. For the normal, inverse Gaussian and gamma families,
    the dependence on the dispersion goes through the deviance and a few
    precomputed sums, so evaluating the log likelihood for many values of
    `phi` (when profiling the dispersion) is cheap. Observations with zero weight
    are left out.
    """

    def __init__(self, family, y: np.ndarray, weights: np.ndarray):
        if isinstance(family, TweedieDistribution):
            special_cases: dict[float, Any] = {
                0: NormalDistribution,
                2: GammaDistribution,
                3: InverseGaussianDistribution,
            }
            if family.power in special_cases:
                family = special_cases[family.power]()
        self.weighted = None if np.all(weights > 0) else weights > 0
        if self.weighted is not None:
            y, weights = y[self.weighted], weights[self.weighted]
        self.family, self.y, self.weights = family, y, weights
        n = len(y)
        self.scale_in_closed_form = isinstance(
            family, (NormalDistribution, InverseGaussianDistribution)
        )
        if isinstance(family, NormalDistribution):
            self.constant = 0.5 * np.sum(np.log(weights)) - 0.5 * n * np.log(2 * np.pi)
        elif isinstance(family, InverseGaussianDistribution):
            self.constant = (
                0.5 * np.sum(np.log(weights))
                - 1.5 * np.sum(np.log(y))
                - 0.5 * n * np.log(2 * np.pi)
            )
        elif isinstance(family, GammaDistribution):
            self.unique_weights, self.weight_counts = np.unique(
                weights, return_counts=True
            )
            self.constant = -np.sum(np.log(y))
        elif isinstance(family, PoissonDistribution) or (
            isinstance(family, TweedieDistribution) and family.power == 1
        ):
            self.constant = -np.sum(weights * special.gammaln(y + 1))

    def __call__(self, mu: np.ndarray, deviance: float, phi: float) -> float:
        family, y, w = self.family, self.y, self.weights
        if self.weighted is not None:
            mu = mu[self.weighted]
        if self.scale_in_closed_form:
            return float(
                self.constant - 0.5 * len(y) * np.log(phi) - deviance / (2 * phi)
            )
        if isinstance(family, GammaDistribution):
            # With nu = w / phi, the log density of observation i is
            # nu log(nu) - nu - log Gamma(nu) - log(y) - nu d_i / 2, with d_i
            # its unit deviance.
            nu = self.unique_weights / phi
            per_weight = nu * np.log(nu) - nu - special.gammaln(nu)
            return float(
                self.weight_counts @ per_weight - deviance / (2 * phi) + self.constant
            )
        if isinstance(family, PoissonDistribution) or (
            isinstance(family, TweedieDistribution) and family.power == 1
        ):
            return float(np.sum(w * (special.xlogy(y, mu) - mu)) + self.constant)
        if isinstance(family, BinomialDistribution):
            mu = np.clip(mu, 1e-300, 1 - 1e-16)
            return float(np.sum(w * (y * np.log(mu) + (1 - y) * np.log1p(-mu))))
        if not _has_known_dispersion(family) and np.allclose(w, w[0]):
            return float(
                family.log_likelihood(y, mu, sample_weight=None, dispersion=phi / w[0])
            )
        if isinstance(family, TweedieDistribution):
            return self._weighted_tweedie(mu, phi)
        return float(family.log_likelihood(y, mu, sample_weight=w, dispersion=phi))

    def _weighted_tweedie(self, mu: np.ndarray, phi: float) -> float:
        # If Y is Tweedie with mean mu and dispersion phi / w, then c Y is Tweedie
        # with mean c mu and dispersion c^(2 - p) phi / w. With c = (w / w0)^(1 / (2 -
        # p)), all observations have the dispersion phi / w0, and one vectorized
        # call suffices. The density of positive observations changes by the factor c.
        family, y, w = self.family, self.y, self.weights
        log_w = np.log(w)
        center = (log_w.min() + log_w.max()) / 2
        log_c = (log_w - center) / (2 - family.power)
        if np.max(np.abs(log_c)) < 200:
            c = np.exp(log_c)
            ll = family.log_likelihood(
                c * y, c * mu, sample_weight=None, dispersion=phi / np.exp(center)
            )
            return float(ll + np.sum(log_c[y > 0]))
        # The rescaled observations could overflow for powers close to two.
        return float(
            sum(
                family.log_likelihood(
                    y[w == v], mu[w == v], sample_weight=None, dispersion=phi / v
                )
                for v in np.unique(w)
            )
        )


__all__ = ["GeneralizedAdditiveRegressor"]
