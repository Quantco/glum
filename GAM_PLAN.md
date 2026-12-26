# Generalized additive models in glum

This plan describes how to add generalized additive models (GAMs) to glum: smooth terms in formulas, one smoothing parameter per smooth chosen automatically, and inference that accounts for the penalty. It starts with a survey of existing GAM implementations in R and Python and what glum can learn from them.

Effort: S = days, M = one to two weeks, L = more.

## Status

Implemented on the `gam` branch: items 1, 3 to 11. Item 2 turned out to be unnecessary, and item 12 is open. Where the implementation departs from the plan:

- **Smoothing parameter estimation (item 7).** EFS alone stops a few percent away from the REML optimum for non-Gaussian families (and mgcv's EFS often stops even earlier). `GeneralizedAdditiveRegressor` therefore starts with EFS and then minimizes the exact Laplace-approximate REML criterion with L-BFGS-B and analytic gradients (`optimizer="bfgs"`, the default; `optimizer="efs"` skips the second step). This matches mgcv's default Newton REML: the REML scores agree to about 1e-3, mostly much closer, and for all fixtures the criterion is at least as low as mgcv's. As in mgcv, the criterion uses the observed information (which differs from the Fisher information for non-canonical links), the dispersion is profiled out, and prior weights are precision weights. `Vp`, `edf` and the reported scale (Fletcher's estimate) use the Fisher information.
- **Item 2.** The Fisher information at the solution is recomputed with one sandwich product, so the solvers did not need to change.
- **Item 1.** `covariance_matrix(penalized=True)` exists for GLMs, but the default still ignores the penalty (with a warning that now mentions the option) rather than going through a deprecation cycle. For GLMs, the dispersion is the Pearson estimate with the effective degrees of freedom and glum's frequency weights; pass `dispersion` to reproduce mgcv's Fletcher estimate.
- **Public helper (item 3).** It is `glum.basis_and_penalty`, not `glum.smooth.basis_and_penalty`.
- **Tensor products (item 9).** `te()` includes mgcv's reparameterization of non-cyclic margins (`np = TRUE`), so the model matrix matches mgcv's. `ti()` and `t2()` are not implemented.
- **P-values (item 10).** They are in `smooth_table()` rather than `coef_table()`. Fully penalized smooths (random effects, cyclic smooths, `select = TRUE`) use mgcv's `reTest` (Wood 2013b), and all probabilities use Imhof's method instead of Davies' algorithm.
- **Random slopes** (`s(g, x, bs="re")`) work but are not yet compared with mgcv. Polars data frames work but are not tested.
- What is left is described under [Remaining work](#remaining-work).

## Summary

| # | Change | Impact | Effort | Risk | Phase |
|---|---|---|---|---|---|
| 1 | Penalized covariance and effective degrees of freedom for any `P2` | High (also helps ridge GLMs) | S | Low | 0 |
| 2 | Expose the final Hessian from the IRLS solvers | Prerequisite | S | Low | 0 |
| 3 | Smooth bases and penalties (`ps`, `cr`, `cc`) with identifiability constraints | Very high | M | Medium | 1 |
| 4 | `s()` formula term and block-diagonal penalty assembly | Very high | M | Medium | 1 |
| 5 | `GeneralizedAdditiveRegressor` with fixed smoothing parameters | High | S to M | Low | 1 |
| 6 | Term-wise predictions with confidence bands (`partial_effect`) | High | S | Low | 1 |
| 7 | Automatic smoothing parameters via the extended Fellner-Schall (EFS) method | Very high | M | Medium | 2 |
| 8 | Random-effect smooths (`s(g, bs="re")`) and factor-by smooths | High | S to M | Low to medium | 2 |
| 9 | Tensor product smooths (`te()`) | Medium to high | M | Medium | 3 |
| 10 | Approximate p-values for smooth terms | Medium | M | Medium | 3 |
| 11 | Term selection by null-space shrinkage | Medium | S to M | Low | 3 |
| 12 | Large-data paths (matrix-free traces, discretized covariates) | Medium | L | High | 3 |

Suggested order of pull requests:

1. PR 1: items 1 and 2. They are useful on their own and remove the "covariance matrix will be incorrect" warning for penalized models.
2. PR 2: item 3, the basis and penalty builders as a standalone module with a small public API, tested against mgcv.
3. PR 3: items 4, 5 and 6. Fixed smoothing parameters only. Release as experimental.
4. PR 4: item 7. This is what makes it a GAM library rather than a spline helper.
5. PR 5: item 8.
6. Phase 3 items as demand appears.

Phases 0 to 2 take roughly five to eight weeks for one person.

## Prior art

### R

**mgcv** (Simon Wood) is the reference implementation and what users will compare against. The current version is 1.9-4 (November 2025).

- Smooths are penalized regression splines declared in formulas: `s()`, `te()`, `ti()`, `t2()`. There are many bases, including thin plate regression splines (the default), cubic regression splines (`cr`), cyclic (`cc`), P-splines (`ps`), random effects (`re`), Markov random fields and soap film smooths.
- Smoothing parameters are selected by GCV, UBRE/AIC, REML (the default in recent versions), ML or NCV. The default optimizer is a Newton method on the REML/LAML criterion with exact derivatives (Wood 2011, Wood, Pya and Säfken 2016). `optimizer = "efs"` selects the extended Fellner-Schall method of Wood and Fasiolo (2017), tuned by `efs.lspmax` (default 15) and `efs.tol` (default 0.1) in `gam.control`.
- Identifiability constraints are absorbed into the basis by a QR reparameterization, so each smooth sums to zero over the data.
- Inference uses the Bayesian posterior covariance `Vb`, effective degrees of freedom per smooth, and approximate p-values for smooth terms (Wood 2013).
- `select = TRUE` adds a penalty on each smooth's null space so whole terms can be shrunk to zero.
- **`bam()`** is the large-data variant. With `method = "fREML"` and `discrete = TRUE`, it discretizes covariates marginally, computes the cross products on the compressed representation and parallelizes in C (`nthreads`). Wood, Li, Shaddick and Augustin (2017) fit about 10 million observations on a desktop. This is glum's natural competitor for "fast GAMs on big data".

**scam** (Pya) fits shape-constrained additive models (monotone, convex) with reparameterized P-spline bases and supports `optimizer = "efs"`. Relevant because glum already has `monotonic_constraints`.

**gamsel** (Chouldechova and Hastie) uses an overlapping group lasso so that each term is selected as zero, linear or nonlinear, and fits the whole regularization path glmnet-style for Gaussian and binomial families. It shows how glum's L1 machinery could later be combined with smooths.

**gam** (Hastie) uses backfitting and is mostly of historical interest. **gamm4** and **brms** fit GAMs as mixed models (lme4 and Stan). **gratia** provides plotting and diagnostics for mgcv fits, which shows what users expect from a fitted GAM object.

### Python

**pyGAM** (Apache 2.0) is the best-known Python GAM library. It was quiet for several years but had four releases in 2025 (0.10.0 to 0.12.0).

- Terms are composed in Python rather than parsed from formulas: `s(0) + s(1) + f(2) + te(3, 4) + l(5)`.
- Each term carries one or more `lam` values. Selection is `gridsearch` over the Cartesian product of per-term grids, scored by GCV, UBRE, AIC or AICc. The default grid is `np.logspace(-3, 3, 11)`. The cost grows exponentially with the number of smooths, which is the main weakness glum can fix.
- There is no REML-based selection.

**statsmodels `GLMGam`** supports `BSplines` and `CyclicCubicSplines` smoothers with one penalty weight per smooth. `select_penweight` minimizes an information criterion and `select_penweight_kfold` uses cross-validation. The documentation marks it as experimental, with full test coverage only for Gaussian and Poisson families without offset or exposure, and warns that some inherited methods ignore the penalty.

**H2O GAM** (JVM, with Python and R clients) supports cubic regression splines, thin plate splines and monotone I-splines through `gam_columns`, `num_knots` and `bs`. The smoothing parameter per term (`scale`) is set by the user or by a hyperparameter grid search. It is marked experimental.

**gamfit** is a newer Rust engine with Python bindings, an `s(x) + group(site)` formula syntax, REML/LAML smoothing selection, tensor products and several location-scale families. It is licensed AGPL-3.0, so glum (BSD-3) cannot borrow its code. **mgcv_rust** and **NAMpy** are younger projects that also claim mgcv-style REML. I have not checked their accuracy.

**InterpretML's Explainable Boosting Machine** is an additive model fitted by cyclic gradient boosting of shallow trees, with automatic pairwise interactions. It is popular for interpretable ML but has no penalties, no smoothing parameters and no likelihood-based inference, so it is a different approach to the same goal.

**Basis-only tools.** formulaic provides `bs()`, `cr()`/`cs()` and `cc()` as stateful transforms. Its `cr` and `cc` follow patsy, which was written to match mgcv. scikit-learn's `SplineTransformer` produces B-spline bases without penalties. glum already works with formulaic's `bs()` through tabmat, and Matt Mills' post linked from `docs/tutorials/penalized_splines` shows how to fit P-splines in glum today by building `P2` by hand.

### What this means for glum

- The formula `s()` term with one penalty block per term is the API everyone uses. Users will expect `s(x, k=10, bs="cr")` to look and behave like mgcv.
- Python has no fast, maintained, permissively licensed GAM with automatic per-term smoothing selection that scales to millions of rows. pyGAM's grid search does not scale with the number of smooths. statsmodels is experimental. H2O needs a JVM. gamfit is AGPL. glum's solvers and tabmat's handling of categoricals and sparse columns are a good fit for that gap.
- EFS is the pragmatic algorithm. It needs only the Hessian glum already builds, it is an option in mgcv and scam, and it can be implemented as an outer loop around the existing solver. Newton REML with exact derivatives can come later or not at all.
- `bam(discrete = TRUE)` is the benchmark for large data, and gamsel shows a natural path to sparse GAMs later.

## What glum has today

- `P2` accepts a full positive semi-definite matrix (`setup_p2`, `src/glum/_glm.py:3338`). `_update_hessian` adds it to the Hessian (`src/glum/_solvers.py:474`). Standardization rescales a 2D `P2` correctly when `scale_predictors=False` (`src/glum/_utils.py`).
- The objective is `1/(2 sum(s)) * deviance + 1/2 * alpha * (1 - l1_ratio) * w' P2 w`. In mgcv's convention (penalized deviance `D + sum_j lambda_j b' S_j b`), this means `alpha * P2 = (1 / sum(s)) * sum_j lambda_j S_j`. In the convention of Wood and Fasiolo (log-likelihood minus `1/2 b' S_lambda b`), it is `alpha * P2 = (phi / sum(s)) * S_lambda`. The plan uses the latter internally and converts at the boundary.
- Formulas are materialized by tabmat through formulaic, with `context` support. `X.model_spec.structure` maps terms to columns, and `_formula.py` already uses that mapping and the `bs()` encoder state for `monotonic_constraints`.
- tabmat stores numeric columns as dense or sparse depending on `sparse_threshold` (0.1 by default). A B-spline basis has at most `degree + 1` nonzeros per row, so bases with more than about 40 columns are stored sparse automatically.
- `covariance_matrix` warns that penalized models give incorrect results (`src/glum/_glm.py:1589`), and the dispersion and small-sample corrections use `X.shape[1] + fit_intercept` degrees of freedom.
- For formulas, `P1` and `P2` must already have the expanded shape. The non-formula path expands categorical penalties (`expand_categorical_penalties`), and there is a "Maybe TODO" for formulas at `src/glum/_glm.py:2057`.

## Phase 0: Prerequisites

### 1. Penalized covariance and effective degrees of freedom

**Problem.** A GAM's standard errors come from the penalized information matrix. glum ignores the penalty and warns. The same gap affects every ridge-penalized GLM.

**Change.**

- Let `H = X' W X / phi` with Fisher (expected) weights `W = s * (dmu/deta)^2 / V(mu)`, and `S = (sum(s) / phi) * alpha * P2` on the same scale, with zeros for the intercept. mgcv uses Fisher weights here even for non-canonical links such as Gamma or Tweedie with a log link.
- Bayesian covariance: `Vb = (H + S)^{-1}`. Frequentist covariance: `Ve = (H + S)^{-1} H (H + S)^{-1}`.
- Effective degrees of freedom: `edf = diag((H + S)^{-1} H)`, summed per term. Total `edf` replaces `X.shape[1] + fit_intercept` in the dispersion estimate and in the small-sample corrections.
- Dispersion: to match mgcv, use Fletcher's (2012) estimator for non-Gaussian families, the Pearson statistic over `n - edf` divided by `1 + mean(V'(mu) (y - mu) / V(mu))` (the mean ignores prior weights). For the Gaussian family this is the RSS over `n - edf`.
- Add `covariance_matrix(..., penalized=...)`, defaulting to `True` for GAMs. For GLMs, keep the current default for one release with a deprecation warning, so existing results do not change silently. Robust and clustered versions use the sandwich with `(H + S)^{-1}` as the bread.
- Store `edf_` (per coefficient) after fitting. `aic`, `aicc` and `bic` use the total edf when the model has smooths.
- Only `l1_ratio == 0` is supported. With L1, raise as today.

**Tests.** Ridge GLM against a closed-form Gaussian solution. Agreement with mgcv's `Vp`, `Ve`, `edf` and scale for the `fixed` fits in `tests/glm/gam_reference` (`test_gam_reference.py` already checks the formulas above against them to 1e-7). Unchanged results when `alpha=0`.

### 2. Expose the final Hessian

**Problem.** EFS and item 1 need `X' W X` at the solution. `irls-cd` and `irls-ls` build it every iteration, but it is discarded.

**Change.** Return the last data Hessian (without `P2`) from `_irls_solver` and keep it on the estimator under a private attribute when a flag is set. Recompute it with `X.sandwich(W)` for other solvers. The extra cost is one O(n K²) sandwich product at most.

## Phase 1: Smooth terms with fixed smoothing parameters

### 3. Bases and penalties

**Change.** A new module `src/glum/_smooth.py` with one class per basis. Each computes its state (knots) from training data, builds the basis for any data and returns the penalty matrices and the null-space dimension.

- **P-splines (`bs="ps"`, default).** B-spline basis on equally spaced knots, with an order-`m` difference penalty `D' D` on the coefficients (Eilers and Marx 1996). Defaults `k=10`, cubic, `m=2`, as in mgcv's `ps`. Cheap, banded penalty, and consecutive coefficients are ordered, so `monotonic_constraints` works as it does for `bs()`. mgcv's construction is exactly scipy's `BSpline.design_matrix` on `k + degree + 1` equally spaced knots, after widening the covariate range by 0.1% on each side (verified in `test_gam_reference.py`).
- **Cubic regression splines (`bs="cr"`) and cyclic (`bs="cc"`).** Penalty equal to the integrated squared second derivative. formulaic's `cubic_spline(x, df=k)` already reproduces mgcv's raw `cr` basis with `k = 10` to about 1e-14, knot placement included, and `cubic_spline(x, df=k - 1, cyclic=True)` reproduces `cc` (verified in `test_gam_reference.py`). Reuse it and add only the penalty matrices (mgcv's `smooth.construct.cr.smooth.spec`), which the `raw.S` entries of the basis fixtures pin down.
- **Identifiability.** By default, apply mgcv's sum-to-zero constraint `1' B b = 0` by reparameterization. The constraint is unweighted even when the fit has prior weights: `C = colMeans(B)`. Take the complete QR decomposition of `C'`, let `Z = Q[:, 1:]`, use `B Z` as the basis and `Z' S Z` as the penalty. numpy's QR gives mgcv's `Z` exactly, signs included. Store `Z` in the state. A `constraint="none"` option exists for models without an intercept.
- **Monotonic constraints under reparameterization.** Map `A_ineq` to `A_ineq Z` for constrained P-splines. `_build_monotonic_constraints` already treats a dropped first column as an implicit zero, so the constraint on the first difference changes accordingly.
- **Extrapolation.** Decide per basis and document it. Match mgcv's behavior for each basis (check `Predict.matrix` for `ps`, `cr` and `cc`), and check what formulaic's `bs()` does outside the boundary knots for each `extrapolation` setting.
- **Public API.** `glum.smooth.basis_and_penalty(x, bs="ps", k=10, ...) -> (basis, penalty)` for users of the array interface, who can then pass `P2` themselves. This also documents what the formula term does.

**Tests.** Basis and penalty against mgcv's `smoothCon(..., absorb.cons=TRUE)` for `ps`, `cr` and `cc` on fixed knots. Stateful behavior: prediction on new data uses training knots. Pickling.

### 4. `s()` formula term and penalty assembly

**Change.**

- Register `s` (and later `te`) as formulaic stateful transforms through the formula `context` that glum already passes to `tm.from_formula`. The transform stores knots, `Z`, the basis type and the penalty inputs in its encoder state.
- After materialization, walk `X.model_spec.structure` (as `_resolve_monotonic_constraints_from_model_spec` does) to build a list of `SmoothTerm(name, columns, penalties, null_space_dim, lambda)`.
- Build `P2` as a sparse block-diagonal matrix: `sum_j lambda_j S_j` on each smooth block plus the user's `alpha * P2` on non-smooth columns. Parametric terms are unpenalized by default, as in mgcv. Check that a sparse 2D `P2` works with dense `X` in `setup_p2`, and densify it if not (K is small in this regime).
- Interactions such as `s(x):C(g)` come in item 8. Raise a clear error until then.
- Name collisions: a data column called `s` would shadow the transform. Check how formulaic resolves names and document `glum.s` as the fallback.

**Tests.** Column mapping with several smooths, parametric terms and categoricals. `P2` equals a hand-built block-diagonal matrix. Predictions on new data match a refit with the stored state.

### 5. `GeneralizedAdditiveRegressor`

**Change.** A new estimator subclassing `GeneralizedLinearRegressorBase`, rather than new options on `GeneralizedLinearRegressor`:

```python
model = GeneralizedAdditiveRegressor(
    family="poisson",
    formula="y ~ s(age) + s(income, k=20, bs='cr') + C(region)",
    smoothing="reml",   # "reml" (item 7) or "fixed" (uses lam given in each s())
    alpha=0.0,          # optional ridge on parametric terms
)
model.fit(df)
model.smooth_terms_     # name, columns, lambda, edf per smooth
model.covariance_matrix()
```

Reasons for a separate class: the meaning of `alpha` changes, the smoothing parameters are fitted attributes, and several GLM options do not combine well with automatic smoothing. Refuse `alpha_search`, `l1_ratio > 0` on smooth columns, `scale_predictors=True` (which would penalize scaled coefficients) and use with `GeneralizedLinearRegressorCV`. Support `sample_weight`, `offset`, bounds and `monotonic_constraints` on `ps` smooths. Restrict the solver to `irls-cd` and `irls-ls`, which build the Hessian that item 7 needs.

In this phase, only `smoothing="fixed"` is available.

### 6. `partial_effect`

**Change.** `partial_effect(X, term)` returns the contribution of one smooth on new data (`B_j b_j`) and its standard error (`sqrt(diag(B_j Vb_jj B_j'))`). An option includes the intercept's uncertainty, as mgcv's `seWithMean` does. No plotting in glum. The tutorial shows plotting with matplotlib.

**Docs.** Replace the external link in `docs/tutorials/penalized_splines` with a tutorial: fixed-`lam` P-splines, comparison to an unpenalized `bs()` fit, partial effects with bands.

## Phase 2: Automatic smoothing parameters

### 7. Extended Fellner-Schall smoothing selection

**Problem.** One `alpha` scales the whole penalty. A GAM needs one `lambda_j` per smooth, chosen by a criterion. Grid search grows exponentially with the number of smooths.

**Algorithm** (Wood and Fasiolo 2017), as an outer loop around the existing solver:

1. Start from `lambda_j` chosen so that the penalty and data Hessian blocks have similar traces (mgcv's initial heuristic).
2. Fit with `P2` assembled from the current `lambda` (warm-started from the last coefficients).
3. Take `H = X' W X / phi` at the solution (item 2) and the Cholesky factor of `H + S_lambda`.
4. Update each smoothing parameter:
   `lambda_j <- lambda_j * (tr(S_lambda^- S_j) - tr((H + S_lambda)^{-1} S_j)) / (b' S_j b)`.
   When each block has a single penalty, `tr(S_lambda^- S_j) = rank(S_j) / lambda_j`, so only the diagonal blocks of `(H + S_lambda)^{-1}` are needed.
5. For families with unknown dispersion, update `phi`. For the Gaussian family, mgcv's REML estimate is the RSS over `n - edf`.
6. Limit each step to a change of at most `e^5` in `lambda_j`, keep `log(lambda_j) <= 15` (as mgcv's `efs.lspmax`), and halve the step if the Laplace-approximate REML (LAML) score decreases.
7. Stop when the LAML change over three iterations is below a tolerance (mgcv's `efs.tol = 0.1`) or after `max_outer_iter`.

LAML is `-D/(2 phi) - b' S_lambda b / 2 + log|S_lambda|_+ / 2 - log|H + S_lambda| / 2 + const` plus the family's saturated log-likelihood terms. `log|S_lambda|_+` comes from the eigenvalues of each block, computed once per basis. The score is stored as `reml_score_` for model comparison.

**Notes.**

- Each outer iteration is a warm-started glum fit plus one O(K³) Cholesky factorization. mgcv typically needs 5 to 20 outer iterations. The cost is dominated by the sandwich products for large n and by the factorization for K in the thousands.
- An interleaved variant (one smoothing update per IRLS iteration, as in `bam`'s performance iteration) is faster but can fail to converge. Leave it as a later option.
- Use Fisher (expected) information, as mgcv does for `Vp`. For the Gaussian family, the update is at its fixed point at mgcv's Newton REML solution, which `test_gam_reference.py` checks. For other families, mgcv's Newton REML also differentiates the weights with respect to `lambda`, so its solution differs from the EFS fixed point by a few percent. Compare glum's EFS with mgcv's `reml_efs` fits for those families.
- Active bounds or monotonic constraints violate the assumptions of the update. In this phase, allow them with a warning and treat active constraints as equalities when computing traces. scam's approach is the reference for doing this properly.

**Tests.** All `fit_*` fixtures in `tests/glm/gam_reference`: against `reml_newton` for the Gaussian family and Tweedie, against `reml_efs` otherwise. `lambda` within a few percent, edf and fitted values close. A smooth whose truth is linear goes to the `log(lambda)` cap without failing. Convergence with 1, 5 and 20 smooths.

### 8. Random effects and factor-by smooths

**Change.**

- `s(g, bs="re")`: a categorical column with an identity penalty. EFS on an identity penalty is the classic Fellner-Schall update for a variance component, so this gives REML variance estimates for random intercepts. tabmat's `CategoricalMatrix` keeps it cheap. Item 9 in `PLAN.md` (exact elimination of categorical blocks) makes it scale to high cardinality.
- `s(x, by=g)` or `s(x):C(g)`: one smooth per level of `g`, each with its own `lambda` (mgcv's `by`), or with a shared `lambda` via an `id` argument. `_group_columns_by_factor` already groups interaction columns by level.
- Random slopes `s(g, x, bs="re")` come later.

**Tests.** Against mgcv and against `lme4` variance components for Gaussian random intercepts.

## Phase 3: Later

### 9. Tensor product smooths

formulaic's interaction `bs(x):bs(z)` already produces the row-wise Kronecker product of two bases. `te(x, z)` adds penalties `S_x ⊗ I` and `I ⊗ S_z`, with two smoothing parameters per term. EFS then needs `tr(S_lambda^- S_j)` with overlapping penalties, computed from a stable generalized inverse of each block (Wood 2011, appendix). `ti()` removes the main effects.

### 10. Approximate p-values for smooth terms

The test of Wood (2013) uses a rank-`r` pseudo-inverse of `Vb_jj`, with `r` based on the term's edf. Add it to `coef_table` as one row per smooth.

### 11. Term selection by null-space shrinkage

Add a second penalty on each smooth's null space (mgcv `select = TRUE`, the "double penalty") so EFS can shrink whole terms to zero. A gamsel-style L1 variant on smooth groups would need group penalties, which glum does not have.

### 12. Large data

- Matrix-free fits (`irls-cg`, item 3 in `PLAN.md`) do not produce `(H + S)^{-1}`. The traces in EFS can be estimated with Hutchinson's stochastic trace estimator and CG solves.
- Marginal discretization of smooth covariates (Wood et al. 2017) would need a new tabmat matrix type that computes sandwich products on binned values. Benchmark against `bam(discrete = TRUE)` before starting.

## Remaining work

Ordered by priority. Tier 1 should be done before the estimator stops being experimental. Tier 2 brings it closer to mgcv's feature set. Tier 3 is for later, depending on demand.

| # | Item | Tier | Effort |
|---|---|---|---|
| R1 | Inference with active monotonic constraints or bounds | 1 | S to M |
| R2 | Tests for parametric terms | 1 | S |
| R3 | Shared smoothing parameters (`id`) | 1 | S |
| R4 | Test coverage and API review | 1 | S |
| R5 | Smoothing parameter uncertainty (`Vc`) and corrected AIC | 2 | M |
| R6 | `ti()` and `t2()` | 2 | S |
| R7 | Thin plate regression splines | 2 | M |
| R8 | ML, GCV and UBRE | 2 | S to M |
| R9 | Large data | 3 | L |
| R10 | L1 penalties together with smooths | 3 | M to L |
| R11 | Extended families, diagnostics and conveniences | 3 | S each |

### R1. Inference with active constraints

With `monotonic_constraints` or bounds, the coefficients respect the constraints, but the REML criterion, `edf`, `Vp` and the smooth tests treat the solution as unconstrained. Where a constraint is active, for example a flat stretch of a monotone smooth, this overstates the effective degrees of freedom and the standard errors, and it can pull the smoothing parameter in the wrong direction.

The fix suggested in item 7 is to treat active constraints as equalities. At the solution, collect the rows of `A` with `A b` equal to `b_ineq` within a tolerance, take a basis `N` of their null space, and compute `H`, `log|H|`, the traces and `Vp` in the reduced coordinates `N' H N`, mapping back with `N (N' H N)^{-1} N'`. The active set can change between outer iterations, which makes the REML criterion only piecewise smooth, so the optimizer should fall back to EFS steps when the active set changes. scam's reparameterization (monotone P-splines through cumulative sums of exponentiated coefficients) handles this properly but changes the model, so it is a separate option rather than a fix.

Tests: an equality-constrained fit written as a reparameterized unconstrained model must give the same `edf`, `Vp` and REML score. A monotone truth with an active constraint must give `edf` below the unconstrained fit's.

### R2. Tests for parametric terms

mgcv's `summary.gam` and `anova.gam` report a Wald test per parametric term (all levels of a factor together), with `Vp` and, when the scale is estimated, an F reference distribution with `n - edf` residual degrees of freedom. glum already has `wald_test(terms=...)` and `term_names_`, so this is a thin layer, either a `parametric_table()` or one `summary()` returning both tables. Also decide whether `coef_table` should use t rather than normal reference distributions when the scale is estimated, as mgcv does. Fixtures: add `p.table` and `pTerms.table` to `generate.R`, with a case that has a numeric linear term and a factor.

### R3. Shared smoothing parameters (`id`)

`s(x1, id=1) + s(x2, id=1)` and, more commonly, `s(x, by=g, id=1)` give several smooths one smoothing parameter, which is how mgcv fits many similar curves without one smoothing parameter per curve. Implementation: a map from penalties to parameters (many to one) used by `total_penalty`, the REML gradient (sum the terms of the members) and the EFS update (sum numerators and denominators). mgcv also gives the members the same basis, with knots from the pooled covariate values, which needs the transforms of one `id` group to share state. Fixture: `s(x1, by=g2, id=1)`.

### R4. Test coverage and API review

- A fixture for random slopes (`s(g, x, bs="re")`), which work but are not compared with mgcv.
- Tests with polars data frames (they work in a manual check), weights with `te()`, `by` with a numeric variable, and `smoothing="fixed"` with `te()` given per-margin smoothing parameters.
- Settle the public surface before removing the experimental label: whether to export `SmoothTerm`, the names of `sp_`, `edf_`, `smooth_table()` and `partial_effect()`, and the default basis (`ps`, while mgcv uses `tp`).
- sklearn's `check_estimator` cannot run, because the estimator needs a data frame and a formula. Document this rather than work around it.

### R5. Smoothing parameter uncertainty and corrected AIC

`Vp` conditions on the estimated smoothing parameters. Wood, Pya and Säfken (2016) add the uncertainty of `rho = log(sp)`: `Vc = Vp + J V_rho J' + V''`, where `J = d b / d rho` has columns `-sp_j H^{-1} S_j b` (already computed in the REML gradient), `V_rho` is the inverse Hessian of the REML criterion in `rho` (by finite differences of the analytic gradient, one inner fit per smoothing parameter), and `V''` accounts for the dependence of the Cholesky factor of `H` on `rho`. Port mgcv's `vcorr` for that last term to match exactly; the `reml_newton` fixtures already contain `Vc`. From `Vc` follow `edf2` and mgcv's corrected AIC (Wood, Pya and Säfken 2016, section 5), which replaces the current edf-based AIC. Offer `unconditional=True` in `covariance_matrix` and `partial_effect`, as mgcv's `predict` and `plot` do. This matters most for smooths close to their null space, where `Vp` gives bands that are too narrow.

### R6. `ti()` and `t2()`

`ti(x, z)` is the interaction part of a tensor product, for models like `s(x) + s(z) + ti(x, z)`. It applies the sum-to-zero constraint to each margin before forming the Kronecker product, and adds no overall constraint (mgcv's `mc` argument). This is a small change to the `te()` transform. Fixture: `s(x1) + s(x2) + ti(x1, x2)`. `t2()` (Wood, Scheipl and Faraway 2013) builds tensor products with non-overlapping penalties, which mainly matters for mixed-model software, so it has lower priority.

### R7. Thin plate regression splines

mgcv's default basis (`bs="tp"`) is the truncated eigen-decomposition of the thin plate spline kernel at the unique covariate values (Wood 2003). It is isotropic in several covariates (`s(x, z)`), which `te()` is not, and needs no knot placement. The construction: kernel matrix `E` (n_u by n_u for n_u unique points), polynomial null space `T`, the leading `k` eigenvectors of `E` via a partial eigensolver, then the constraint `T' delta = 0`; the penalty is diagonal in that basis. Prediction keeps the knots (the unique points) and the transformation in the transform state. mgcv uses a random subsample of 2000 knots when there are more unique points, drawn with R's random number generator, so glum can only match mgcv exactly for at most 2000 unique points; for more, it should use its own subsample and document it. Eigenvector signs change the coefficients but not the fits. The shrinkage variants `ts` and `cs` (a small penalty on the null space) are cheap to add afterwards.

### R8. ML, GCV and UBRE

- `smoothing="ml"`: maximum likelihood (Laplace approximation) instead of REML. Unlike REML, it does not integrate out the unpenalized coefficients, so ML scores can be compared across models with different parametric terms, for likelihood ratio tests. It changes the determinant terms of the criterion (Wood 2011, section 2), and the existing gradient and optimizer carry over.
- `smoothing="gcv"` and `"ubre"`: `n D / (n - gamma tau)^2` and `D / n - phi + 2 gamma phi tau / n` with `tau` the total edf and mgcv's `gamma` factor (values above 1 give smoother fits). The gradient needs `d tau / d rho_j = -sp_j tr(H^{-1} S_j H^{-1} F)` plus weight-derivative terms for non-Gaussian families. These criteria are mainly for parity with older analyses; REML is the better default (Wood 2011).

Fixtures: add `method = "ML"` and `method = "GCV.Cp"` fits to `generate.R`.

### R9. Large data

Today a Poisson fit with 1 million rows, three smooths and a 50-level random effect (87 coefficients) takes 4.9 seconds with `optimizer="efs"` and 7.6 seconds with the default, at 1.5 GB peak memory. Each REML evaluation costs one inner fit, one or two `O(n p^2)` sandwich products (two for non-canonical links), `p` matrix-vector products for the leverages and `O(p^3)` dense linear algebra. Roughly in order of value:

1. **Large random effects.** A random effect with thousands of levels makes `H` dense and large, and the `O(p^3)` steps dominate. Its block of `H` is diagonal, so the Schur complement gives `log|H|`, the traces and the diagonal of `H^{-1}` at the cost of the other coefficients only. This is item 9 of `PLAN.md` (exact elimination of categorical blocks). The leverage computation should also use a Cholesky factor instead of an eigen-decomposition when `p` is large.
2. **Cheaper outer iterations.** Looser inner tolerances while the smoothing parameters are far from converged, and fewer full evaluations in the L-BFGS line search. mgcv's performance iteration (one smoothing parameter update per IRLS step on the working model) is much faster but can fail to converge, so at most an option.
3. **Discretization** (Wood et al. 2017). Bin each smooth covariate to a few hundred values, so that a smooth's columns are a small dense basis indexed by bin. Cross products then reduce to weighted bin-by-bin counts, which tabmat already computes for categorical matrices, times small dense matrices. This needs a new tabmat matrix type and is the key to `bam(discrete = TRUE)` speeds. It approximates the covariates, so it should be opt-in.
4. **Stochastic traces.** For `p` in the tens of thousands, Hutchinson's estimator with conjugate gradient solves replaces `H^{-1}`, together with a matrix-free inner solver (item 3 of `PLAN.md`).

Benchmark against mgcv's `gam` and `bam(discrete = TRUE)` and pyGAM before starting on 3 or 4.

### R10. L1 penalties together with smooths

Smooths and an L1 penalty on parametric columns cannot be combined today. The Laplace approximation behind REML is not defined for coefficients set exactly to zero. Options:

1. Choose `alpha` by cross-validation and estimate the smoothing parameters by REML at each `alpha`, in a `GeneralizedAdditiveRegressorCV`. Expensive but well-defined.
2. Alternate between an L1 fit for given smoothing parameters and REML updates conditional on the active set (the nonzero coefficients). Cheaper, but the criterion jumps when the active set changes.
3. gamsel-style selection of whole smooths needs group penalties, which glum does not have; `select=True` already shrinks whole smooths to zero through REML.

Option 1 is the safest first step. This is open question 4 below.

### R11. Smaller items

- **Extended families:** estimate the negative binomial `theta` and the Tweedie power with the smoothing parameters (mgcv's `nb()` and `tw()`), as extra parameters of the outer optimizer.
- **Ridge on parametric columns:** estimate `alpha` by REML like a smoothing parameter (mgcv's `paraPen`) instead of fixing it.
- **Diagnostics:** mgcv's basis dimension check (`k.check`) and `concurvity()`.
- **Conveniences:** a helper that evaluates `partial_effect` on a grid over a covariate's range, and partial effects for parametric terms. Plotting stays with the user, since glum has no plotting dependency.

## Validation

- `tests/glm/gam_reference/generate.R` produces reference values with mgcv 1.9-4 (bases, penalties, coefficients, `sp`, edf, `Vp`, `Ve`, scale, REML criterion, term predictions with standard errors) for P-spline, cubic, cyclic, random-effect, factor-by and tensor product smooths across five families. The fixtures are checked in, so CI does not need R. Its README documents the conventions.
- `tests/glm/test_gam.py`, `tests/glm/test_smooth.py` and `tests/glm/test_penalized_covariance.py` compare the implementation with all fixtures: bases and penalties, model matrices, fixed-`sp` fits, covariances, edf, scale, REML criteria and estimates, term predictions and the smooth table.
- `tests/glm/test_gam_reference.py` verifies, with the GLM alone: fixed-`sp` fits match mgcv to about 1e-13 when fitted as a GLM with `P2 = sum_j sp_j S_j / sum(w)`; the formulas for `Vp`, `Ve`, edf and scale; the constraint absorption; the P-spline basis; formulaic's `cr` and `cc` bases; and the EFS fixed point at mgcv's REML solutions.
- With REML, compare `sp` within a few percent and fitted values more tightly. Smooths at the upper bound of `sp` (such as `s(x3)`) are compared on edf and fitted values only.
- Benchmarks in `glum_benchmarks`: n from 1e5 to 1e7, 5 to 20 smooths, with and without a high-cardinality random effect. Compare with mgcv `gam` and `bam(discrete = TRUE)`, pyGAM and statsmodels `GLMGam`.

## Open questions

- A separate class or `GeneralizedLinearRegressor(smoothing=...)`? This plan recommends the class.
- Whether glum or tabmat should own the smooth transforms. Basis code arguably belongs with tabmat's formula materializer, but the penalties are a modeling concept. Start in glum and move bases later if other tabmat users want them.
- The default basis: `ps` is simpler and supports monotonicity, `cr` matches more mgcv examples, and mgcv's default is thin plate splines (`tp`), which this plan does not cover. Pick `ps` and document the difference.
- How smooths should combine with L1 on parametric columns under automatic smoothing (an alternating scheme, or refusing it).

## References

- Chouldechova, A. and Hastie, T. (2015). Generalized additive model selection. arXiv:1506.03850.
- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science 11(2).
- Pya, N. and Wood, S. N. (2015). Shape constrained additive models. Statistics and Computing 25.
- Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric generalized linear models. JRSS B 73(1).
- Wood, S. N. (2013). On p-values for smooth components of an extended generalized additive model. Biometrika 100(1).
- Wood, S. N. (2017). Generalized Additive Models: An Introduction with R, 2nd ed. CRC Press.
- Wood, S. N. and Fasiolo, M. (2017). A generalized Fellner-Schall method for smoothing parameter optimization with application to Tweedie location, scale and shape models. Biometrics 73(4).
- Wood, S. N., Li, Z., Shaddick, G. and Augustin, N. H. (2017). Generalized additive models for gigadata: modelling the UK black smoke network daily data. JASA 112(519).
- Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models. JASA 111(516).
- mgcv `gam.control` documentation: https://search.r-project.org/CRAN/refmans/mgcv/html/gam.control.html
- mgcv `bam` documentation: https://search.r-project.org/CRAN/refmans/mgcv/html/bam.html
- pyGAM documentation: https://pygam.readthedocs.io/en/stable/
- statsmodels GAM documentation: https://www.statsmodels.org/stable/gam.html
- H2O GAM documentation: https://docs.h2o.ai/h2o/latest-stable/h2o-docs/data-science/gam.html
- formulaic spline encoding: https://matthewwardrop.github.io/formulaic/guides/splines/
- gamfit (Rust GAM engine): https://docs.rs/crate/gam/latest
- Matt Mills, Penalized splines using glum: http://statmills.com/2023-11-20-Penalized_Splines_Using_glum/
