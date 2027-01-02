# mgcv reference results for GAMs

Ground truth from R's mgcv for `GeneralizedAdditiveRegressor`. `test_gam_reference.py` checks the conventions below against glum's `P2` machinery, and `test_gam.py` and `test_smooth.py` compare the GAM implementation with the same fixtures.

## Regenerating

From the repository root:

```sh
pixi exec --spec r-base --spec r-mgcv --spec r-jsonlite \
  Rscript tests/glm/gam_reference/generate.R
```

The output is deterministic: rerunning produces byte-identical files. The fixtures were generated with R 4.6.2 and mgcv 1.9-4 (recorded in each file's `meta`).

## Files

- `data.csv`: 200 rows shared by all fits. Covariates `x1`, `x2`, `x3`, `xc` (uniform on [0, 1]), factors `g` (8 levels) and `g2` (3 levels), `exposure`, prior weights `w`, and one response column per case. The truth for `x3` is linear, so its smoothing parameter should go to the upper bound under REML.
- `newdata.csv`: 25 rows used for predictions.
- `basis_*.json.gz`: output of `smoothCon` on the first 100 rows of `data.csv` for `ps` (k=10), `ps` (k=20, m=c(3,1)), `cr` (k=10) and `cc` (k=10). Each has the knots, the raw basis and penalty (`raw`), the basis and penalty after absorbing the sum-to-zero constraint (`absorbed`), the scaled penalty that `gam()` uses (`scaled`), and the bases evaluated on `newdata.csv` and on four points outside the training range (`extrapolation_x`).
- `fit_*.json.gz`: one model per file, with up to three fits in `fits`:
  - `fixed`: smoothing parameters fixed at `fixed_sp`, with the model matrix.
  - `reml_newton`: `method = "REML"`, mgcv's default Newton optimizer.
  - `reml_efs`: `method = "REML"`, `optimizer = "efs"` (extended Fellner-Schall).

  Each fit has coefficients, `sp`, `scale`, deviance, the REML or GCV criterion, per-coefficient and per-smooth edf, `Vp`, the linear predictor, the `summary()` smooth table and term-wise predictions with standard errors on `newdata.csv`. `fixed` and `reml_newton` also have `Ve` (and `Vc` for REML). The smooth table comes from `summary.gam`, which uses the R factor of the weighted model matrix (`X'WX`), Wood's (2013a) test for smooths with a null space and `reTest` (Wood 2013b) for fully penalized ones (random effects, cyclic smooths, `select = TRUE`); the `fit_re2_*` cases have two random effects, which exercises the second branch of `reTest`. The smooth structure (column ranges, penalties `S`, ranks, knots) does not depend on the smoothing parameters and is stored once per file in `smooths`.
- `vcomp_re.json.gz`: `gam.vcomp` variance components for the random-effect models.

| File | Formula | Family |
|---|---|---|
| `fit_gaussian` | `s(x1, bs="ps") + s(x2, bs="cr") + s(x3, bs="ps")`, weights `w` | Gaussian |
| `fit_poisson` | same smooths `+ offset(log(exposure))` | Poisson |
| `fit_binomial` | `s(x1, bs="ps") + s(xc, bs="cc")` | binomial |
| `fit_gamma` | `s(x1, bs="ps") + s(x2, bs="cr")`, weights `w` | Gamma, log link |
| `fit_tweedie` | `s(x1, bs="ps") + s(x2, bs="cr")` | Tweedie, p = 1.5, log link |
| `fit_re_gaussian`, `fit_re_poisson` | `s(x1, bs="ps") + s(g, bs="re")` | Gaussian, Poisson |
| `fit_re2_gaussian`, `fit_re2_poisson` | `s(x1, bs="ps") + s(g, bs="re") + s(g2, bs="re")` | Gaussian, Poisson |
| `fit_by_gaussian` | `g2 + s(x1, bs="ps", by=g2)` | Gaussian |
| `fit_te_gaussian` | `te(x1, x2, bs="ps", k=c(6, 6))` | Gaussian |
| `fit_select_gaussian` | as `fit_gaussian`, with `select = TRUE` | Gaussian |
| `fit_overlap_gaussian` | `s(x1, bs="ps") + s(x2, bs="ps") + te(x1, x2, bs="ps", k=c(5, 5))` | Gaussian |
| `fit_overlap_poisson` | `s(x1, bs="cr") + te(x1, x2)`, offset `log(exposure)` | Poisson |
| `fit_overlap_by_gaussian` | `g2 + s(x1, bs="ps") + s(x1, bs="ps", by=g2)` | Gaussian |

JSON matrices are row-major lists of rows. Indices such as `first_para` are 1-based and inclusive, as in R.

## Conventions

All of these are checked in `tests/glm/test_gam_reference.py`.

**Penalty scaling.** With fixed smoothing parameters, mgcv minimizes the weighted deviance plus `sum_j sp_j b' S_j b`, where `S_j` is the stored (scaled, constraint-absorbed) penalty. glum minimizes `deviance / (2 sum(w)) + alpha / 2 * b' P2 b`. With `alpha = 1`, the two agree when `P2 = sum_j sp_j S_j / sum(w)`. Fitting the model matrix this way with `fit_intercept=False` reproduces mgcv's coefficients to about 1e-13 for all families.

**Covariance and edf.** With Fisher weights `W = w * (dmu/deta)^2 / V(mu)` and `F = X' W X`:

- `Vp = (F + S)^{-1} * scale`
- `Ve = (F + S)^{-1} F (F + S)^{-1} * scale`
- `edf = diag((F + S)^{-1} F)`

This holds for the non-canonical Gamma and Tweedie log links too: mgcv uses expected, not observed, information here.

**Scale.** For fixed smoothing parameters, mgcv uses Fletcher's (2012) estimator: the Pearson statistic divided by `n - sum(edf)`, then by `1 + mean(V'(mu) (y - mu) / V(mu))`. The mean ignores prior weights. For the Gaussian family this is the residual sum of squares over `n - sum(edf)`, which is also the REML scale estimate.

**Sum-to-zero constraint.** The constraint is unweighted, even when the fit has prior weights: `C = colMeans(X_raw)`. With `Q` from numpy's complete QR decomposition of `C'`, `Z = Q[:, 1:]` gives `X_absorbed = X_raw @ Z` and `S_absorbed = Z' S_raw Z`. The signs agree with mgcv, with no flips needed.

**P-splines.** `bs = "ps"` with `m = c(m1, m2)` is a B-spline basis of degree `m1 + 1` (scipy's `BSpline.design_matrix` with the stored knots) and the penalty `D' D` with `D` the order-`m2` difference matrix. The knots are equally spaced. The covariate range is widened by 0.1% on each side and split into `k - m1 - 1` intervals, with `m1 + 1` extra knots beyond each end.

**Cubic regression and cyclic splines.** formulaic's `cubic_spline(x, df=k)` reproduces mgcv's raw `cr` basis with `k = 10` to about 1e-14, including the knot placement. `cubic_spline(x, df=k - 1, cyclic=True)` reproduces mgcv's `cc` basis with `k = 10`. Only the penalty matrices need to be implemented.

**Gaussian REML.** At mgcv's Newton REML solution, the extended Fellner-Schall update is at its fixed point: for each smooth with a single penalty, `rank_j - sp_j tr((F + S)^{-1} S_j) = sp_j b' S_j b / scale`. The exception is a smooth whose smoothing parameter is going to the upper bound (`s(x3)`).

## Using the REML fits

- For the Gaussian family, mgcv's Newton and EFS fits agree closely, except for `s(x3)`, which goes to the upper bound and stops at a different large value under each optimizer. Compare edf and fitted values for that term, not `sp`.
- For other families, mgcv's Newton REML differentiates the weights with respect to the smoothing parameters, which EFS does not. An EFS implementation in glum should be compared with `reml_efs`. Agreement to within a few percent in `sp` is realistic, and closer agreement in edf and fitted values.
- For Tweedie, mgcv's EFS ends at a worse REML criterion than Newton (331.99 against 329.35). Treat `reml_newton` as the reference there.
