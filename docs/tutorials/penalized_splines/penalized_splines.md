# Generalized Additive Models and Penalized Splines

A generalized additive model (GAM) replaces some of the linear terms of a GLM with smooth functions of the covariates:

$$
g(\mathbb{E}[y_i]) = \beta_0 + f_1(x_{i1}) + f_2(x_{i2}) + \dots + \text{parametric terms}.
$$

Each smooth $f_j$ is a spline with many coefficients and a penalty on its wiggliness, $\lambda_j \beta_j' S_j \beta_j$. The smoothing parameters $\lambda_j$ trade off fit against smoothness. [`GeneralizedAdditiveRegressor`][glum.GeneralizedAdditiveRegressor] estimates them by restricted maximum likelihood (REML), so that you do not need to tune one penalty per term by cross-validation.

The bases, penalties, identifiability constraints and smoothing parameter scale follow R's [mgcv](https://cran.r-project.org/package=mgcv). For the same data and model, glum reproduces mgcv's coefficients, smoothing parameters, effective degrees of freedom, covariance matrices and smooth term p-values. The test suite compares them against fixtures generated with mgcv.

## Simulated insurance claims

We simulate claim counts with a nonlinear effect of the driver's age (high for young drivers, with a bump for older drivers), a seasonal effect that wraps around at the end of the year, region effects and varying exposure.

```python
import numpy as np
import pandas as pd

from glum import GeneralizedAdditiveRegressor

rng = np.random.default_rng(42)
n = 20_000
regions = [f"r{i}" for i in range(12)]
region_effect = dict(zip(regions, rng.normal(0, 0.3, len(regions))))
df = pd.DataFrame(
    {
        "age": rng.uniform(18, 85, n),
        "season": rng.uniform(0, 1, n),
        "region": pd.Categorical(rng.choice(regions, n)),
        "exposure": rng.uniform(0.1, 1, n),
    }
)


def true_age_effect(age):
    return 0.8 * np.exp(-((age - 18) / 8)) + 0.3 * np.exp(-(((age - 75) / 10) ** 2))


def true_season_effect(season):
    return 0.25 * np.cos(2 * np.pi * season)


eta = (
    -2.0
    + true_age_effect(df["age"])
    + true_season_effect(df["season"])
    + df["region"].map(region_effect).astype(float)
)
df["claims"] = rng.poisson(df["exposure"] * np.exp(eta))
print(df.head())
```

```text
         age    season region  exposure  claims
0  61.138963  0.362762     r3  0.195703       0
1  73.125028  0.503789    r10  0.490316       0
2  47.708751  0.021579    r10  0.626455       0
3  33.224994  0.224174     r1  0.992201       0
4  55.157181  0.463655     r9  0.878845       0
```

## Fitting a GAM

Smooth terms go into the formula:

- `s(age, k=20)` is a P-spline (B-splines with a difference penalty, Eilers and Marx, 1996) with 20 basis functions. One of them is absorbed by the constraint that the smooth sums to zero over the data, which makes it identifiable next to the intercept.
- `s(season, bs='cc')` is a cyclic cubic regression spline, whose value and first two derivatives match at both ends of the range.
- `s(region, bs='re')` is a random effect: one coefficient per region with a ridge penalty. Its smoothing parameter is the ratio of the residual variance to the variance of the region effects.

Other options are `bs='cr'` (cubic regression splines), `by=` (one smooth per level of a factor, or a varying coefficient), `select=True` (an extra penalty that can shrink a whole term to zero) and `te(x, z)` for tensor product smooths of several covariates. Parametric terms, such as `C(vehicle_brand)`, can be mixed in as usual.

```python
model = GeneralizedAdditiveRegressor(
    formula="claims ~ s(age, k=20) + s(season, bs='cc') + s(region, bs='re')",
    family="poisson",
)
model.fit(df, offset=np.log(df["exposure"]))
print(model.smooth_table())
```

```text
                 edf     ref_df        chi2       p_value           sp  n_coef
term
s(age)      4.480350   5.508712   49.307243  7.140544e-09  4696.904543      19
s(season)   3.110341   8.000000   36.138729  1.233691e-08  1277.416314       8
s(region)  10.348526  11.000000  148.429620  0.000000e+00     8.830258      12
```

The smooth table is the one of mgcv's `summary.gam`. `edf` is the effective degrees of freedom of each term: the age smooth uses about 4.5 of its 19 coefficients. `sp` is the estimated smoothing parameter. The p-values test whether a term is zero (Wood, 2013a, 2013b). They are approximate, and somewhat too small, because they ignore the uncertainty of the smoothing parameters.

## Term-wise effects with confidence bands

[`partial_effect`][glum.GeneralizedAdditiveRegressor.partial_effect] returns the contribution of one smooth to the linear predictor and its standard error from the Bayesian posterior covariance matrix (Wood, 2017, section 6.10). Averaged across the function, the bands have close to nominal coverage (Nychka, 1988). Since the smooth sums to zero over the data, we compare it with the true effect centered in the same way.

```python
grid = pd.DataFrame({"age": [18, 20, 25, 35, 50, 65, 75, 85], "season": 0.0, "region": "r0"})
effect = model.partial_effect(grid, "s(age)")
effect["lower"] = effect["fit"] - 1.96 * effect["se"]
effect["upper"] = effect["fit"] + 1.96 * effect["se"]
centered_truth = true_age_effect(grid["age"]) - true_age_effect(df["age"]).mean()
effect["truth"] = centered_truth.to_numpy()
print(effect.set_index(grid["age"]).round(3))
```

```text
       fit     se  lower  upper  truth
age
18   0.459  0.085  0.293  0.626  0.632
20   0.381  0.063  0.257  0.504  0.455
25   0.192  0.044  0.107  0.278  0.165
35  -0.053  0.044 -0.140  0.034 -0.073
50  -0.167  0.045 -0.255 -0.078 -0.153
65  -0.015  0.044 -0.101  0.071 -0.056
75   0.087  0.044  0.001  0.173  0.132
85  -0.051  0.098 -0.243  0.141 -0.058
```

The penalty pulls the estimate towards a straight line where data are sparse or the function is steep, here at age 18.

For the random effect, the smoothing parameter gives the standard deviation of the region effects, as mgcv's `gam.vcomp` does:

```python
sd = np.sqrt(model.scale_ / model.smooth_terms_[2].sp[0])
print(f"region standard deviation: {sd:.3f} (true value 0.3)")
```

```text
region standard deviation: 0.337 (true value 0.3)
```

The usual GLM methods work as well. [`coef_table`][glum.GeneralizedLinearRegressor.coef_table] uses the Bayesian covariance matrix, and the information criteria use the effective degrees of freedom.

## Fixed smoothing parameters

With `smoothing="fixed"`, the smoothing parameters are given through `sp`, as a list or a mapping from term labels to values. They are on mgcv's scale, so values can be copied between the two. A smoothing parameter can also be fixed in the formula, e.g. `s(age, sp=100)`, while the others are estimated.

```python
fixed = GeneralizedAdditiveRegressor(
    formula="claims ~ s(age, k=20) + s(season, bs='cc') + s(region, bs='re')",
    family="poisson",
    smoothing="fixed",
    sp={"s(age)": 1e4, "s(season)": 1.0, "s(region)": 10.0},
).fit(df, offset=np.log(df["exposure"]))
print(fixed.smooth_table()[["edf", "sp"]])
```

```text
                 edf       sp
term
s(age)      3.761199  10000.0
s(season)   7.951028      1.0
s(region)  10.269526     10.0
```

## Penalized splines with `GeneralizedLinearRegressor`

[`basis_and_penalty`][glum.basis_and_penalty] returns the basis and penalty matrix of a smooth for an array. They can be used with [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor], e.g. to combine a spline with L1 penalties on other features. The model above's age smooth corresponds to `P2 = sp * S / n` with `alpha=1` (glum divides the deviance by the sum of the weights). [`covariance_matrix(penalized=True)`][glum.GeneralizedLinearRegressor.covariance_matrix] accounts for the penalty in the standard errors.

```python
from glum import GeneralizedLinearRegressor, basis_and_penalty

X, S = basis_and_penalty(df["age"].to_numpy(), bs="ps", k=20)
glm = GeneralizedLinearRegressor(
    family="poisson", alpha=1, P2=model.smooth_terms_[0].sp[0] * S / len(df)
)
glm.fit(X, df["claims"], offset=np.log(df["exposure"]))
vcov = glm.covariance_matrix(
    X, df["claims"], offset=np.log(df["exposure"]), penalized=True
)
print(X.shape, np.sqrt(np.diag(vcov))[:4].round(4))
```

```text
(20000, 19) [0.0236 0.0637 0.0333 0.0409]
```

See also [Matt Mills' post](http://statmills.com/2023-11-20-Penalized_Splines_Using_glum/) on building P-splines for glum by hand.

## References

- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science 11(2), 89-121.
- Nychka, D. (1988). Bayesian confidence intervals for smoothing splines. Journal of the American Statistical Association 83(404), 1134-1143.
- Wood, S. N. (2013a). On p-values for smooth components of an extended generalized additive model. Biometrika 100(1), 221-228.
- Wood, S. N. (2013b). A simple test for random effects in regression models. Biometrika 100(4), 1005-1010.
- Wood, S. N. (2017). Generalized Additive Models: An Introduction with R, 2nd ed. CRC Press.
- Wood, S. N. and Fasiolo, M. (2017). A generalized Fellner-Schall method for smoothing parameter optimization with application to Tweedie location, scale and shape models. Biometrics 73(4), 1071-1081.
