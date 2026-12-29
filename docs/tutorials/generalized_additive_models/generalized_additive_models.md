# Generalized Additive Models

This tutorial shows how to fit a generalized additive model (GAM) with [`GeneralizedAdditiveRegressor`][glum.GeneralizedAdditiveRegressor], read its output, and plot the estimated effects. We start with a short introduction to GAMs.

## What is a GAM?

A GLM relates the expected outcome to a linear function of the covariates:

$$
g(\mathbb{E}[y_i]) = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \dots
$$

Each covariate has a single slope, so its effect is a straight line on the scale of the link function $g$. Real effects are often curved. Claim frequency, for example, falls steeply with age for young drivers and rises again for older ones. In a GLM, you can capture this by transforming the covariate with age bands, polynomials or splines, but then you have to decide how many bands or knots to use. With too few you miss the shape, and with too many you fit noise.

A GAM replaces the linear terms with smooth functions that are learned from the data:

$$
g(\mathbb{E}[y_i]) = \beta_0 + f_1(x_{i1}) + f_2(x_{i2}) + \dots
$$

Each smooth $f_j$ is a weighted sum of $k$ fixed *basis functions*, such as B-splines, which are small bumps spread over the range of the covariate. To estimate $f_j$, we estimate its $k$ weights, so a GAM is a GLM with many columns.

With that many columns, $f_j$ could follow every random fluctuation in the data. To prevent this, the fit minimizes the deviance plus $\lambda_j$ times a measure of how wiggly $f_j$ is. The *smoothing parameter* $\lambda_j$ controls the strength of this penalty. If it is small, the curve can be wiggly. If it is very large, we get the simplest curve that the penalty allows, which is a straight line for the default splines.

You do not have to tune $\lambda_j$ yourself. `GeneralizedAdditiveRegressor` estimates one smoothing parameter per smooth (or several, for smooths of more than one covariate) by *restricted maximum likelihood* (REML). REML treats the penalty as a prior that favors smooth curves over wiggly ones, and picks the $\lambda_j$ under which the observed data are most likely. All smoothing parameters are estimated jointly. A grid search with cross-validation becomes impractical for this once there are more than one or two of them.

Because of the penalty, a smooth uses fewer degrees of freedom than it has coefficients. Its *effective degrees of freedom* (edf) measure how complex the fitted curve is. A straight line has an edf of 1. If the edf is close to the number of coefficients, the penalty barely constrains the curve.

The model is additive on the link scale, so you can plot the effect of each covariate as a curve while holding the other covariates fixed.

You could shift a smooth up by a constant and the intercept down by the same amount without changing the model. To rule this out, each smooth is constrained to average to zero over the data. The estimated curves therefore show deviations from the average effect, and a smooth with $k$ basis functions has $k - 1$ coefficients.

The standard errors are Bayesian: they come from the posterior distribution of the coefficients given the penalty. The resulting 95% confidence bands cover the true curve about 95% of the time on average over the range of the covariate, but not necessarily at every single point (Nychka, 1988).

`GeneralizedAdditiveRegressor` follows the conventions of R's [mgcv](https://cran.r-project.org/package=mgcv) package. The formula syntax, the bases and the scale of the smoothing parameters are the same, so you can compare results between the two.

## Simulated insurance claims

We simulate a portfolio of insurance policies so that we can compare the estimates with the true effects. The claim count of each policy depends on:

- the driver's age, with a high claim rate for young drivers and a bump for older drivers
- the time of the year, with a seasonal pattern that wraps around from December to January
- the location of the policyholder, with a high claim rate around a city in the northeast and a low one in the southwest
- the vehicle manufacturer, which is one of 20, each with its own random effect (some have far more policies than others)
- the exposure, which is the fraction of the year that the policy was active

```python
import numpy as np
import pandas as pd

from glum import GeneralizedAdditiveRegressor

rng = np.random.default_rng(42)
n = 50_000
manufacturers = [f"m{i:02d}" for i in range(20)]
manufacturer_effect = dict(zip(manufacturers, rng.normal(0, 0.3, len(manufacturers))))
market_share = rng.dirichlet(np.ones(len(manufacturers)))
df = pd.DataFrame(
    {
        "age": rng.uniform(18, 85, n),
        "season": rng.uniform(0, 1, n),
        "latitude": rng.uniform(47, 55, n),
        "longitude": rng.uniform(6, 15, n),
        "manufacturer": pd.Categorical(
            rng.choice(manufacturers, n, p=market_share), categories=manufacturers
        ),
        "exposure": rng.uniform(0.1, 1, n),
    }
)


def true_age_effect(age):
    return 0.8 * np.exp(-((age - 18) / 8)) + 0.3 * np.exp(-(((age - 75) / 10) ** 2))


def true_season_effect(season):
    return 0.25 * np.cos(2 * np.pi * season)


def true_location_effect(latitude, longitude):
    city = np.exp(-(((latitude - 52.5) / 1.5) ** 2) - ((longitude - 13) / 2) ** 2)
    countryside = np.exp(-(((latitude - 48.5) / 2) ** 2) - ((longitude - 8) / 2) ** 2)
    return 0.5 * city - 0.3 * countryside


eta = (
    -2.0
    + true_age_effect(df["age"])
    + true_season_effect(df["season"])
    + true_location_effect(df["latitude"], df["longitude"])
    + df["manufacturer"].map(manufacturer_effect).astype(float)
)
df["claims"] = rng.poisson(df["exposure"] * np.exp(eta))
print(df.head())
```

```text
         age    season   latitude  longitude manufacturer  exposure  claims
0  47.289179  0.487539  51.110670  13.147667          m02  0.343880       0
1  73.789439  0.930000  49.630661   7.350100          m14  0.920928       0
2  64.917762  0.250249  48.312166   8.010825          m00  0.547265       0
3  38.928565  0.200520  48.102951   6.620738          m06  0.448707       0
4  73.761407  0.533911  48.245795  11.920913          m18  0.919253       0
```

Each row is a policy. `season` is the time of the year as a fraction between 0 (January 1) and 1 (December 31), and `latitude` and `longitude` are the coordinates of the policyholder's home. Most policies have no claim, as is typical for insurance data.

## Fitting a GAM

Smooth terms go into the model formula, next to any ordinary terms. We use four of them:

- `s(age, k=20)` is a smooth function of age with 20 basis functions. The default basis is a P-spline (Eilers and Marx, 1996). `k` only sets an upper limit on the complexity of the curve. Choose it large enough for the shape you expect and leave the rest to the penalty.
- `s(season, bs='cc')` is a cyclic smooth. Its value and slope are the same at both ends of the range, so December 31 joins smoothly with January 1.
- `te(latitude, longitude)` is a *tensor product smooth*, a joint smooth of two covariates. It estimates a two-dimensional surface, here the geographic pattern of the claim rate. There is one smoothing parameter per covariate, so the surface can be smoother in one direction than in the other.
- `s(manufacturer, bs='re')` is a random effect. It has one coefficient per manufacturer, and a penalty shrinks all of them toward zero. This is useful when a categorical variable has many levels or when some levels have little data.

The claim count of a policy grows with its exposure. As for a GLM, we use a Poisson model with the logarithm of the exposure as an offset, so that we model the claim rate per year of exposure.

```python
model = GeneralizedAdditiveRegressor(
    formula=(
        "claims ~ s(age, k=20) + s(season, bs='cc') + te(latitude, longitude)"
        " + s(manufacturer, bs='re')"
    ),
    family="poisson",
)
model.fit(df, offset=np.log(df["exposure"]))
print(model.smooth_table())
```

```text
                              edf     ref_df        chi2       p_value                                      sp  n_coef
term
s(age)                   5.519717   6.744572  136.353376  0.000000e+00                             5067.011196      19
s(season)                4.477139   8.000000  195.679920  0.000000e+00                              929.347568       8
te(latitude,longitude)  14.490286  18.072923  137.210242  0.000000e+00  [64.20006506427788, 64.38448198872794]      24
s(manufacturer)         17.022545  19.000000  209.321792  2.134293e-12                               16.722403      20
```

[`smooth_table`][glum.GeneralizedAdditiveRegressor.smooth_table] has one row per smooth term:

- `n_coef` is the number of coefficients of the term. The age smooth has 19, one fewer than `k` because of the centering constraint. The tensor product smooth uses 5 basis functions per covariate by default and all $5 \times 5 = 25$ products of them, minus one for centering. The random effect has one coefficient per manufacturer.
- `edf` is the effective degrees of freedom. The age smooth uses about 5.5 of its 19 coefficients, so the curve is nonlinear but much smoother than it could be. The seasonal smooth uses about 4.5 of 8 and the geographic surface about 14.5 of 24. The manufacturer effect uses 17 of 20, which means that the estimates are shrunk somewhat toward zero (see [below](#random-effects)).
- `chi2` and `p_value` test whether the term has no effect at all, and `ref_df` is the reference degrees of freedom of that test. All four terms are clearly significant here. A p-value of 0 means that it is smaller than the floating point precision. The p-values are approximate and tend to be somewhat too small because they ignore that the smoothing parameters were estimated, so be careful with borderline values. For families with an estimated dispersion, such as the normal or gamma, the table shows an `F` statistic instead of `chi2`.
- `sp` is the estimated smoothing parameter. The tensor product smooth has two, one per covariate. The scale depends on the basis and the data, so the values are hard to interpret on their own, but you can use them to [fix the smoothing parameters](#how-the-smoothing-parameters-are-chosen) in a later fit. For a random effect, `sp` determines the variance of the effects.

The usual GLM output is available as well. [`coef_table`][glum.GeneralizedLinearRegressor.coef_table] lists the individual coefficients with standard errors, and `predict` returns expected claim counts for new data. The information criteria (`aic`, `bic`) are based on the effective degrees of freedom, not on the number of coefficients.

## The estimated effects

The individual coefficients of a smooth are hard to interpret, so we look at the curve instead. [`partial_effect`][glum.GeneralizedAdditiveRegressor.partial_effect] evaluates one smooth term at the rows of a data frame and returns its contribution to the linear predictor (`fit`) and the standard error (`se`). The data frame must contain all covariates of the formula, but only those of the requested term affect the result. We can therefore set the other covariates to arbitrary reference values:

```python
reference = {
    "age": 50.0,
    "season": 0.0,
    "latitude": 51.0,
    "longitude": 10.5,
    "manufacturer": "m00",
}
grid = pd.DataFrame(reference, index=range(8))
grid["age"] = [18, 20, 25, 35, 50, 65, 75, 85]
effect = model.partial_effect(grid, "s(age)").set_index(grid["age"])
effect["lower"] = effect["fit"] - 1.96 * effect["se"]
effect["upper"] = effect["fit"] + 1.96 * effect["se"]
effect["rate_ratio"] = np.exp(effect["fit"])
# The true effect, centered over the data in the same way as the smooth.
effect["truth"] = true_age_effect(effect.index) - true_age_effect(df["age"]).mean()
print(effect.round(3))
```

```text
       fit     se  lower  upper  rate_ratio  truth
age
18   0.457  0.058  0.344  0.571       1.580  0.631
20   0.384  0.040  0.305  0.463       1.468  0.454
25   0.203  0.029  0.145  0.260       1.225  0.165
35  -0.018  0.030 -0.077  0.042       0.982 -0.073
50  -0.178  0.031 -0.240 -0.117       0.837 -0.154
65  -0.069  0.030 -0.128 -0.009       0.934 -0.056
75   0.084  0.030  0.025  0.143       1.088  0.132
85   0.021  0.066 -0.108  0.149       1.021 -0.058
```

Since the model uses a log link, the effects are on the log scale, and their exponential is a multiplicative factor on the claim rate. Holding the other covariates fixed, an 18-year-old driver has about 1.58 times the claim rate of a driver with an average age effect, and a 50-year-old about 0.84 times. `lower` and `upper` are pointwise 95% confidence intervals. They contain the truth at all of these ages except 18. The true effect is steep there, at the edge of the data, and the penalty flattens it a little. As mentioned above, the intervals have the right coverage on average, but not necessarily at every point.

Next, we plot the effects over the whole range. The plotting code is in a small helper module, [`plotting.py`](https://github.com/Quantco/glum/blob/main/docs/tutorials/generalized_additive_models/plotting.py), which calls `partial_effect` on a fine grid and draws the estimate with a 95% band:

```python
from plotting import (
    plot_random_effects,
    plot_reml_profile,
    plot_smooth_effects,
    plot_surface,
)

plot_smooth_effects(
    model,
    df,
    reference,
    panels=[
        ("age", np.linspace(18, 85, 200), true_age_effect, "Driver age"),
        ("season", np.linspace(0, 1, 200), true_season_effect, "Season (fraction of the year)"),
    ],
)
```

![png](generalized_additive_models_files/output_0.png)

The blue lines are the estimates, the shaded areas are the 95% bands, and the dashed lines are the true effects. Both smooths recover the true shapes, including the bump around age 75. The bands are widest at the youngest and oldest ages because there are fewer neighboring observations there. The seasonal smooth is cyclic, so it ends at the same value it starts with.

## Geographic effects

We plot the tensor product smooth as a map. `plot_surface` evaluates `te(latitude,longitude)` on a grid of coordinates, with the other covariates at their reference values:

```python
plot_surface(
    model,
    df,
    reference,
    "te(latitude,longitude)",
    x=("longitude", np.linspace(6, 15, 100), "Longitude"),
    y=("latitude", np.linspace(47, 55, 100), "Latitude"),
    truth=true_location_effect,
)
```

![png](generalized_additive_models_files/output_1.png)

The estimate on the left recovers the high claim rate around the city in the northeast and the low claim rate in the southwest, which we see in the true surface on the right. As at age 18, the penalty flattens the peaks a little: the estimated effect at the city is about 0.39, and the true effect is 0.48. The estimate also has some faint structure that is not in the truth, mostly along the northern and southern edges of the map, where there are fewer neighboring observations. In these areas, the truth is still within the pointwise 95% intervals.

An additive model with `s(latitude) + s(longitude)` could not represent this surface. The city raises the claim rate only where latitude *and* longitude are both close to it, so the two covariates interact. With a tensor product smooth, we do not have to specify the shape of this interaction in advance.

## Random effects

The model treats the manufacturer effects as draws from a normal distribution with mean zero and an unknown standard deviation. The smoothing parameter is the ratio of the dispersion to the variance of that distribution, so we can use it to compute the standard deviation:

```python
sp_manufacturer = model.smooth_table().loc["s(manufacturer)", "sp"]
sd = np.sqrt(model.scale_ / sp_manufacturer)
print(f"manufacturer standard deviation: {sd:.3f} (true value 0.3)")
```

```text
manufacturer standard deviation: 0.245 (true value 0.3)
```

For a Poisson model, the dispersion `scale_` is 1. The estimate of 0.25 is a little below the value of 0.3 that we used in the simulation, but close to 0.26, the standard deviation of the 20 effects that were actually drawn. With only 20 levels, we cannot estimate the standard deviation of the underlying distribution much more precisely.

We can also use `partial_effect` to get the estimated effect of each manufacturer:

```python
plot_random_effects(model, df, reference, "manufacturer", manufacturer_effect)
```

![png](generalized_additive_models_files/output_2.png)

The blue dots are the estimated manufacturer effects with 95% intervals, sorted from lowest to highest, and the hollow diamonds are the true effects. The number of policies of each manufacturer is in parentheses. All 20 intervals contain the truth. They are much wider for small manufacturers, such as m07 with 314 policies, than for large ones, such as m02 with 7,363.

The penalty pulls each estimate toward zero, and it does so more strongly for manufacturers with less data. Actuaries know this idea as credibility weighting. Most manufacturers here have thousands of policies, so there is only moderate shrinkage, and the edf of 17 is close to the number of coefficients.

## How the smoothing parameters are chosen

You can also fix the smoothing parameters instead of estimating them. Set `smoothing="fixed"` and pass `sp`, either as a list in the order of the formula or as a dictionary keyed by term. To fix only some of them, put `sp` into the formula, as in `s(age, sp=100)`, and leave `smoothing="reml"`. This is useful if you want to reproduce an earlier fit or a fit from mgcv, or if you want a smoother curve than the one REML selects.

Here, we use fixed smoothing parameters to illustrate what REML does. We refit the model for a range of smoothing parameters of the age smooth, holding the others at their estimates, and record the REML criterion `reml_score_`. It is a negative log likelihood, so lower is better.

```python
estimated_sp = {term.label: term.sp for term in model.smooth_terms_}


def fit_with_age_sp(sp_age):
    return GeneralizedAdditiveRegressor(
        formula=model.formula,
        family="poisson",
        smoothing="fixed",
        sp={**estimated_sp, "s(age)": sp_age},
    ).fit(df, offset=np.log(df["exposure"]))


sp_grid = np.logspace(0, 8, 33)
scores = [fit_with_age_sp(sp).reml_score_ for sp in sp_grid]
contrasts = [
    ("Too wiggly", 1.0, fit_with_age_sp(1.0)),
    ("REML", model.smooth_table().loc["s(age)", "sp"], model),
    ("Too smooth", 1e8, fit_with_age_sp(1e8)),
]
plot_reml_profile(sp_grid, scores, contrasts, df, reference, true_age_effect)
```

![png](generalized_additive_models_files/output_3.png)

The left panel shows the REML criterion as a function of the smoothing parameter of the age smooth, on a log scale. The right panel shows the age effect for three of the smoothing parameters. With a smoothing parameter of 1 (orange), the penalty is weak, and the smooth uses 18 effective degrees of freedom and fits noise in the data. With a smoothing parameter of $10^8$ (green), the penalty dominates. The result is a straight line with 1 effective degree of freedom, which misses the shape. The criterion is lowest in between, at the smoothing parameter that `GeneralizedAdditiveRegressor` found (blue), and that fit is close to the truth.

In the actual fit, there is no grid. REML searches for the minimum over all smoothing parameters jointly.

## Penalized splines in a GLM

`GeneralizedAdditiveRegressor` is the right choice for most models with smooth terms. However, it does not support L1 penalties. If you want to select among many other features with a lasso while keeping a smooth effect, you can add a penalized spline to a [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor] yourself. A smooth is just a set of columns with a quadratic penalty, and `P2` accepts any such penalty as a matrix.

As an example, we add 30 candidate features to the portfolio, of which only the first three affect the claim rate. To keep the example short, we leave season, location and manufacturer out of the model.

[`basis_and_penalty`][glum.basis_and_penalty] constructs the same basis and penalty matrix as `s(age, k=20)` in a formula:

```python
from scipy.linalg import block_diag

from glum import GeneralizedLinearRegressor, basis_and_penalty

n_candidates = 30
candidates = rng.normal(size=(n, n_candidates))
candidate_effects = np.zeros(n_candidates)
candidate_effects[:3] = [0.2, -0.15, 0.1]
claims = rng.poisson(df["exposure"] * np.exp(eta + candidates @ candidate_effects))

basis, S = basis_and_penalty(df["age"], k=20)
X = np.column_stack([basis(df["age"]), candidates])
n_basis = S.shape[0]
print(X.shape, S.shape)
```

```text
(50000, 49) (19, 19)
```

`basis` is a function that turns ages into the 19 columns of the smooth, and `S` is the penalty matrix for their coefficients. Next, we set up the two penalties. The smooth only gets the quadratic penalty, and the candidate features only get the L1 penalty:

```python
sp_age = estimated_sp["s(age)"][0]
lasso = 0.003

glm = GeneralizedLinearRegressor(
    family="poisson",
    alpha=1,
    l1_ratio=0.5,
    P1=2 * lasso * np.concatenate([np.zeros(n_basis), np.ones(n_candidates)]),
    P2=2 * block_diag(sp_age * S / n, np.zeros((n_candidates, n_candidates))),
)
glm.fit(X, claims, offset=np.log(df["exposure"]))

candidate_coefs = pd.Series(glm.coef_[n_basis:])
print(candidate_coefs[candidate_coefs != 0].round(3))
```

```text
0     0.164
1    -0.100
2     0.047
3     0.003
28   -0.003
dtype: float64
```

The lasso sets 25 of the 30 coefficients to exactly zero. It keeps the three features that matter and two others with coefficients close to zero. The three relevant coefficients are shrunk toward zero from their true values of 0.2, -0.15 and 0.1, as is usual for a lasso. We picked the strength of the L1 penalty by hand here; in practice, you would choose it by cross-validation.

Two details of the scaling matter here:

- glum divides the deviance by the sum of the sample weights, which is `n` here. A smoothing parameter on the scale of `GeneralizedAdditiveRegressor` (and mgcv) therefore has to be divided by `n` as well.
- glum multiplies `P1` by `alpha * l1_ratio` and `P2` by `alpha * (1 - l1_ratio)`. With `alpha=1` and `l1_ratio=0.5`, the factors of 2 cancel this. Without an L1 penalty, use `alpha=1` and `P2=sp * S / n`.

To predict or to plot the smooth, evaluate the same `basis` at the new values. Do not call `basis_and_penalty` again on the new data: that would place the knots and center the columns differently, so the columns would no longer match the coefficients.

```python
ages = np.array([18, 20, 25, 35, 50, 65, 75, 85])
age_effect = pd.DataFrame(
    {
        "fit": basis(ages) @ glm.coef_[:n_basis],
        "truth": true_age_effect(ages) - true_age_effect(df["age"]).mean(),
    },
    index=pd.Index(ages, name="age"),
)
print(age_effect.round(3))
```

```text
       fit  truth
age
18   0.559  0.631
20   0.440  0.454
25   0.177  0.165
35  -0.094 -0.073
50  -0.146 -0.154
65   0.017 -0.056
75   0.054  0.132
85  -0.043 -0.058
```

The smooth recovers the steep decline for young drivers and the low claim rate around age 50. The bump around age 75 is flatter than the true one. The estimates differ from those of the GAM above because we simulated new claims.

The price for this flexibility is that you have to choose the smoothing parameter yourself. We reused the REML estimate from the GAM above. With a single spline and no L1 penalty, you can also choose it by cross-validation: pass `P2=S` to [`GeneralizedLinearRegressorCV`][glum.GeneralizedLinearRegressorCV] with `l1_ratio=0`, and `alpha` takes the role of `sp / n`. With several splines, this scales all of their penalties by the same factor, so a GAM is usually the better tool.

If the model only has L2 penalties, `covariance_matrix(..., penalized=True)` returns the same kind of Bayesian covariance matrix that the GAM uses. For another example, which builds the penalty matrix by hand, see Matt Mills' post on [penalized splines with glum](https://statmills.com/2023-11-20-Penalized_Splines_Using_glum/).

## Further options

- There are other types of smooths. Use `bs='cr'` for cubic regression splines, and `by=` for a separate smooth per level of a factor or for a smooth that varies the slope of another covariate. `select=True` adds an extra penalty that can remove a term entirely. `te()` also accepts three or more covariates. Terms may overlap, so you can use `s(latitude) + s(longitude) + te(latitude, longitude)` to separate the main effects from the interaction. See [`GeneralizedAdditiveRegressor`][glum.GeneralizedAdditiveRegressor] for details.
- You can add parametric terms, such as `C(vehicle_brand)` or `log(density)`, to the formula as usual. Use `alpha` to add a ridge penalty to them.
- The links of [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor] and all of its families with a log likelihood are supported (that is, all but the generalized hyperbolic secant and Tweedie distributions with a power above 2 other than 3), as are sample weights, offsets, and robust or clustered standard errors.
- For large data sets, `optimizer='perf'` estimates the smoothing parameters by performance iteration, which needs a single pass over the data per iteration. With 4.4 million insurance policies and twelve smooths, this takes about half a minute instead of a few minutes, and the fit is practically the same. Like mgcv's `bam`, it approximates the REML estimate for families other than the Gaussian.

## References

- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science 11(2), 89-121.
- Nychka, D. (1988). Bayesian confidence intervals for smoothing splines. Journal of the American Statistical Association 83(404), 1134-1143.
- Wood, S. N. (2017). Generalized Additive Models: An Introduction with R, 2nd ed. CRC Press.
