# Generalized Additive Models

This tutorial shows how to fit generalized additive models (GAMs) with [`GeneralizedAdditiveRegressor`][glum.GeneralizedAdditiveRegressor]. It explains the few ideas you need to use them, how to read the model's output, and how to plot the estimated effects.

## What is a GAM?

A GLM relates the expected outcome to a linear function of the covariates:

$$
g(\mathbb{E}[y_i]) = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \dots
$$

Each covariate has a single slope, so its effect is a straight line on the scale of the link function $g$. Real effects are often curved: claim frequency falls steeply for young drivers and rises again for older ones. With a GLM, you capture this by transforming the covariate yourself, for example with age bands, polynomials or splines, and you have to decide how many bands or knots to use. Too few miss the shape; too many fit noise.

A GAM replaces the linear terms with smooth functions that are learned from the data:

$$
g(\mathbb{E}[y_i]) = \beta_0 + f_1(x_{i1}) + f_2(x_{i2}) + \dots
$$

Four ideas make this work.

1. **Basis functions.** Each smooth $f_j$ is a weighted sum of $k$ fixed basis functions, such as B-splines, which are small bumps spread over the range of the covariate. Estimating $f_j$ means estimating its $k$ weights, so a GAM is a GLM with many columns.
2. **A wiggliness penalty.** With many basis functions, $f_j$ could follow every random fluctuation in the data. The fit therefore minimizes the deviance plus $\lambda_j$ times a measure of how wiggly $f_j$ is. The *smoothing parameter* $\lambda_j$ sets the trade-off: a small $\lambda_j$ allows a wiggly curve, and a very large one forces the simplest curve the penalty allows, a straight line for the default splines.
3. **Smoothing parameters chosen from the data.** You do not tune $\lambda_j$ yourself. `GeneralizedAdditiveRegressor` estimates one per smooth by *restricted maximum likelihood* (REML). The idea is to treat the penalty as a prior belief that smooth curves are more likely than wiggly ones, and to pick the $\lambda_j$ under which the observed data are most likely. This balances goodness of fit against complexity, and it does so for all smooths at once, which a grid search by cross-validation cannot do once there are more than one or two.
4. **Effective degrees of freedom.** Because of the penalty, a smooth uses fewer degrees of freedom than it has coefficients. The *effective degrees of freedom* (edf) measure how complex the fitted curve is: an edf of 1 is a straight line, and an edf close to the number of coefficients means the penalty barely constrains the curve.

The model stays additive on the link scale, so you can still look at the effect of each covariate on its own: it is a curve that you can plot, holding the other covariates fixed. Two consequences are worth knowing before you read the output:

- **Each smooth is centered.** A smooth could shift up by a constant while the intercept shifts down, so each smooth is constrained to average to zero over the data. The estimated curves therefore show deviations from the average effect, and a smooth with $k$ basis functions has $k - 1$ coefficients.
- **Uncertainty is Bayesian.** Standard errors come from the posterior distribution of the coefficients given the penalty. The resulting confidence bands have close to their nominal coverage on average over the range of the curve, rather than at every single point (Nychka, 1988).

`GeneralizedAdditiveRegressor` follows the conventions of R's [mgcv](https://cran.r-project.org/package=mgcv) package: the formula syntax, the bases and the scale of the smoothing parameters are the same, so you can compare results between the two.

## Simulated insurance claims

We simulate a portfolio of insurance policies so that we can compare the estimates with the true effects. The claim count of each policy depends on

- the driver's age, with a high claim rate for young drivers and a bump for older drivers,
- the time of the year, with a seasonal pattern that wraps around from December to January,
- the location of the policyholder, with a high claim rate around a city in the northeast and a low one in the southwest,
- the vehicle manufacturer, one of 20, each with its own random effect, and some with far more policies than others,
- and the exposure, the fraction of the year that the policy was active.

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

Smooth terms go into the model formula, next to any ordinary terms:

- `s(age, k=20)` is a smooth function of age built from 20 basis functions. The default basis is a P-spline (Eilers and Marx, 1996). `k` is an upper limit on the complexity of the curve rather than a tuning parameter: choose it large enough for the shape you expect, and the penalty takes care of the rest.
- `s(season, bs='cc')` is a cyclic smooth, whose value and slope are the same at both ends of the range, so that December 31 joins smoothly with January 1.
- `te(latitude, longitude)` is a joint smooth of two covariates, a *tensor product smooth*. It learns a two-dimensional surface, such as a geographic pattern of claim rates, rather than assuming that latitude and longitude affect the outcome separately. It has one smoothing parameter per covariate, so the surface can be smoother in one direction than in the other.
- `s(manufacturer, bs='re')` is a random effect: one coefficient per manufacturer, all shrunk towards zero by a penalty. This is the smooth counterpart of a categorical variable, and it is useful when a factor has many levels or some levels have little data.

The claim count of a policy grows with its exposure, so we model the claim rate per year of exposure with a Poisson model and the logarithm of the exposure as an offset, as for a GLM.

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

[`smooth_table`][glum.GeneralizedAdditiveRegressor.smooth_table] summarizes each smooth term in one row:

- `n_coef` is the number of coefficients of the term. The age smooth has 19, one fewer than `k` because of the centering constraint. The tensor product smooth uses 5 basis functions per covariate by default, and all $5 \times 5 = 25$ products of them, minus one for centering. The random effect has one coefficient per manufacturer.
- `edf` is the effective degrees of freedom. The age smooth uses about 5.5 of its 19 coefficients: the curve is clearly nonlinear, but far from as wiggly as it could be. The seasonal smooth needs about 4.5, and the geographic surface about 14.5 of 24. The manufacturer effect uses 17 of 20, so the estimates are shrunk somewhat towards zero; we come back to this below.
- `chi2` and `p_value` test whether the term has no effect at all. `ref_df` is the reference degrees of freedom of that test. All four terms are clearly significant here; a p-value of 0 means that it is smaller than the floating point precision. The p-values are approximate and tend to be somewhat too small, because they ignore that the smoothing parameters were estimated, so treat borderline values with caution. For families with an estimated dispersion, such as the normal or gamma, the table shows an `F` statistic instead of `chi2`.
- `sp` is the estimated smoothing parameter. Its scale depends on the basis and the data, so the values are hard to interpret on their own, but you can use them to fix the smoothing parameters later (see below). The tensor product smooth has two, one per covariate. For a random effect, it determines the variance of the effects.

The usual GLM output is available as well: [`coef_table`][glum.GeneralizedLinearRegressor.coef_table] lists the individual coefficients with standard errors, `predict` returns expected claim counts for new data, and the information criteria (`aic`, `bic`) count the effective degrees of freedom rather than the number of coefficients.

## The estimated effects

The coefficients of a smooth have no meaning on their own; the curve they form does. [`partial_effect`][glum.GeneralizedAdditiveRegressor.partial_effect] evaluates one smooth term at the rows of a data frame and returns its contribution to the linear predictor (`fit`) and its standard error (`se`). The data frame must contain all covariates of the formula, but only those of the requested term affect the result. We therefore set the other covariates to arbitrary reference values:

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

Since the model uses a log link, the effects are on the log scale, and their exponential is a multiplicative factor on the claim rate. An 18-year-old driver has a claim rate about 1.58 times that of a driver with an average age effect, and a 50-year-old about 0.84 times, with the other covariates held fixed. `lower` and `upper` are pointwise 95% confidence intervals. They contain the truth everywhere except at age 18, where the truth rises steeply at the edge of the data: the penalty flattens such peaks a little. This is the "on average" coverage mentioned above.

A plot over the whole range tells the story better. We keep the plotting code in a small helper module, [`plotting.py`](https://github.com/Quantco/glum/blob/main/docs/tutorials/generalized_additive_models/plotting.py), that calls `partial_effect` on a fine grid and draws the estimate with a 95% band:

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

The blue lines are the estimates, the shaded areas the 95% bands and the dashed lines the true effects. Both smooths recover the true shapes, including the bump around age 75. The bands are widest at the youngest and oldest ages, where there are fewer neighboring observations to inform the curve. The seasonal smooth ends at the same value it starts with, as a cyclic smooth should.

## Geographic effects

A tensor product smooth is a surface, so we plot it as a map. `plot_surface` evaluates `te(latitude,longitude)` on a grid of coordinates, with the other covariates at their reference values:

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

The estimate on the left recovers both features of the true surface on the right: the high claim rate around the city in the northeast and the low claim rate in the southwest. As at age 18, the penalty flattens the peaks a little: the estimated effect at the city is about 0.39 rather than 0.48. Away from the two features, the estimate has some faint structure that is not in the truth, mostly along the northern and southern edges of the map, where there are fewer neighboring observations. It stays within the pointwise 95% intervals.

An additive model with `s(latitude) + s(longitude)` could not represent this surface. The city raises the claim rate only where latitude *and* longitude are both close to it, which is an interaction between the two covariates. A tensor product smooth captures it without having to decide on the shape of the interaction in advance.

## Random effects

A random effect treats the manufacturer effects as draws from a normal distribution with an unknown standard deviation. Its smoothing parameter is the ratio of the dispersion to the variance of that distribution, so we can turn it into the standard deviation of the manufacturer effects:

```python
sp_manufacturer = model.smooth_table().loc["s(manufacturer)", "sp"]
sd = np.sqrt(model.scale_ / sp_manufacturer)
print(f"manufacturer standard deviation: {sd:.3f} (true value 0.3)")
```

```text
manufacturer standard deviation: 0.245 (true value 0.3)
```

For a Poisson model, the dispersion `scale_` is 1. The estimate of 0.25 is a little below the value of 0.3 that we used to simulate the data. The 20 manufacturer effects that were actually drawn have a standard deviation of 0.26, so the estimate is close to it; with only 20 levels, the spread of the distribution cannot be pinned down more precisely.

`partial_effect` also returns the estimated effect of each manufacturer:

```python
plot_random_effects(model, df, reference, "manufacturer", manufacturer_effect)
```

![png](generalized_additive_models_files/output_2.png)

The blue dots are the estimated manufacturer effects with 95% intervals, sorted from lowest to highest, and the hollow diamonds are the true effects. The number of policies of each manufacturer is shown in parentheses. All twenty intervals contain the truth, and they are much wider for small manufacturers, such as m07 with 314 policies, than for large ones, such as m02 with 7,363. The penalty pulls each estimate towards zero, the more so the less data a manufacturer has. This is the same idea as credibility weighting in insurance pricing: a small manufacturer's estimate borrows strength from the others. Here, most manufacturers have thousands of policies, so the shrinkage is moderate, which is why the edf of 17 is close to the 20 coefficients.

## How the smoothing parameters are chosen

Instead of estimating the smoothing parameters, you can fix them with `smoothing="fixed"` and `sp`, given as a list in the order of the formula or as a dictionary keyed by term. To fix only some of them, put `sp` into the formula, as in `s(age, sp=100)`, and leave `smoothing="reml"`. Fixed smoothing parameters are useful to reproduce an earlier fit or a fit from mgcv, or to impose more smoothness than the data alone would suggest.

We use this to see what REML does. We refit the model for a range of smoothing parameters of the age smooth, holding the others at their estimates, and record the REML criterion `reml_score_`. It is a negative log likelihood, so lower is better.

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

The left panel shows the REML criterion against the smoothing parameter of the age smooth, on a log scale, and the right panel the age effect for three of the smoothing parameters:

- With a smoothing parameter of 1, the penalty is weak. The smooth uses 18 effective degrees of freedom and chases noise in the data (orange).
- With a smoothing parameter of $10^8$, the penalty dominates and leaves a straight line with 1 effective degree of freedom, which misses the shape (green).
- The criterion is lowest in between, at the smoothing parameter that `GeneralizedAdditiveRegressor` found, and that fit is close to the truth (blue).

In the actual fit, REML searches for this minimum over all smoothing parameters jointly, without a grid.

## Where to go next

- Other smooths: `bs='cr'` for cubic regression splines, `by=` for a separate smooth per level of a factor or a smooth that varies the slope of another covariate, `select=True` for an extra penalty that can remove a term entirely, and `te()` with three or more covariates. Terms may overlap: `s(latitude) + s(longitude) + te(latitude, longitude)` separates the main effects from the interaction. See [`GeneralizedAdditiveRegressor`][glum.GeneralizedAdditiveRegressor] for details.
- Parametric terms, such as `C(vehicle_brand)` or `log(density)`, can be added to the formula as usual. Use `alpha` to add a ridge penalty to them.
- All families and links of [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor] are supported, as are sample weights, offsets, and robust or clustered standard errors.
- For large data sets, `optimizer='perf'` estimates the smoothing parameters by performance iteration, which needs a single pass over the data per iteration. On 4.4 million insurance policies with twelve smooths, it fits in about half a minute instead of a few minutes, with practically the same fit. Like mgcv's `bam`, it approximates the REML estimate for families other than the Gaussian.
- To use a single penalized spline inside a [`GeneralizedLinearRegressor`][glum.GeneralizedLinearRegressor], for example together with L1 penalties on other features, build its basis and penalty with [`basis_and_penalty`][glum.basis_and_penalty].

## References

- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. Statistical Science 11(2), 89-121.
- Nychka, D. (1988). Bayesian confidence intervals for smoothing splines. Journal of the American Statistical Association 83(404), 1134-1143.
- Wood, S. N. (2017). Generalized Additive Models: An Introduction with R, 2nd ed. CRC Press.
