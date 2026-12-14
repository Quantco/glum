# An introduction to the algorithms used in `glum` { #background }

Before continuing, please take a look at the [sklearn documentation](https://scikit-learn.org/stable/modules/linear_model.html#generalized-linear-regression) for a high-level intro to generalized linear models.

In addition, please take a look at [the tutorials.](tutorials/tutorials.md)

For mathematical and algorithmic details, see below:

## What is a GLM?

This package is intended to fit L1 and L2-norm penalized generalized linear models (GLMs). What is a GLM?

A GLM is a linear model ($\eta = x^\top \beta$) wrapped in a transformation (link function) and equipped with a response distribution from an exponential dispersion model (EDM). The choice of link function and response distribution is very flexible. In a GLM, a predictive distribution for the response variable $Y$ is associated with a vector of observed predictors $x$. The distribution has the form:

$$
\begin{align}
  p(y \, |\, \theta, \phi) &= \exp\left(\frac{y\, \theta - b(\theta)}{\phi / w} + c(y; w / \phi)\right)  & & \textrm{random component / distribution family} \\
  g(\mu) &= \eta && \textrm{systematic component / link function} \\
  \eta &= x^\top \beta && \textrm{linear predictor}
\end{align}
$$

Here $\beta$ are the parameters; $\theta$ is the canonical parameter; $\phi$ is the dispersion parameter; $w$ is a known sample weight; $b$ (the cumulant function) and $c$ are characterized by the distribution family; and $g$ is the **link function.** We follow the terminology of the `jorgensen` reference, which covers all distributions implemented in `glum`, including Tweedie distributions (§2.7).

The mean and variance of $Y$ are

$$
\mu = \mathrm{E}[Y] = b'(\theta) = g^{-1}(\eta), \qquad \mathrm{var}(Y) = \frac{\phi}{w}\, v(\mu),
$$

where $v(\mu) = b''(\theta)$ is the **unit variance** function. For example, $v(\mu) = \mu^p$ for the Tweedie distribution with power $p$. If $g = (b')^{-1}$, so that $\theta = \eta$, the link is called **canonical.** For background on exponential families, and how common distributions can be represented in the form of the "random component" above, see [Wikipedia | Exponential dispersion model](https://en.wikipedia.org/wiki/Exponential_dispersion_model).

Defining an offset of $\gamma$, we can write the linear predictor as $\eta = X^T \beta + \gamma$.

## Examples of GLMs

### Normal

Many of the "regression" models we commonly work with are GLMs. For example, the normal distribution with a linear link function is a simple GLM: $y | x \sim N(x^T \beta, \sigma^2)$. If we fit $\beta$ with maximum likelihood, this is least-squares regression. If we replace the linear link function with an exponential link function, we get a simple multiplicative model that is also a GLM: $y | x \sim N(e^{x^T \beta}, \sigma^2)$.

### Tweedie

In the insurance context, we usually work with a Tweedie distribution, which is a generalization of Poisson ($p=1$) and gamma ($p=2$):

$$
\begin{align*}
\theta &= \left\{\begin{array}{ll}
\frac{\mu^{1-p}}{1-p} & \text{if } p \neq 1\\
\log \mu              & \text{if } p = 1
\end{array}\right.,\\
b(\theta) &= \left\{\begin{array}{ll}
\frac{\mu^{2-p}}{2-p} & \text{if } p \neq 2\\
\log \mu              & \text{if } p = 2
\end{array}\right.,
\end{align*}
$$

With $1 < p < 2$, the Tweedie distribution is a [compound Poisson-gamma](https://en.wikipedia.org/wiki/Compound_Poisson_distribution#Compound_Poisson_Gamma_distribution) distribution. $y$ is distributed as if a number $N$ is drawn from a Poisson distribution, and then $N$ draws are taken IID from a gamma distribution and added. This distribution might model the total amount of a claim in an insurance context: There are $N$ incidents, and each incident $i$ has an amount $X_i$, and the total amount is the sum of $X_i$.

## Objective function

To fit a GLM, we minimize the negative log-likelihood (or, equivalently, the deviance) subject to an elastic net constraint involving a mix of L1 and L2 penalty terms:

$$
\min_{\beta} \mathcal L + \alpha \rho ||\beta||_1  + \frac{\alpha (1-\rho)}{2} ||\beta||_2^2
$$

For an EDM, the log-likelihood depends on $\mu$ only through the **unit deviance** $d(y, \mu)$:

$$
\log p(y \, |\, \mu, \phi) = -\frac{w}{2 \phi}\, d(y, \mu) + \tilde{c}(y; w / \phi).
$$

Minimizing the deviance $\sum_i w_i\, d(y_i, \mu_i)$ is therefore equivalent to maximizing the likelihood, because its gradient is $-2\phi$ times the score. The dispersion $\phi$ only rescales the problem (which can be absorbed into $\alpha$). We fit with $\phi = 1$ and never need to evaluate the normalization term $\tilde{c}$, which is expensive for some distributions (e.g. Tweedie).

The dispersion only matters for inference (standard errors, likelihood values). The orthogonality of $\beta$ and $\phi$ in an EDM (their Fisher information is block-diagonal) means that estimating the dispersion adds no first-order variance to $\hat{\beta}$. Standard errors can therefore be computed from the known-dispersion formula using a consistent estimate $\hat{\phi}$. If $\phi$ is not given, it is estimated after the fit from the Pearson residuals (`jorgensen`, §3.5):

$$
\hat{\phi} = \frac{1}{n - k} \sum_i f_i w_i \frac{(y_i - \hat{\mu}_i)^2}{v(\hat{\mu}_i)},
\qquad n = \sum_{i: w_i > 0} f_i,
$$

where $k$ is the number of estimated coefficients and $n$ the number of observations. See [`ExponentialDispersionModel.dispersion`][glum.ExponentialDispersionModel.dispersion], which also offers a deviance-based estimator.

### Precision weights and frequency weights

`glum` supports two kinds of weights, like the `var_weights` and `freq_weights` of statsmodels' `GLM`:

- `sample_weight` are **precision weights** $w_i$, such as exposures: $\mathrm{var}(Y_i) = \phi\, v(\mu_i) / w_i$. Each row is one observation, whatever its weight. Rescaling the weights by a constant changes neither the estimates nor the standard errors; it only rescales $\hat{\phi}$, which is identified up to the scale of $w$. Rows with $w_i = 0$ carry no information and do not count as observations.
- `freq_weight` are **frequency weights** $f_i$: row $i$ stands for $f_i$ identical observations. Fitting with frequency weights gives the same estimates, dispersion, standard errors (non-robust, robust and clustered) and information criteria as fitting on the data with row $i$ repeated $f_i$ times.

Both kinds of weights enter the objective, the score and the Fisher information as the product $f_i w_i$. They differ in the number of observations $n$, which enters the dispersion estimate, the finite-sample corrections of the robust and clustered covariance matrices, the `bic` and the `aicc`, and in the robust covariance matrix, whose "meat" $\sum_i f_i\, s_i s_i^\top$ (with $s_i$ the score of row $i$ under its precision weight) is linear in the frequency weights. The log likelihood of the normal, gamma, inverse Gaussian and Tweedie distributions is $\sum_i f_i\, \ell(y_i; \mu_i, \phi / w_i)$. For distributions whose dispersion is fixed (Poisson, binomial, negative binomial), precision weights change the variance away from that of the distribution, and the log likelihood is the quasi-likelihood $\sum_i f_i w_i\, \ell(y_i; \mu_i)$.

The non-robust covariance matrix is $\hat{\phi}\,(X^\top W X)^{-1}$ with $W$ the working weights; as $\hat{\phi}$ already divides by $n - k$, no further correction is applied. The robust covariance matrix is HC1, with correction $n / (n - k)$, and the clustered covariance matrix uses $\frac{G}{G - 1} \frac{n - 1}{n - k}$, where $G$ counts the clusters with at least one observation.

## Optimizers/solvers

There are three solvers implemented in `glum`:

* `lbfgs` - This solver uses the scipy `fmin_l_bfgs_b` optimizer to minimize L2-penalized GLMs. The L-BFGS solver does not work with L1-penalties. Because L-BFGS does not store the full Hessian, it can be particularly effective for very high dimensional problems with several thousand or more columns. For more details, see [the scipy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.fmin_l_bfgs_b.html).
* `irls-cd` and `irls-ls` - These solvers are both based on Iteratively Reweighted Least Squares (IRLS). IRLS proceeds by iteratively approximating the objective function with a quadratic, then solving that quadratic for the optimal update. For purely L2-penalized settings, the `irls-ls` uses a least squares inner solver for each quadratic subproblem. For problems that have any L1-penalty component, the `irls-cd` uses a coordinate descent inner solver for each quadratic subproblem. The IRLS-LS and IRLS-CD implementations largely follow the algorithm described in `newglmnet` (see references below).

### Convexity
The log-likelihood of an EDM is concave in its canonical parameter $\theta$, so the negative log-likelihood is convex in $\beta$ whenever the link is canonical ($\theta = \eta$), e.g. for normal-identity, Poisson-log and binomial-logit. Some non-canonical combinations are convex as well, e.g. gamma-log, Tweedie-log with $1 < p < 2$ and negative binomial-log, whose true negative Hessian is positive semi-definite (see [below](#gradient-and-hessian)). Others are not, e.g. inverse Gaussian-log and normal-log. Since the Fisher information is positive semi-definite, each IRLS subproblem is convex in either case.

An exception is multicollinearity (rank deficiency) in the design matrix, without an L2 component to the penalty. In that case, the problem will be only weakly convex and will have no unique miminum. This is not an arcane consideration, since we frequently generate rank deficiency by constructing multiple sets of one-hot encoded categorical variables. This can make evaluating different optimizers tricky, since they could converge to different equally good optima. The original `glmnet` paper suggests using at least a small L2 regularization component to remove "degeneracies and wild behavior."

### IRLS

We minimize the log likelihood using Iteratively Reweighted Least Squares (IRLS). IRLS can be justified by seeing it as taking a Newton step, but replacing the Hessian with the expected Hessian (Fisher information). See [below](#gradient-and-hessian) for which Hessian is used in which case.

In the `irls-cd` and `irls-ls` solvers, the outer loop is an IRLS iteration that forms a quadratic approximation to the negative loglikelihood. That is, we find `w` and `z` so that the problem can be expressed as:

```
min sum_i w_i (z_i - x_i beta)^2 + penalty
```

We exit when either the gradient is small (`gradient_tol`) or the step size is small (`step_size_tol`). Both of these tolerances are user configurable.

Once we have formed this quadratic approximation, an "inner solver" finds the minimum of the quadratic. In the `irls-ls` solver, the inner solver is simply a direct least squares solve.

See the `glmintro` reference for an excellent discussion of IRLS in the context of GLMs.

#### Gradient and Hessian { #gradient-and-hessian }

With $h = g^{-1}$, the gradient of the log-likelihood with respect to $\eta_i$ (with $\phi = 1$) is

$$
\frac{w_i\, h'(\eta_i)}{v(\mu_i)} (y_i - \mu_i).
$$

By default, i.e. for any combination of distribution and link not listed in the table below, we replace the negative Hessian by the Fisher information (the expected negative Hessian, `jorgensen` §3.4):

$$
\frac{w_i\, h'(\eta_i)^2}{v(\mu_i)}.
$$

The Fisher information is always positive semi-definite, which is not true in general for the true negative Hessian.

For common combinations of distribution and link, `glum` has faster specialized implementations. Most of them compute the same Fisher information as the default; the exception is gamma and Tweedie with $1 < p < 2$ with a log link, which use the true negative Hessian:

| Distribution and link | Hessian used |
| --- | --- |
| Normal, identity; Poisson, log; binomial, logit | Fisher information, which equals the true negative Hessian for these canonical links |
| Inverse Gaussian, log | Fisher information, since the true negative Hessian is not positive semi-definite in general |
| Negative binomial, log | Fisher information |
| Gamma, log; Tweedie with $1 < p < 2$, log | true negative Hessian, which is positive semi-definite in these cases |

### Coordinate Descent
With an L1 penalty, we use the `irls-cd` solver where the inner solver finds the minimum of the quadratic using coordinate descent. We exit the inner loop when the quadratic problem's gradient is small. The classic reference here is the `glmnet` paper.

However, coordinate descent is older than the glmnet paper, and is a simple idea. In a problem with data $y$ and $x$ and parameters "params", Coordinate Descent involves repeatedly optimizing one or several parameters while holding the rest fixed. Interestingly, Wikipedia [claims](https://en.wikipedia.org/wiki/Coordinate_descent#Applications) that coordinate descent is often overlooked among researchers because it is simple to implement, and they would rather work on something more interesting.

```python
"""
Cyclical coordinate descent with Newton-like steps and a
twice-differentiable objective function.
"""
def coordinate_descent_inner(y, x, params, grad_func, hess_func):
    for i, elt in enumerate(params):
        step = -grad_func(y, x, params) / hess_func(y, x, params)
        params[i] += step
    return params

def coordinate_descent(y, x, params, grad_func, hess_func,
                       convergence_func):
    while not convergence_func():
        params = coordinate_descent_inner(y, x, params, grad_func,
                                         hess_func)
    return params
```

In practice, the implementation is a bit more complicated when the objective function is not differentiable. See also the `coordinate_descent` reference below.

### Active set tracking

When penalizing with an L1-norm, it is common for many coefficients to be exactly zero. And, it is possible to predict during a given iteration which of those coefficients will stay zero. As a result, we track the "active set" consisting of all the coefficients that are either currently non-zero or likely to remain non-zero. We follow the outer loop active set tracking algorithm in the `newglmnet` reference. That paper refers to the same concept as "shrinkage", whereas the `glmnet` reference calls this the "active set". Currently, we have not yet implemented the inner loop active set tracking from the `newglmnet` reference.

## Matrix Types

Along with the GLM solvers, this package supports dense, sparse, categorical matrix types and mixtures of these types. Using the most efficient matrix representations massively improves performances.

For more details, see the [README for tabmat](https://github.com/Quantco/tabmat)

* We support dense matrices via standard numpy arrays.
* We support sparse CSR and CSC matrices via standard `scipy.sparse` objects. However, we have extended these operations with custom matrix-vector and sandwich product routines that are optimized and parallelized. A user does not need to modify their code to take advantage of this optimization. If a `scipy.sparse.csc_matrix` object is passed in, it will be automatically converted to a `SparseMatrix` object. This operation is almost free because no data needs to be copied.
* We implement a `CategoricalMatrix` object that efficiently represents these matrices without nearly as much overhead as a normal CSC or CSR sparse matrix.
* Finally, `SplitMatrix` allows mixing different matrix types for different columns to minimize overhead.

## Standardization

Internal to our solvers, all matrix types are wrapped in a `tabmat.StandardizedMatrix` which offsets columns to have mean zero and standard deviation one without modifying the matrix data itself. This avoids situations where modifying a matrix to have mean zero would result in losing the sparsity structure. It also avoids ever needing to copy or modify the input data matrix. As a result, excess memory usage is very low in `glum`.

References
----------

`glmnet` - [Regularization Paths for Generalized Linear Models via Coordinate Descent](https://doi.org/10.18637/jss.v033.i01), Jerome Friedman, Trevor Hastie and Robert Tibshirani, Journal of Statistical Software 33(1), 2010

`newglmnet` - [An Improved GLMNET for L1-regularized Logistic Regression](https://www.jmlr.org/papers/v13/yuan12a.html), Guo-Xun Yuan, Chia-Hua Ho and Chih-Jen Lin, Journal of Machine Learning Research 13, 1999–2030, 2012

`glmintro` - [Bryan Lewis on GLMs](https://bwlewis.github.io/GLM/)

`coordinate_descent` - [Coordinate Descent Algorithms](https://optimization-online.org/2014/12/4679/), Stephen J. Wright, Mathematical Programming 151(1), 3–34, 2015

`jorgensen` - [The Theory of Exponential Dispersion Models and Analysis of Deviance](https://impa.br/wp-content/uploads/2017/04/Mon_51.pdf), Bent Jørgensen, 2nd edition, Monografias de Matemática 51, IMPA, 1992

`glmbook` - [Generalized Linear Models](https://doi.org/10.1201/9780203753736), P. McCullagh and J. A. Nelder, 2nd edition, Routledge
