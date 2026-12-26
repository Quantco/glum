# Generate mgcv reference results for glum's GAM implementation.
#
# Run from the repository root:
#
#   pixi exec --spec r-base --spec r-mgcv --spec r-jsonlite \
#     Rscript tests/glm/gam_reference/generate.R
#
# Outputs (next to this script):
#   data.csv       training data shared by all cases (n = 200)
#   newdata.csv    prediction grid shared by all cases
#   basis_*.json   bases and penalties from smoothCon (first 100 rows of data.csv)
#   fit_*.json     fitted models: fixed smoothing parameters, REML (Newton) and
#                  REML (extended Fellner-Schall)
#
# See README.md for the conventions needed to compare against glum.

suppressMessages({
  library(mgcv)
  library(jsonlite)
})

out_dir <- local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(file_arg) == 1) dirname(normalizePath(file_arg)) else "."
})

meta <- list(
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  generated_by = "tests/glm/gam_reference/generate.R"
)

# Wrap vectors so that jsonlite keeps length-1 vectors as arrays.
vec <- function(x) if (is.null(x)) NULL else I(x)

write_case <- function(x, name) {
  path <- file.path(out_dir, paste0(name, ".json.gz"))
  json <- toJSON(
    c(list(meta = meta), x),
    digits = NA, auto_unbox = TRUE, matrix = "rowmajor", null = "null",
    na = "null", pretty = FALSE
  )
  con <- gzfile(path, "w")
  writeLines(json, con, useBytes = TRUE)
  close(con)
  cat(sprintf("wrote %-32s %7.1f KB\n", basename(path), file.size(path) / 1024))
}

# Data

set.seed(20261225)
n <- 200
x1 <- runif(n)
x2 <- runif(n)
x3 <- runif(n)
xc <- runif(n)
g <- factor(sample(sprintf("g%d", 1:8), n, replace = TRUE), levels = sprintf("g%d", 1:8))
g2 <- factor(sample(c("a", "b", "c"), n, replace = TRUE), levels = c("a", "b", "c"))
exposure <- runif(n, 0.5, 2)
w <- runif(n, 0.5, 2)

f1 <- sin(2 * pi * x1)
f2 <- exp(2 * x2) / 4 - 0.8
f3 <- 0.5 * (x3 - 0.5) # linear truth: its smoothing parameter should go to the cap
fc <- cos(2 * pi * xc)
u_g <- setNames(rnorm(8, sd = 0.5), levels(g))[as.character(g)]
amp_g2 <- c(a = 0.5, b = 1, c = 2)[as.character(g2)]

dat <- data.frame(
  x1 = x1, x2 = x2, x3 = x3, xc = xc, g = g, g2 = g2,
  exposure = exposure, w = w,
  y_gaussian = 1 + f1 + f2 + f3 + rnorm(n, sd = 0.5),
  y_poisson = rpois(n, exposure * exp(-0.5 + 0.5 * f1 + 0.5 * f2 + f3)),
  y_binomial = rbinom(n, 1, plogis(0.3 + f1 + 0.7 * fc)),
  y_gamma = rgamma(n, shape = 5, rate = 5 / exp(0.5 + 0.3 * f1 + 0.3 * f2)),
  y_tweedie = rTweedie(exp(0.3 + 0.5 * f1 + 0.3 * f2), p = 1.5, phi = 1),
  y_re = 1 + f1 + u_g + rnorm(n, sd = 0.5),
  y_re_poisson = rpois(n, exp(0.5 + 0.5 * f1 + u_g)),
  y_by = 1 + c(a = 0, b = 0.5, c = -0.5)[as.character(g2)] + amp_g2 * f1 + rnorm(n, sd = 0.3),
  y_te = sin(2 * pi * x1) * cos(pi * x2) + rnorm(n, sd = 0.3)
)
write.csv(dat, file.path(out_dir, "data.csv"), row.names = FALSE)

m <- 25
grid <- seq(0.02, 0.98, length.out = m)
newdat <- data.frame(
  x1 = grid, x2 = rev(grid), x3 = grid, xc = grid,
  g = factor(levels(g)[(seq_len(m) - 1) %% 8 + 1], levels = levels(g)),
  g2 = factor(levels(g2)[(seq_len(m) - 1) %% 3 + 1], levels = levels(g2)),
  exposure = 1
)
write.csv(newdat, file.path(out_dir, "newdata.csv"), row.names = FALSE)

# Bases and penalties

basis_case <- function(spec, data, label, covariate) {
  raw <- smoothCon(spec, data = data, absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
  abs <- smoothCon(spec, data = data, absorb.cons = TRUE, scale.penalty = FALSE)[[1]]
  sca <- smoothCon(spec, data = data, absorb.cons = TRUE, scale.penalty = TRUE)[[1]]
  knots <- if (!is.null(raw$knots)) raw$knots else raw$xp
  list(
    label = label,
    covariate = covariate,
    n = nrow(data),
    bs = class(raw)[1],
    bs_dim = raw$bs.dim,
    p_order = vec(raw$p.order),
    m = vec(raw$m),
    knots = vec(as.numeric(knots)),
    raw = list(
      X = raw$X, S = raw$S[[1]], C = raw$C,
      rank = raw$rank, null_space_dim = raw$null.space.dim
    ),
    absorbed = list(
      X = abs$X, S = abs$S[[1]],
      rank = abs$rank, null_space_dim = abs$null.space.dim
    ),
    # gam() scales penalties so that S has a norm comparable to X'X; the fitted
    # smoothing parameters refer to the scaled penalty.
    scaled = list(S = sca$S[[1]], S_scale = sca$S.scale),
    newdata_X_raw = PredictMat(raw, newdat),
    newdata_X_absorbed = PredictMat(abs, newdat),
    # Points outside the range of the training data.
    extrapolation_x = vec(extrap_x),
    extrapolation_X_raw = PredictMat(raw, extrap_dat(covariate)),
    extrapolation_X_absorbed = PredictMat(abs, extrap_dat(covariate))
  )
}

bdat <- dat[1:100, ]
extrap_x <- c(-0.3, -0.05, 1.05, 1.3)
extrap_dat <- function(covariate) setNames(data.frame(extrap_x), covariate)
write_case(basis_case(s(x1, bs = "ps", k = 10), bdat, "s(x1, bs='ps', k=10)", "x1"), "basis_ps")
write_case(basis_case(s(x1, bs = "ps", k = 20, m = c(3, 1)), bdat, "s(x1, bs='ps', k=20, m=c(3,1))", "x1"), "basis_ps_k20_m31")
write_case(basis_case(s(x1, bs = "cr", k = 10), bdat, "s(x1, bs='cr', k=10)", "x1"), "basis_cr")
write_case(basis_case(s(xc, bs = "cc", k = 10), bdat, "s(xc, bs='cc', k=10)", "xc"), "basis_cc")

# Fitted models

family_info <- function(fam) {
  list(family = fam$family, link = fam$link)
}

smooth_info <- function(b) {
  lapply(b$smooth, function(sm) {
    list(
      label = sm$label,
      bs = class(sm)[1],
      # 1-based, inclusive, into coefficients
      first_para = sm$first.para,
      last_para = sm$last.para,
      first_sp = sm$first.sp,
      last_sp = sm$last.sp,
      S = lapply(sm$S, unname),
      S_scale = sm$S.scale,
      rank = sm$rank,
      null_space_dim = sm$null.space.dim,
      knots = if (!is.null(sm$knots)) vec(as.numeric(sm$knots)) else if (!is.null(sm$xp)) vec(as.numeric(sm$xp)) else NULL
    )
  })
}

fit_summary <- function(b, store_model_matrix, full_cov) {
  s <- summary(b)
  pt <- predict(b, newdat, type = "terms", se.fit = TRUE)
  pl <- predict(b, newdat, type = "link", se.fit = TRUE)
  res <- list(
    method = b$method,
    optimizer = paste(b$optimizer, collapse = "/"),
    converged = isTRUE(b$converged),
    outer_iterations = if (!is.null(b$outer.info$iter)) b$outer.info$iter else NULL,
    coef_names = vec(names(coef(b))),
    coefficients = vec(unname(coef(b))),
    sp = vec(unname(b$full.sp)),
    sp_names = vec(names(b$full.sp)),
    scale = b$sig2,
    # The scale that maximizes the REML criterion (only for REML fits).
    reml_scale = if (!is.null(b$reml.scale)) b$reml.scale else NULL,
    scale_estimated = isTRUE(b$scale.estimated),
    deviance = b$deviance,
    null_deviance = b$null.deviance,
    # For REML/ML this is the criterion mgcv minimizes (negative log restricted
    # likelihood, up to mgcv's constants); for fixed sp it is GCV/UBRE.
    criterion = as.numeric(b$gcv.ubre),
    edf = vec(unname(b$edf)),
    edf1 = vec(unname(b$edf1)),
    edf_total = sum(b$edf),
    Vp = unname(b$Vp),
    linear_predictors = vec(unname(b$linear.predictors)),
    smooth_edf = vec(vapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para]), numeric(1))),
    s_table = if (!is.null(s$s.table)) list(
      rows = vec(rownames(s$s.table)),
      columns = vec(colnames(s$s.table)),
      values = unname(s$s.table)
    ) else NULL,
    newdata_terms = list(
      columns = vec(colnames(pt$fit)),
      fit = unname(pt$fit),
      se = unname(pt$se.fit)
    ),
    newdata_link = list(fit = vec(unname(pl$fit)), se = vec(unname(pl$se.fit)))
  )
  if (full_cov) {
    res$Ve <- unname(b$Ve)
    if (!is.null(b$Vc)) res$Vc <- unname(b$Vc)
  }
  if (store_model_matrix) res$model_matrix <- unname(model.matrix(b))
  res
}

fit_case <- function(name, formula, family, weights = NULL, fixed_sp = NULL,
                     optimizers = c("newton", "efs"), notes = NULL,
                     extra_args = list()) {
  base <- list(
    formula = deparse1(formula),
    family = family_info(family),
    weights = if (is.null(weights)) NULL else weights,
    notes = notes,
    extra_args = if (length(extra_args)) extra_args else NULL,
    fits = list()
  )
  args <- c(list(formula = formula, family = family, data = dat), extra_args)
  if (!is.null(weights)) args$weights <- dat[[weights]]
  if (!is.null(fixed_sp)) {
    b <- do.call(gam, c(args, list(sp = fixed_sp)))
    # Smooth structure and penalties do not depend on the smoothing parameters,
    # so they are stored once per case.
    base$smooths <- smooth_info(b)
    base$fixed_sp <- vec(fixed_sp)
    base$fits$fixed <- fit_summary(b, store_model_matrix = TRUE, full_cov = TRUE)
  }
  for (opt in optimizers) {
    b <- tryCatch(
      do.call(gam, c(args, list(method = "REML", optimizer = if (opt == "newton") c("outer", "newton") else "efs"))),
      error = function(e) e
    )
    base$fits[[paste0("reml_", opt)]] <- if (inherits(b, "error")) {
      list(error = conditionMessage(b))
    } else {
      fit_summary(b, store_model_matrix = FALSE, full_cov = opt == "newton")
    }
  }
  write_case(base, name)
}

fit_case(
  "fit_gaussian",
  y_gaussian ~ s(x1, bs = "ps") + s(x2, bs = "cr") + s(x3, bs = "ps"),
  gaussian(), weights = "w", fixed_sp = c(1, 10, 100),
  notes = "s(x3) has a linear truth; its REML smoothing parameter is large."
)
fit_case(
  "fit_poisson",
  y_poisson ~ s(x1, bs = "ps") + s(x2, bs = "cr") + s(x3, bs = "ps") + offset(log(exposure)),
  poisson(), fixed_sp = c(1, 10, 100)
)
fit_case(
  "fit_binomial",
  y_binomial ~ s(x1, bs = "ps") + s(xc, bs = "cc"),
  binomial(), fixed_sp = c(1, 1)
)
fit_case(
  "fit_gamma",
  y_gamma ~ s(x1, bs = "ps") + s(x2, bs = "cr"),
  Gamma(link = "log"), weights = "w", fixed_sp = c(1, 10),
  notes = "Non-canonical link; mgcv's Vp still uses Fisher (expected) weights."
)
fit_case(
  "fit_tweedie",
  y_tweedie ~ s(x1, bs = "ps") + s(x2, bs = "cr"),
  Tweedie(p = 1.5, link = "log"), fixed_sp = c(1, 10),
  notes = "Tweedie power fixed at 1.5."
)
fit_case(
  "fit_re_gaussian",
  y_re ~ s(x1, bs = "ps") + s(g, bs = "re"),
  gaussian(), fixed_sp = c(1, 1),
  notes = "Random intercept for g; gam.vcomp gives the variance components."
)
fit_case(
  "fit_re_poisson",
  y_re_poisson ~ s(x1, bs = "ps") + s(g, bs = "re"),
  poisson(), fixed_sp = c(1, 1)
)
fit_case(
  "fit_re2_gaussian",
  y_re ~ s(x1, bs = "ps") + s(g, bs = "re") + s(g2, bs = "re"),
  gaussian(), fixed_sp = c(1, 1, 1),
  notes = "Two random effects (g2 has no effect): covers the second branch of reTest."
)
fit_case(
  "fit_re2_poisson",
  y_re_poisson ~ s(x1, bs = "ps") + s(g, bs = "re") + s(g2, bs = "re"),
  poisson(), fixed_sp = c(1, 1, 1),
  notes = "As fit_re2_gaussian with a known scale."
)
fit_case(
  "fit_by_gaussian",
  y_by ~ g2 + s(x1, bs = "ps", by = g2),
  gaussian(), fixed_sp = c(1, 1, 1),
  notes = "One smooth per level of g2, each with its own smoothing parameter."
)
fit_case(
  "fit_te_gaussian",
  y_te ~ te(x1, x2, bs = "ps", k = c(6, 6)),
  gaussian(), fixed_sp = c(1, 1),
  notes = "Tensor product: two penalties and two smoothing parameters on one block."
)
fit_case(
  "fit_select_gaussian",
  y_gaussian ~ s(x1, bs = "ps") + s(x2, bs = "cr") + s(x3, bs = "ps"),
  gaussian(), weights = "w", fixed_sp = c(1, 1, 10, 1, 100, 1),
  extra_args = list(select = TRUE),
  notes = "select = TRUE: each smooth gets a second penalty on its null space."
)
fit_case(
  "fit_overlap_gaussian",
  y_te ~ s(x1, bs = "ps") + s(x2, bs = "ps") + te(x1, x2, bs = "ps", k = c(5, 5)),
  gaussian(), fixed_sp = c(1, 1, 1, 1),
  notes = "te(x1, x2) contains the main effects; mgcv deletes dependent columns of te()."
)
fit_case(
  "fit_overlap_poisson",
  y_poisson ~ s(x1, bs = "cr") + te(x1, x2) + offset(log(exposure)),
  poisson(), fixed_sp = c(1, 1, 1),
  notes = "Partial overlap: the cr margins of te() have different knots than s(x1)."
)
fit_case(
  "fit_overlap_by_gaussian",
  y_by ~ g2 + s(x1, bs = "ps") + s(x1, bs = "ps", by = g2),
  gaussian(), fixed_sp = c(1, 1, 1, 1),
  notes = "The factor by smooths together contain s(x1)."
)

# Variance components for the random-effect fits (REML, Newton).
vc <- lapply(c(gaussian = "y_re", poisson = "y_re_poisson"), function(resp) {
  fam <- if (resp == "y_re") gaussian() else poisson()
  b <- gam(as.formula(paste(resp, "~ s(x1, bs = 'ps') + s(g, bs = 're')")),
           family = fam, data = dat, method = "REML")
  vc <- gam.vcomp(b)$vc
  # Rows: one per smooth component plus "scale" (the residual standard
  # deviation for the Gaussian family). Columns: std.dev, lower, upper.
  list(
    rows = vec(rownames(vc)),
    std_dev = vec(unname(vc[, "std.dev"])),
    lower = vec(unname(vc[, "lower"])),
    upper = vec(unname(vc[, "upper"])),
    sp = vec(unname(b$sp))
  )
})
write_case(list(vcomp = vc), "vcomp_re")
