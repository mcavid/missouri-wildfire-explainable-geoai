# Spatially held-out negative-binomial check of the two upper RF score classes.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
here <- dirname(normalizePath(script))
root <- normalizePath(file.path(here, "../.."))
read_project <- function(path) read.csv(file.path(root, path), stringsAsFactors = FALSE)

cells <- read_project("data/missouri_wildfire_model_encoded.csv")
folds <- read_project("results/reproducibility/outer_fold_assignments.csv")
geo <- read_project("revision/ecoregions/cell_geographical_context.csv")
audit <- read_project("revision/inventory/grid_count_verification.csv")
published <- read_project("results/table4_nested_oof_susceptibility_validation.csv")
cuts <- read_project("revision/class_boundaries/quintile_boundaries.csv")

stopifnot(nrow(cells) == 7229L, !anyDuplicated(cells$grid_id),
          identical(cells$grid_id, folds$grid_id), identical(cells$block_id, folds$block_id),
          identical(cells$grid_id, geo$grid_id), identical(cells$grid_id, audit$grid_id),
          identical(cells$fire_count, audit$reconstructed_fire_count),
          all(cells$fire_presence == (cells$fire_count > 0)), sum(cells$fire_count) == 11369L,
          length(unique(folds$block_id)) == 94L,
          all(tapply(folds$outer_fold, folds$block_id, function(x) length(unique(x))) == 1L))
labels <- c("Very Low", "Low", "Moderate", "High", "Very High")
stopifnot(identical(published$nested_oof_class, labels),
          identical(cuts$percentile, seq(0L, 100L, 20L)),
          max(abs(quantile(cells$rf_nested_oof_prob, cuts$percentile / 100, type = 7) -
                  cuts$nested_rf_out_of_fold_score)) < 1e-12)
quintile <- cut(cells$rf_nested_oof_prob, cuts$nested_rf_out_of_fold_score,
                labels = labels, right = TRUE, include.lowest = TRUE)
stopifnot(!anyNA(quintile), all(table(quintile) == published$Cells),
          all(tapply(cells$fire_presence, quintile, sum) == published$Fire_Positive_Cells),
          all(tapply(cells$fire_count, quintile, sum) == published$Total_Fires))

# Retain the ecological meaning of sparse land-cover and fuel classes by
# combining their indicators within a fixed set of named groups.
group_indicators <- function(prefix, groups) {
    cols <- unlist(lapply(groups, function(codes) paste0(prefix, codes)), use.names = FALSE)
    stopifnot(setequal(cols, grep(paste0("^", prefix), names(cells), value = TRUE)),
              all(as.matrix(cells[cols]) %in% 0:1))
    membership <- sapply(groups, function(codes) rowSums(cells[paste0(prefix, codes)]))
    stopifnot(all(rowSums(membership) == 1L))
    factor(names(groups)[max.col(membership, ties.method = "first")], levels = names(groups))
}
cover <- group_indicators("lc_", list(forest = 41:43, developed = 22:24, water = 11,
                                      pasture_hay = 81, crops = 82, wetlands = c(90, 95)))
fuel <- group_indicators("fuel_", list(grass = c(102, 103), timber_litter = c(182, 185, 186, 188, 189),
                                       urban = 91, agricultural = 93, water = 98))
continuous <- c("elevation", "slope", "northness", "eastness", "canopy", "ndvi",
                "temperature", "precipitation", "pdsi", "wind", "road_distance")
area <- geo$cell_area_km2
stopifnot(all(is.finite(area) & area > 0 & area <= 25.000001), all(cells$population >= 0))
design <- data.frame(count = cells$fire_count, cells[continuous],
                     log_population_density = log1p(cells$population / area), cover, fuel,
                     log_area_fraction = log(area / 25))
numeric_terms <- c(continuous, "log_population_density")
formula_nb <- reformulate(c(numeric_terms, "cover", "fuel", "offset(log_area_fraction)"),
                          response = "count")

pred <- data.frame(grid_id = cells$grid_id, block_id = folds$block_id, outer_fold = folds$outer_fold,
                   rf_oof_class = quintile, observed = cells$fire_count, expected = NA_real_)
fold_ids <- sort(unique(folds$outer_fold))
stopifnot(identical(fold_ids, 1:5))
fit_info <- list()
for (k in fold_ids) {
    test <- folds$outer_fold == k
    train <- design[!test, ]
    holdout <- design[test, ]
    stopifnot(!any(folds$block_id[test] %in% folds$block_id[!test]),
              all(table(train$cover) > 0), all(table(train$fuel) > 0))
    scaled <- scale(train[numeric_terms])
    train[numeric_terms] <- as.data.frame(scaled)
    holdout[numeric_terms] <- as.data.frame(scale(holdout[numeric_terms],
                  center = attr(scaled, "scaled:center"), scale = attr(scaled, "scaled:scale")))
    fit <- MASS::glm.nb(formula_nb, data = train, link = log, na.action = na.fail,
                        control = glm.control(maxit = 100, epsilon = 1e-10))
    stopifnot(fit$converged, is.null(fit$th.warn), fit$rank == length(coef(fit)),
              all(is.finite(coef(fit))), is.finite(fit$theta), fit$theta > 0)
    mu <- unname(predict(fit, newdata = holdout[names(holdout) != "count"], type = "response"))
    stopifnot(length(mu) == sum(test), all(is.finite(mu) & mu > 0), all(is.na(pred$expected[test])))
    pred$expected[test] <- mu
    fit_info[[k]] <- data.frame(outer_fold = k, train_cells = nrow(train), test_cells = nrow(holdout),
                                train_blocks = length(unique(folds$block_id[!test])),
                                test_blocks = length(unique(folds$block_id[test])),
                                theta = fit$theta, alpha = 1 / fit$theta,
                                test_mae = mean(abs(holdout$count - mu)),
                                test_rmse = sqrt(mean((holdout$count - mu)^2)))
}
stopifnot(!anyNA(pred$expected))

summarize_classes <- function(data, fold) {
    do.call(rbind, lapply(labels, function(label) {
        d <- data[data$rf_oof_class == label, ]
        stopifnot(nrow(d) > 0, any(d$observed > 0))
        data.frame(outer_fold = fold, rf_oof_class = label, cells = nrow(d),
                   positive_cells = sum(d$observed > 0), observed_total = sum(d$observed),
                   expected_total = sum(d$expected), observed_per_cell = mean(d$observed),
                   expected_per_cell = mean(d$expected),
                   observed_per_positive_cell = mean(d$observed[d$observed > 0]))
    }))
}
pooled <- summarize_classes(pred, "Pooled")
by_fold <- do.call(rbind, lapply(fold_ids, function(k) summarize_classes(pred[pred$outer_fold == k, ], k)))
stopifnot(all(pooled$cells == published$Cells), all(pooled$observed_total == published$Total_Fires))

# In each draw both classes and both series use the same sampled test blocks.
# Use means per cell because resampling changes the relative sizes of the classes.
set.seed(20261122)
draws <- 5000L
resampled <- matrix(0, nrow = draws, ncol = 6L,
                    dimnames = list(NULL, c("nh", "nv", "oh", "ov", "eh", "ev")))
for (k in fold_ids) {
    d <- pred[pred$outer_fold == k, ]
    high <- as.integer(d$rf_oof_class == "High")
    very_high <- as.integer(d$rf_oof_class == "Very High")
    totals <- rowsum(cbind(high, very_high, high * d$observed, very_high * d$observed,
                           high * d$expected, very_high * d$expected), d$block_id)
    nblocks <- nrow(totals)
    weights <- t(rmultinom(draws, size = nblocks, prob = rep(1, nblocks)))
    resampled[] <- resampled + weights %*% totals
}
stopifnot(all(resampled[, c("nh", "nv")] > 0))
observed_draw <- resampled[, "oh"] / resampled[, "nh"] - resampled[, "ov"] / resampled[, "nv"]
expected_draw <- resampled[, "eh"] / resampled[, "nh"] - resampled[, "ev"] / resampled[, "nv"]
high <- pooled[pooled$rf_oof_class == "High", ]
very_high <- pooled[pooled$rf_oof_class == "Very High", ]
observed_gap <- high$observed_per_cell - very_high$observed_per_cell
expected_gap <- high$expected_per_cell - very_high$expected_per_cell
gap_draws <- cbind(observed = observed_draw, expected = expected_draw,
                   observed_minus_expected = observed_draw - expected_draw)
contrast <- data.frame(series = colnames(gap_draws),
                       high_minus_very_high_per_cell = c(observed_gap, expected_gap, observed_gap - expected_gap),
                       block_resample_p025 = apply(gap_draws, 2, quantile, probs = 0.025),
                       block_resample_p975 = apply(gap_draws, 2, quantile, probs = 0.975))

write.csv(pred, file.path(here, "held_out_counts.csv"), row.names = FALSE)
write.csv(do.call(rbind, fit_info), file.path(here, "fold_diagnostics.csv"), row.names = FALSE)
write.csv(rbind(pooled, by_fold), file.path(here, "counts_by_rf_class.csv"), row.names = FALSE)
write.csv(contrast, file.path(here, "high_very_high_contrast.csv"), row.names = FALSE)
print(pooled, row.names = FALSE, digits = 6)
print(contrast, row.names = FALSE, digits = 6)
