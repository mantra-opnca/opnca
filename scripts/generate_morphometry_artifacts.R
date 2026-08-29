#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

# Plots two smoothness levels (the config default and a 3x-smoother alternative,
# both produced by crates/opnca-ml/examples/evaluate_morphometry_datasets.rs)
# overlaid on the same panel, so an end user can see what tuning
# `--base-smoothing-penalty` up actually looks like, not just read a number.
plot_morphometry_curves_dual <- function(curve_df, output_png, title_text, subtitle_text,
                                          default_label, smoother_label,
                                          x_label = "Actual time (h)", y_label = "Concentration (mg/L)",
                                          ncol = 4, log_scale = FALSE) {
  required <- c("subject", "actual_time", "observed_concentration", "reconstructed_mean",
                "reconstructed_interval_lower", "reconstructed_interval_upper", "smoothness")
  if (!all(required %in% names(curve_df))) {
    stop("curve_df missing required columns")
  }

  subj_unique <- unique(curve_df$subject)
  num_subj <- suppressWarnings(as.numeric(gsub("[^0-9]", "", subj_unique)))
  if (!any(is.na(num_subj))) {
    subj_order <- subj_unique[order(num_subj)]
  } else {
    subj_order <- sort(subj_unique)
  }
  curve_df$subject <- factor(curve_df$subject, levels = subj_order)
  curve_df <- curve_df[order(curve_df$subject, curve_df$smoothness, curve_df$actual_time), ]

  if (log_scale) {
    curve_df <- curve_df[curve_df$actual_time > 0, ]
    curve_df$reconstructed_interval_lower <- pmax(curve_df$reconstructed_interval_lower, 1e-4)
    curve_df$reconstructed_mean <- pmax(curve_df$reconstructed_mean, 1e-4)
  }

  # Observed points/line are identical across smoothness levels (the raw input data
  # doesn't change) -- take just one copy so they aren't drawn twice on top of
  # themselves.
  observed <- curve_df[curve_df$smoothness == default_label & !is.na(curve_df$observed_concentration), ]
  if (log_scale) {
    observed <- observed[observed$observed_concentration > 0, ]
  }

  observed_colour <- "#2166AC"
  default_colour <- "#B2182B"
  smoother_colour <- "#1B7837"

  series_levels <- c("Observed", default_label, smoother_label)
  series_colours <- stats::setNames(c(observed_colour, default_colour, smoother_colour), series_levels)

  p <- ggplot(curve_df, aes(x = actual_time)) +
    geom_ribbon(
      aes(ymin = reconstructed_interval_lower, ymax = reconstructed_interval_upper, fill = smoothness),
      alpha = 0.18,
      colour = NA
    ) +
    geom_line(
      aes(y = reconstructed_mean, colour = smoothness),
      linewidth = 0.85
    ) +
    geom_line(
      data = observed,
      aes(y = observed_concentration, colour = "Observed"),
      linewidth = 0.65
    ) +
    geom_point(
      data = observed,
      aes(y = observed_concentration, colour = "Observed"),
      size = 1.7
    ) +
    facet_wrap(~subject, ncol = ncol, scales = if (log_scale) "free" else "free_y") +
    scale_colour_manual(
      name = NULL,
      breaks = series_levels,
      values = series_colours
    ) +
    scale_fill_manual(
      name = NULL,
      breaks = c(default_label, smoother_label),
      values = series_colours[c(default_label, smoother_label)]
    ) +
    labs(
      title = title_text,
      subtitle = subtitle_text,
      x = x_label,
      y = y_label
    ) +
    theme_bw(base_size = 11) +
    theme(
      plot.title = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(size = 10, colour = "#444444"),
      strip.background = element_rect(fill = "#F0F0F0", colour = "#CCCCCC"),
      strip.text = element_text(face = "bold", size = 9),
      legend.position = "bottom",
      legend.box = "horizontal",
      panel.grid.minor = element_blank()
    )

  if (log_scale) {
    p <- p + scale_y_log10()
  }

  n_subj <- length(subj_unique)
  n_rows <- ceiling(n_subj / ncol)
  plot_height <- max(4, n_rows * 2.2)
  plot_width <- max(7, min(14, ncol * 2.8))

  dir.create(dirname(output_png), recursive = TRUE, showWarnings = FALSE)
  ggsave(output_png, plot = p, width = plot_width, height = plot_height, dpi = 300)
  cat(sprintf("Rendered: %s\n", output_png))
}

args <- commandArgs(trailingOnly = TRUE)
reports_dir <- if (length(args) >= 1) args[1] else "validation/ml/morphometry"

json_files <- list.files(reports_dir, pattern = "_morphometry_report\\.json$", full.names = TRUE)

for (json_path in json_files) {
  cat(sprintf("Processing report: %s\n", json_path))
  rep_data <- fromJSON(json_path)
  dataset_name <- rep_data$dataset_name

  if (is.null(rep_data$smoother_full_profile_curve) || is.null(rep_data$base_smoothing_penalty)) {
    warning(sprintf(
      "%s has no smoother_full_profile_curve/base_smoothing_penalty fields -- re-run `cargo run -p opnca-ml --example evaluate_morphometry_datasets --release` first. Skipping.",
      json_path
    ))
    next
  }

  default_df <- as.data.frame(rep_data$full_profile_curve)
  smoother_df <- as.data.frame(rep_data$smoother_full_profile_curve)
  if (nrow(default_df) == 0) next

  default_label <- sprintf("Default (λ₀=%.0f)", rep_data$base_smoothing_penalty)
  smoother_label <- sprintf("Smoother (λ₀=%.0f)", rep_data$smoother_base_smoothing_penalty)
  default_df$smoothness <- default_label
  smoother_df$smoothness <- smoother_label
  df <- rbind(default_df, smoother_df)
  df$smoothness <- factor(df$smoothness, levels = c(default_label, smoother_label))

  # For datasets with hundreds of profiles (like mavoglurant), take top 16 for legible facet wrap
  all_subj <- unique(default_df$subject)
  if (length(all_subj) > 16) {
    df <- df[df$subject %in% all_subj[1:16], ]
  }

  subtitle <- sprintf(
    "Cohort shape manifold reconstruction (N=%d profiles shown, M=1000 draws, 95%% CI) — two smoothing levels shown; tune --base-smoothing-penalty to move between them",
    length(unique(df$subject))
  )

  # 1. Linear plot
  linear_png <- file.path(reports_dir, paste0(dataset_name, "_morphometry_observed_vs_clean.png"))
  plot_morphometry_curves_dual(
    df,
    linear_png,
    title_text = paste0("Cohort Morphometry (TNO-Morph): ", toupper(dataset_name)),
    subtitle_text = subtitle,
    default_label = default_label,
    smoother_label = smoother_label,
    log_scale = FALSE
  )

  # 2. Semi-log plot
  log_png <- file.path(reports_dir, paste0(dataset_name, "_morphometry_observed_vs_clean_log.png"))
  plot_morphometry_curves_dual(
    df,
    log_png,
    title_text = paste0("Cohort Morphometry (TNO-Morph, Semi-Log): ", toupper(dataset_name)),
    subtitle_text = subtitle,
    default_label = default_label,
    smoother_label = smoother_label,
    log_scale = TRUE
  )
}
cat("Morphometry artifact generation complete!\n")
