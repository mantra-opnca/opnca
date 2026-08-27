#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

plot_morphometry_curves <- function(curve_df, output_png, title_text, subtitle_text, x_label = "Actual time (h)", y_label = "Concentration (mg/L)", ncol = 4, log_scale = FALSE) {
  required <- c("subject", "actual_time", "observed_concentration", "reconstructed_mean", "reconstructed_interval_lower", "reconstructed_interval_upper")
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
  curve_df <- curve_df[order(curve_df$subject, curve_df$actual_time), ]
  
  if (log_scale) {
    curve_df <- curve_df[curve_df$actual_time > 0, ]
    curve_df$reconstructed_interval_lower <- pmax(curve_df$reconstructed_interval_lower, 1e-4)
    curve_df$reconstructed_mean <- pmax(curve_df$reconstructed_mean, 1e-4)
  }
  observed <- curve_df[!is.na(curve_df$observed_concentration), ]
  if (log_scale) {
    observed <- observed[observed$observed_concentration > 0, ]
  }

  observed_colour <- "#2166AC"
  predicted_colour <- "#B2182B"

  p <- ggplot(curve_df, aes(x = actual_time)) +
    geom_ribbon(
      aes(ymin = reconstructed_interval_lower, ymax = reconstructed_interval_upper, fill = "TNO-Morph 95% interval"),
      alpha = 0.20,
      colour = NA
    ) +
    geom_line(
      aes(y = reconstructed_mean, colour = "Morphometry median"),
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
      breaks = c("Observed", "Morphometry median"),
      values = c("Observed" = observed_colour, "Morphometry median" = predicted_colour)
    ) +
    scale_fill_manual(
      name = NULL,
      values = c("TNO-Morph 95% interval" = predicted_colour)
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
  df <- as.data.frame(rep_data$full_profile_curve)
  
  if (nrow(df) == 0) next
  
  # For datasets with hundreds of profiles (like mavoglurant), take top 16 for legible facet wrap
  all_subj <- unique(df$subject)
  if (length(all_subj) > 16) {
    df <- df[df$subject %in% all_subj[1:16], ]
  }
  
  # 1. Linear plot
  linear_png <- file.path(reports_dir, paste0(dataset_name, "_morphometry_observed_vs_clean.png"))
  plot_morphometry_curves(
    df,
    linear_png,
    title_text = paste0("Cohort Morphometry (TNO-Morph): ", toupper(dataset_name)),
    subtitle_text = sprintf("Cohort shape manifold reconstruction (N=%d profiles shown, M=1000 draws, 95%% CI)", length(unique(df$subject))),
    log_scale = FALSE
  )
  
  # 2. Semi-log plot
  log_png <- file.path(reports_dir, paste0(dataset_name, "_morphometry_observed_vs_clean_log.png"))
  plot_morphometry_curves(
    df,
    log_png,
    title_text = paste0("Cohort Morphometry (TNO-Morph, Semi-Log): ", toupper(dataset_name)),
    subtitle_text = sprintf("Cohort shape manifold reconstruction (N=%d profiles shown, M=1000 draws, 95%% CI)", length(unique(df$subject))),
    log_scale = TRUE
  )
}
cat("Morphometry artifact generation complete!\n")
