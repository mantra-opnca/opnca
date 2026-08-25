args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 3L) {
  stop(
    "usage: Rscript scripts/plot_theoph_reconstruction.R ",
    "THEOPH_REPORT.json OUTPUT.png [MODEL_LABEL]"
  )
}

model_label <- if (length(args) == 3L) args[[3L]] else "ML-reconstructed"

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("the ggplot2 package is required")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("the jsonlite package is required")
}

report <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = TRUE)
curve <- report$full_profile_curve
required <- c(
  "subject",
  "actual_time",
  "observed_concentration",
  "reconstructed_mean",
  "reconstructed_interval_lower",
  "reconstructed_interval_upper"
)
if (!is.data.frame(curve) || !all(required %in% names(curve))) {
  stop(
    "the report must contain full_profile_curve with columns: ",
    paste(required, collapse = ", ")
  )
}

subject_levels <- as.character(sort(unique(as.integer(curve$subject))))
curve$subject <- factor(curve$subject, levels = subject_levels)
curve <- curve[order(curve$subject, curve$actual_time), ]
observed <- curve[!is.na(curve$observed_concentration), ]

observed_colour <- "#2166AC"
predicted_colour <- "#B2182B"

plot <- ggplot2::ggplot(curve, ggplot2::aes(x = actual_time)) +
  ggplot2::geom_ribbon(
    ggplot2::aes(
      ymin = reconstructed_interval_lower,
      ymax = reconstructed_interval_upper,
      fill = "ML 90% interval"
    ),
    alpha = 0.20,
    colour = NA
  ) +
  ggplot2::geom_line(
    ggplot2::aes(
      y = reconstructed_mean,
      colour = "Reconstructed median"
    ),
    linewidth = 0.8
  ) +
  ggplot2::geom_line(
    data = observed,
    ggplot2::aes(
      y = observed_concentration,
      colour = "Observed"
    ),
    linewidth = 0.65
  ) +
  ggplot2::geom_point(
    data = observed,
    ggplot2::aes(
      y = observed_concentration,
      colour = "Observed"
    ),
    size = 1.7
  ) +
  ggplot2::facet_wrap(
    ~subject,
    ncol = 4L,
    labeller = ggplot2::labeller(subject = function(x) paste("Subject", x))
  ) +
  ggplot2::scale_colour_manual(
    name = NULL,
    breaks = c("Observed", "Reconstructed median"),
    values = c(
      "Observed" = observed_colour,
      "Reconstructed median" = predicted_colour
    )
  ) +
  ggplot2::scale_fill_manual(
    name = NULL,
    values = c("ML 90% interval" = predicted_colour)
  ) +
  ggplot2::scale_x_continuous(breaks = c(0, 6, 12, 18, 24)) +
  ggplot2::scale_y_continuous(
    limits = c(0, NA),
    expand = ggplot2::expansion(mult = c(0, 0.06))
  ) +
  ggplot2::labs(
    title = paste("Observed versus", model_label, "Theoph profiles"),
    subtitle = paste(
      "Reconstruction is the median of 50 coherent clean-profile draws;",
      "shading is the empirical 90% interval"
    ),
    x = "Actual time (h)",
    y = "Concentration (mg/L)",
    caption = paste(
      "Development diagnostic (2026-08-25); not untouched external validation.",
      "The reconstruction was conditioned on each complete measured profile."
    )
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    plot.title = ggplot2::element_text(face = "bold", size = 16),
    plot.subtitle = ggplot2::element_text(colour = "#444444"),
    plot.caption = ggplot2::element_text(colour = "#555555", hjust = 0),
    strip.text = ggplot2::element_text(face = "bold"),
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major = ggplot2::element_line(colour = "#E2E2E2", linewidth = 0.35),
    panel.spacing = grid::unit(1.0, "lines"),
    legend.position = "top",
    legend.justification = "left"
  )

ggplot2::ggsave(
  filename = args[[2L]],
  plot = plot,
  width = 12,
  height = 8.4,
  units = "in",
  dpi = 180,
  bg = "white"
)
