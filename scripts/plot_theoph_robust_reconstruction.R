args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(2L, 3L)) {
  stop(
    "usage: Rscript scripts/plot_theoph_robust_reconstruction.R ",
    "THEOPH_REPORT.json OUTPUT.png [STATUS_LABEL]"
  )
}

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("the ggplot2 package is required")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("the jsonlite package is required")
}

report <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = TRUE)
status_label <- if (length(args) == 3L) args[[3L]] else "research candidate"
curve <- report$full_profile_curve
required <- c(
  "subject", "actual_time", "observed_concentration", "reconstructed_mean",
  "reconstructed_interval_lower", "reconstructed_interval_upper",
  "contamination_probability", "profile_recommended_for_use"
)
if (!is.data.frame(curve) || !all(required %in% names(curve))) {
  stop("the report does not contain the robust full-profile curve fields")
}

threshold <- 0.45
subject_levels <- as.character(sort(unique(as.integer(curve$subject))))
review_only <- stats::setNames(
  vapply(
    subject_levels,
    function(subject) {
      any(!curve$profile_recommended_for_use[curve$subject == subject])
    },
    logical(1)
  ),
  subject_levels
)
panel_labels <- stats::setNames(
  paste0(
    "Subject ", subject_levels,
    ifelse(review_only[subject_levels], " · OOD/review only", "")
  ),
  subject_levels
)
curve$subject <- factor(curve$subject, levels = subject_levels)
curve <- curve[order(curve$subject, curve$actual_time), ]
observed <- curve[is.finite(curve$observed_concentration), , drop = FALSE]
flagged <- curve[
  is.finite(curve$observed_concentration) &
  is.finite(curve$contamination_probability) &
    curve$contamination_probability >= threshold,
  ,
  drop = FALSE
]

observed_colour <- "#2166AC"
clean_colour <- "#B2182B"
flag_colour <- "#E69F00"

plot <- ggplot2::ggplot(curve, ggplot2::aes(x = actual_time)) +
  ggplot2::geom_ribbon(
    ggplot2::aes(
      ymin = reconstructed_interval_lower,
      ymax = reconstructed_interval_upper,
      fill = "Clean 90% draw interval"
    ),
    alpha = 0.18,
    colour = NA
  ) +
  ggplot2::geom_line(
    ggplot2::aes(y = reconstructed_mean, colour = "Clean median"),
    linewidth = 0.85
  ) +
  ggplot2::geom_line(
    data = observed,
    ggplot2::aes(y = observed_concentration, colour = "Observed"),
    linewidth = 0.55
  ) +
  ggplot2::geom_point(
    data = observed,
    ggplot2::aes(y = observed_concentration, colour = "Observed"),
    size = 1.5
  ) +
  ggplot2::geom_point(
    data = flagged,
    ggplot2::aes(y = observed_concentration),
    shape = 21,
    size = 3.2,
    stroke = 1.1,
    colour = flag_colour,
    fill = NA
  ) +
  ggplot2::facet_wrap(
    ~subject,
    ncol = 4L,
    labeller = ggplot2::labeller(subject = panel_labels)
  ) +
  ggplot2::scale_colour_manual(
    name = NULL,
    breaks = c("Observed", "Clean median"),
    values = c("Observed" = observed_colour, "Clean median" = clean_colour)
  ) +
  ggplot2::scale_fill_manual(
    name = NULL,
    values = c("Clean 90% draw interval" = clean_colour)
  ) +
  ggplot2::scale_x_continuous(breaks = c(0, 6, 12, 18, 24)) +
  ggplot2::scale_y_continuous(
    limits = c(0, NA),
    expand = ggplot2::expansion(mult = c(0, 0.06))
  ) +
  ggplot2::labs(
    title = "Observed versus reconstructed Theoph profiles",
    subtitle = paste(
      status_label,
      "·",
      "Orange rings: contamination probability ≥ 0.45.",
      "OOD panels violate single-dose time-zero semantics."
    ),
    x = "Actual time (h)",
    y = "Concentration (mg/L)",
    caption = paste(
      "Complete-profile, within-support reconstruction; 50 coherent draws.",
      "Flags are review signals, not automatic exclusions."
    )
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    plot.title = ggplot2::element_text(face = "bold", size = 16),
    plot.subtitle = ggplot2::element_text(colour = "#444444"),
    plot.caption = ggplot2::element_text(colour = "#555555", hjust = 0),
    strip.text = ggplot2::element_text(face = "bold", size = 9),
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
