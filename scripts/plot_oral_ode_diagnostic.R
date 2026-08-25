args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop(
    "usage: Rscript scripts/plot_oral_ode_diagnostic.R ",
    "DIAGNOSTIC.json AMORTIZED_ASSESSMENT.json OUTPUT.png"
  )
}

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("the ggplot2 package is required")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("the jsonlite package is required")
}

diagnostic <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE)
amortized <- jsonlite::fromJSON(args[[2L]], simplifyDataFrame = TRUE)

direct_rows <- function(report, method) {
  do.call(rbind, lapply(report$profile_results, function(profile) {
    curve <- as.data.frame(do.call(rbind, profile$curve))
    data.frame(
      subject = profile$profile_id,
      actual_time = as.numeric(curve$actual_time),
      concentration = as.numeric(curve$fitted_concentration),
      method = method,
      stringsAsFactors = FALSE
    )
  }))
}

observed_rows <- function(report) {
  do.call(rbind, lapply(report$profile_results, function(profile) {
    curve <- as.data.frame(do.call(rbind, profile$curve))
    data.frame(
      subject = profile$profile_id,
      actual_time = as.numeric(curve$actual_time),
      concentration = as.numeric(curve$target_concentration),
      method = "Observed",
      stringsAsFactors = FALSE
    )
  }))
}

theoph <- diagnostic$theoph
if (is.null(theoph)) {
  stop("diagnostic report does not contain Theoph results")
}
curve <- rbind(
  observed_rows(theoph$unconstrained),
  direct_rows(theoph$unconstrained, "Direct: current decoder"),
  direct_rows(theoph$oral_apparent_no_lag, "Direct: lag = 0, F = 1"),
  data.frame(
    subject = amortized$full_profile_curve$subject,
    actual_time = amortized$full_profile_curve$actual_time,
    concentration = amortized$full_profile_curve$reconstructed_mean,
    method = "Amortized neural ODE",
    stringsAsFactors = FALSE
  )
)
subject_levels <- as.character(sort(unique(as.integer(curve$subject))))
curve$subject <- factor(curve$subject, levels = subject_levels)
curve$method <- factor(
  curve$method,
  levels = c(
    "Observed",
    "Amortized neural ODE",
    "Direct: current decoder",
    "Direct: lag = 0, F = 1"
  )
)
curve <- curve[order(curve$subject, curve$method, curve$actual_time), ]

colours <- c(
  "Observed" = "#111111",
  "Amortized neural ODE" = "#B2182B",
  "Direct: current decoder" = "#2166AC",
  "Direct: lag = 0, F = 1" = "#1B7837"
)
line_types <- c(
  "Observed" = "blank",
  "Amortized neural ODE" = "solid",
  "Direct: current decoder" = "dashed",
  "Direct: lag = 0, F = 1" = "dotdash"
)

plot <- ggplot2::ggplot(
  curve[curve$method != "Observed", ],
  ggplot2::aes(
    x = actual_time,
    y = concentration,
    colour = method,
    linetype = method
  )
) +
  ggplot2::geom_line(linewidth = 0.75) +
  ggplot2::geom_point(
    data = curve[curve$method == "Observed", ],
    ggplot2::aes(x = actual_time, y = concentration, colour = method),
    inherit.aes = FALSE,
    size = 1.7
  ) +
  ggplot2::facet_wrap(
    ~subject,
    ncol = 4L,
    labeller = ggplot2::labeller(subject = function(x) paste("Subject", x))
  ) +
  ggplot2::scale_colour_manual(name = NULL, values = colours) +
  ggplot2::scale_linetype_manual(name = NULL, values = line_types, guide = "none") +
  ggplot2::scale_x_continuous(breaks = c(0, 6, 12, 18, 24)) +
  ggplot2::scale_y_continuous(
    limits = c(0, NA),
    expand = ggplot2::expansion(mult = c(0, 0.06))
  ) +
  ggplot2::labs(
    title = "Encoder failure dominates the Theoph oral reconstruction error",
    subtitle = paste(
      "Direct batched parameter fitting bypasses the encoder;",
      "the green ablation fixes lag = 0 and F = 1"
    ),
    x = "Actual time (h)",
    y = "Concentration (mg/L)",
    caption = paste(
      "Direct fits use complete observed profiles and are diagnostic, not external predictions.",
      "\nPositive time-zero concentrations for subjects 1, 7, and 10 are structurally incompatible",
      "with a single oral dose initialized at declared time zero."
    )
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    plot.title = ggplot2::element_text(face = "bold", size = 15),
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
  filename = args[[3L]],
  plot = plot,
  width = 12,
  height = 8.6,
  units = "in",
  dpi = 180,
  bg = "white"
)
