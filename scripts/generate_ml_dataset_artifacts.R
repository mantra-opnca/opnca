suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

# 1. Helper to render faceted observed vs clean curves plot
plot_curves <- function(curve_df, output_png, title_text, subtitle_text, x_label = "Actual time (h)", y_label = "Concentration (mg/L)", ncol = 4) {
  required <- c("subject", "actual_time", "observed_concentration", "reconstructed_mean", "reconstructed_interval_lower", "reconstructed_interval_upper")
  if (!all(required %in% names(curve_df))) {
    stop("curve_df missing required columns")
  }
  # Sort subjects naturally
  subj_unique <- unique(curve_df$subject)
  # Try numeric sorting if possible
  num_subj <- suppressWarnings(as.numeric(gsub("[^0-9]", "", subj_unique)))
  if (!any(is.na(num_subj))) {
    subj_order <- subj_unique[order(num_subj)]
  } else {
    subj_order <- sort(subj_unique)
  }
  curve_df$subject <- factor(curve_df$subject, levels = subj_order)
  curve_df <- curve_df[order(curve_df$subject, curve_df$actual_time), ]
  observed <- curve_df[!is.na(curve_df$observed_concentration), ]

  observed_colour <- "#2166AC"
  predicted_colour <- "#B2182B"

  p <- ggplot(curve_df, aes(x = actual_time)) +
    geom_ribbon(
      aes(ymin = reconstructed_interval_lower, ymax = reconstructed_interval_upper, fill = "ML 90% interval"),
      alpha = 0.20,
      colour = NA
    ) +
    geom_line(
      aes(y = reconstructed_mean, colour = "Reconstructed median"),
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
    facet_wrap(~subject, ncol = ncol, scales = "free_y") +
    scale_colour_manual(
      name = NULL,
      breaks = c("Observed", "Reconstructed median"),
      values = c("Observed" = observed_colour, "Reconstructed median" = predicted_colour)
    ) +
    scale_fill_manual(
      name = NULL,
      values = c("ML 90% interval" = predicted_colour)
    ) +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(
      title = title_text,
      subtitle = subtitle_text,
      x = x_label,
      y = y_label,
      caption = "opnca-ml Autonomous Multi-State Neural ODE + Batched Test-Time Latent Adaptation"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title = element_text(face = "bold", size = 15),
      plot.subtitle = element_text(colour = "#444444", size = 11),
      plot.caption = element_text(colour = "#555555", hjust = 0, size = 9),
      strip.text = element_text(face = "bold"),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "#EAEAEA", linewidth = 0.35),
      panel.spacing = grid::unit(0.8, "lines"),
      legend.position = "top",
      legend.justification = "left"
    )

  ggsave(output_png, plot = p, width = 12, height = 8.5, units = "in", dpi = 180, bg = "white")
  cat("Wrote plot:", output_png, "\n")
}

# 2. Helper to build per-subject exposure table
build_exposure_table <- function(exposures_df) {
  # metric can be Cmax, AucLast, AucInfObs
  subjects <- unique(exposures_df$subject)
  rows <- list()
  for (s in subjects) {
    sub_df <- exposures_df[exposures_df$subject == s, ]
    cmax_row <- sub_df[sub_df$metric == "Cmax", ]
    auclast_row <- sub_df[sub_df$metric == "AucLast", ]
    aucinf_row <- sub_df[sub_df$metric == "AucInfObs", ]

    cmax_obs <- if (nrow(cmax_row) > 0) cmax_row$observed_value[1] else NA
    cmax_rec <- if (nrow(cmax_row) > 0) cmax_row$reconstructed_mean[1] else NA
    cmax_rat <- if (nrow(cmax_row) > 0) cmax_row$ratio[1] else NA

    auc_obs <- if (nrow(auclast_row) > 0) auclast_row$observed_value[1] else NA
    auc_rec <- if (nrow(auclast_row) > 0) auclast_row$reconstructed_mean[1] else NA
    auc_rat <- if (nrow(auclast_row) > 0) auclast_row$ratio[1] else NA

    inf_obs <- if (nrow(aucinf_row) > 0) aucinf_row$observed_value[1] else NA
    inf_rec <- if (nrow(aucinf_row) > 0) aucinf_row$reconstructed_mean[1] else NA
    inf_rat <- if (nrow(aucinf_row) > 0) aucinf_row$ratio[1] else NA

    rows[[length(rows) + 1]] <- data.frame(
      subject = s,
      cmax_obs = round(cmax_obs, 3),
      cmax_reconstructed = round(cmax_rec, 3),
      cmax_ratio = round(cmax_rat, 3),
      auclast_obs = round(auc_obs, 3),
      auclast_reconstructed = round(auc_rec, 3),
      auclast_ratio = round(auc_rat, 3),
      aucinf_obs = round(inf_obs, 3),
      aucinf_reconstructed = round(inf_rec, 3),
      aucinf_ratio = round(inf_rat, 3),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

# Process Theophylline
theoph_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/theoph_retrained_eval.json", simplifyDataFrame = TRUE)
theoph_curve <- theoph_rep$full_profile_curve
plot_curves(
  theoph_curve,
  "validation/ml/empirical_ode/theoph_multistate_ode_observed_vs_clean.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Theophylline)",
  "Clean trajectory is the median of 50 coherent draws under autonomous compartmental dynamics; shading is 90% interval",
  ncol = 4
)
theoph_exp <- theoph_rep$full_profile_exposure
# Map names to match exposure helper
theoph_exp$ratio <- theoph_exp$reconstructed_over_observed
theoph_tbl <- build_exposure_table(theoph_exp)
write.csv(theoph_tbl, "validation/ml/empirical_ode/theoph_multistate_ode_auc_last.csv", row.names = FALSE)
cat("Wrote Theoph table: validation/ml/empirical_ode/theoph_multistate_ode_auc_last.csv\n")

# Process Admiral
admiral_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/admiral_retrained_eval.json", simplifyDataFrame = TRUE)
admiral_curve <- admiral_rep$full_profile_curve
plot_curves(
  admiral_curve,
  "validation/ml/external_audits/admiral_single_dose_reconstruction.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Admiral Xanomeline SDTM)",
  "Representative 16 single-dose plasma profiles (t in [0, 48] h); shading is empirical 90% interval",
  y_label = "Concentration (ug/mL)",
  ncol = 4
)
admiral_exp <- admiral_rep$full_profile_exposure
admiral_exp$ratio <- admiral_exp$reconstructed_over_observed
admiral_tbl <- build_exposure_table(admiral_exp)
write.csv(admiral_tbl, "validation/ml/external_audits/admiral_single_dose_auc_last.csv", row.names = FALSE)
cat("Wrote Admiral table: validation/ml/external_audits/admiral_single_dose_auc_last.csv\n")

# Process Warfarin
warfarin_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/warfarin_retrained_eval.json", simplifyDataFrame = TRUE)
warfarin_curve <- warfarin_rep$full_profile_curve
# Plot first 16 subjects for readability in a 4x4 grid
warfarin_16_subjs <- unique(warfarin_curve$subject)[1:min(16, length(unique(warfarin_curve$subject)))]
warfarin_curve_16 <- warfarin_curve[warfarin_curve$subject %in% warfarin_16_subjs, ]
plot_curves(
  warfarin_curve_16,
  "validation/ml/public_datasets/warfarin/warfarin_observed_vs_clean.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Warfarin 1.5 mg/kg Oral)",
  "Representative 16 single-dose oral profiles (t in [0.5, 120] h); shading is empirical 90% interval",
  y_label = "Concentration (mg/L)",
  ncol = 4
)
warfarin_tbl <- build_exposure_table(warfarin_rep$exposures)
write.csv(warfarin_tbl, "validation/ml/public_datasets/warfarin/warfarin_ml_exposure.csv", row.names = FALSE)
cat("Wrote Warfarin table: validation/ml/public_datasets/warfarin/warfarin_ml_exposure.csv\n")

# Process Indomethacin
indometh_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/indometh_retrained_eval.json", simplifyDataFrame = TRUE)
indometh_curve <- indometh_rep$full_profile_curve
plot_curves(
  indometh_curve,
  "validation/ml/public_datasets/indometh/indometh_observed_vs_clean.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Indomethacin IV Injection)",
  "All 6 subjects (t in [0.25, 8] h, DOSE=0 sentinel); shading is empirical 90% interval",
  y_label = "Concentration (ug/mL)",
  ncol = 3
)
indometh_tbl <- build_exposure_table(indometh_rep$exposures)
write.csv(indometh_tbl, "validation/ml/public_datasets/indometh/indometh_ml_exposure.csv", row.names = FALSE)
cat("Wrote Indometh table: validation/ml/public_datasets/indometh/indometh_ml_exposure.csv\n")

# Process Cefamandole
cefamandole_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/cefamandole_retrained_eval.json", simplifyDataFrame = TRUE)
cefamandole_curve <- cefamandole_rep$full_profile_curve
plot_curves(
  cefamandole_curve,
  "validation/ml/public_datasets/cefamandole/cefamandole_observed_vs_clean.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Cefamandole IV 15 mg/kg)",
  "All 6 subjects (t in [0.17, 6] h); shading is empirical 90% interval",
  y_label = "Concentration (ug/mL)",
  ncol = 3
)
cefamandole_tbl <- build_exposure_table(cefamandole_rep$exposures)
write.csv(cefamandole_tbl, "validation/ml/public_datasets/cefamandole/cefamandole_ml_exposure.csv", row.names = FALSE)
cat("Wrote Cefamandole table: validation/ml/public_datasets/cefamandole/cefamandole_ml_exposure.csv\n")

# Process Mavoglurant
mavoglurant_rep <- fromJSON("/Users/jprybylski/.gemini/antigravity-cli/brain/d599e347-5f62-4a9d-84c9-3a72b86f06ad/scratch/mavoglurant_retrained_eval.json", simplifyDataFrame = TRUE)
mavoglurant_curve <- mavoglurant_rep$full_profile_curve
mavo_16_subjs <- unique(mavoglurant_curve$subject)[1:min(16, length(unique(mavoglurant_curve$subject)))]
mavo_curve_16 <- mavoglurant_curve[mavoglurant_curve$subject %in% mavo_16_subjs, ]
plot_curves(
  mavo_curve_16,
  "validation/ml/public_datasets/mavoglurant/mavoglurant_observed_vs_clean.png",
  "Observed versus Multi-State Neural ODE Clean Profiles (Mavoglurant IV Infusion)",
  "Representative 16 single-dose IV infusion profiles (t in [0.2, 48] h); shading is empirical 90% interval",
  y_label = "Concentration (ng/mL)",
  ncol = 4
)
mavoglurant_tbl <- build_exposure_table(mavoglurant_rep$exposures)
write.csv(mavoglurant_tbl, "validation/ml/public_datasets/mavoglurant/mavoglurant_ml_exposure.csv", row.names = FALSE)
cat("Wrote Mavoglurant table: validation/ml/public_datasets/mavoglurant/mavoglurant_ml_exposure.csv\n")

cat("\nAll dataset plots and tables successfully generated.\n")
