#!/usr/bin/env Rscript
# ==============================================================================
# Publication Figure Generator (R / ggplot2) for TNO-NCA Manuscript (Phase 10)
# ==============================================================================

suppressPackageStartupMessages({
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    library(ggplot2)
  }
})

output_dir <- if (interactive()) "publication/figures" else dirname(normalizePath(sys.frame(1)$ofile, mustWork=FALSE))

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  message("ggplot2 not installed; generate_figures.py is primary figure generator.")
  quit(status = 0)
}

# 1. Terminal Scaling Plot
df_terminal <- data.frame(
  T_points = rep(c(12, 24, 48, 96), 3),
  Execution_Time_ms = c(0.052, 0.161, 0.524, 1.882,
                        0.038, 0.076, 0.149, 0.298,
                        0.041, 0.071, 0.134, 0.262),
  Condition = rep(c("reference:refit (O(T^2))",
                    "reference:rolling (O(T))",
                    "tensor:staged (O(T))"), each = 4)
)

p1 <- ggplot(df_terminal, aes(x = T_points, y = Execution_Time_ms, color = Condition, shape = Condition)) +
  geom_line(size = 1) +
  geom_point(size = 3) +
  theme_bw(base_size = 12) +
  scale_color_manual(values = c("#d95f02", "#7570b3", "#1b9e77")) +
  labs(title = "Terminal Suffix Regression Scaling: O(T^2) vs O(T)",
       x = "Sampling Points per Profile (T)",
       y = "Execution Time (ms) [N=64]") +
  theme(legend.position = "bottom")

ggsave(file.path(output_dir, "figure1_terminal_scaling_r.png"), plot = p1, width = 6.5, height = 4.5, dpi = 300)
message("Generated R figure1_terminal_scaling_r.png")

# 5. Statistical Power and Type 1 Error Plot
df_power <- data.frame(
  N = rep(c(8, 12, 16, 20, 24, 32, 48, 64), 5),
  Power = c(0.292, 0.542, 0.750, 0.854, 0.892, 0.948, 0.994, 1.000,
            0.248, 0.502, 0.722, 0.830, 0.864, 0.932, 0.992, 1.000,
            0.860, 0.930, 0.990, 1.000, 0.990, 0.990, 1.000, 1.000,
            0.188, 0.346, 0.616, 0.694, 0.798, 0.890, 0.974, 0.992,
            0.242, 0.438, 0.690, 0.746, 0.824, 0.884, 0.864, 0.826),
  Method = rep(c("Clean TOST", "Joint Bivariate TOST", "Wild Bootstrap", "Contaminated Naive", "Contaminated Robust"), each = 8)
)

p5 <- ggplot(df_power, aes(x = N, y = Power, color = Method, linetype = Method)) +
  geom_line(size = 1) +
  geom_point(size = 2.5) +
  geom_hline(yintercept = 0.80, linetype = "dotted", color = "grey40") +
  theme_bw(base_size = 12) +
  scale_color_manual(values = c("#1b9e77", "#7570b3", "#386cb0", "#d95f02", "#e7298a")) +
  labs(title = "A: Empirical Bioequivalence Power vs Sample Size",
       x = "Sample Size (N Subjects in 2x2 Crossover)",
       y = "Empirical Power (1 - Type II Error)") +
  theme(legend.position = "bottom")

ggsave(file.path(output_dir, "figure5_power_type1_error_r.png"), plot = p5, width = 7.0, height = 4.8, dpi = 300)
val_dir_r <- file.path(output_dir, "../../validation/statistical/figures")
if (dir.exists(val_dir_r)) {
  ggsave(file.path(val_dir_r, "figure5_power_type1_error_r.png"), plot = p5, width = 7.0, height = 4.8, dpi = 300)
}
message("Generated R figure5_power_type1_error_r.png")


