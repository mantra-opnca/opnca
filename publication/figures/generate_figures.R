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
