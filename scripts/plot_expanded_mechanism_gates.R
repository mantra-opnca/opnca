args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("usage: plot_expanded_mechanism_gates.R TRAINING_REPORT.json OUTPUT.png")
}

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
})

report <- fromJSON(args[[1]], simplifyDataFrame = TRUE)
gates <- report$result$mechanism_gates

is_marginal <- grepl("^(route|absorption|elimination|disposition)::", gates$stratum)
is_applicable <- !grepl("::NotApplicable$", gates$stratum)
plot_data <- gates[is_marginal & is_applicable, , drop = FALSE]

plot_data$family <- sub("::.*$", "", plot_data$stratum)
plot_data$mechanism <- sub("^[^:]+::", "", plot_data$stratum)
plot_data$label <- paste0(plot_data$family, ": ", plot_data$mechanism)
plot_data$status <- ifelse(plot_data$passed, "Pass", "Fail")
plot_data$label <- factor(
  plot_data$label,
  levels = plot_data$label[order(plot_data$log_rmse, decreasing = TRUE)]
)

figure <- ggplot(plot_data, aes(x = log_rmse, y = label, fill = status)) +
  geom_col(width = 0.72) +
  geom_vline(
    xintercept = unique(plot_data$maximum_log_rmse),
    linetype = "dashed",
    linewidth = 0.6,
    colour = "#303030"
  ) +
  geom_text(
    aes(label = sprintf("%.3f", log_rmse)),
    hjust = -0.12,
    size = 3.2
  ) +
  scale_fill_manual(values = c("Pass" = "#3B8C6E", "Fail" = "#C85A4A")) +
  scale_x_continuous(
    name = "Held-out log RMSE (dashed line = adoption threshold)",
    expand = expansion(mult = c(0, 0.13))
  ) +
  labs(
    title = "Expanded PK-ODE corpus: marginal mechanism gates",
    subtitle = "A passing marginal gate does not establish mechanistic recovery; joint gates still fail",
    y = NULL,
    fill = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    legend.position = "top",
    plot.title.position = "plot"
  )

ggsave(args[[2]], figure, width = 10, height = 6.8, dpi = 180, bg = "white")
