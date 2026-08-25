args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("usage: Rscript scripts/extract_theoph.R OUTPUT.csv")
}

data("Theoph", package = "datasets")
out <- as.data.frame(Theoph)[, c("Subject", "Wt", "Dose", "Time", "conc")]
write.csv(out, file = args[[1L]], row.names = FALSE, quote = TRUE)
