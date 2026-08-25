args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("usage: Rscript scripts/extract_phenobarb.R OUTPUT.csv")
}

data("Phenobarb", package = "nlme")
out <- as.data.frame(Phenobarb)[, c("Subject", "Wt", "Apgar", "ApgarInd", "time", "dose", "conc")]
out$record_type <- ifelse(!is.na(out$dose), "dose", "concentration")
write.csv(out, args[[1L]], row.names = FALSE, na = "")
