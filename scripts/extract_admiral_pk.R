args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("usage: Rscript scripts/extract_admiral_pk.R PC_OUTPUT.csv EX_OUTPUT.csv")
}
if (!requireNamespace("pharmaversesdtm", quietly = TRUE)) {
  stop("the pharmaversesdtm package is required")
}

pc <- as.data.frame(pharmaversesdtm::pc)
ex <- as.data.frame(pharmaversesdtm::ex)
write.csv(pc, args[[1L]], row.names = FALSE, na = "")
write.csv(ex, args[[2L]], row.names = FALSE, na = "")
