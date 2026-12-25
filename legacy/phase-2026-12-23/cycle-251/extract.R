# Read the four public cleaned RDS files locally. Keep only study variables used.
for (path in Sys.glob(file.path(commandArgs(TRUE)[1], "t2251-*.Rds"))) {
  data <- readRDS(path)
  cols <- intersect(c("id", "condition", "agency", "projected_outcome",
                      "settlement_offer", "settlement_accept", "agent_choice",
                      paste0("idQ", 1:5), paste0("settlementQ", 1:5)), names(data))
  write.csv(data[cols], sub("Rds$", "csv", path), row.names=FALSE)
}
