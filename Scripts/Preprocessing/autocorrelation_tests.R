# autocorrelation_tests.R
# Computes Ljung-Box statistics (X_t, |X_t|, X_t^2) and ARCH-LM test at lag 10
# for the stylised facts / ACF section of the Data chapter.
#
# ftse100_data.csv columns: date, price, log_price, log_return
# log_return is already X_t (precomputed), so no need to recompute via diff().

# ---- Packages ----
library(FinTS)   # for ArchTest()

# ---- Load data ----
df <- read.csv("Scripts/Data/ftse100_data.csv", stringsAsFactors = FALSE)

df$date <- as.Date(df$date)
df <- df[order(df$date), ]

# ---- X_t is already precomputed ----
X <- df$log_return
X <- X[!is.na(X)]   # drop the leading NA (first obs has no prior return)

n <- length(X)
cat("Sample size (returns):", n, "\n\n")

# ---- Ljung-Box tests at lag 10 ----
lb_X   <- Box.test(X,        lag = 10, type = "Ljung-Box")
lb_absX <- Box.test(abs(X),  lag = 10, type = "Ljung-Box")
lb_X2  <- Box.test(X^2,      lag = 10, type = "Ljung-Box")

cat("=== Ljung-Box Q(10) ===\n")
cat(sprintf("X_t     : Q = %.4f, p-value = %.4e\n", lb_X$statistic, lb_X$p.value))
cat(sprintf("|X_t|   : Q = %.4f, p-value = %.4e\n", lb_absX$statistic, lb_absX$p.value))
cat(sprintf("X_t^2   : Q = %.4f, p-value = %.4e\n\n", lb_X2$statistic, lb_X2$p.value))

# ---- ARCH-LM test at lag 10 ----
arch_test <- ArchTest(X, lags = 10)

cat("=== ARCH-LM test (lag 10) ===\n")
cat(sprintf("Statistic = %.4f, p-value = %.4e\n\n", arch_test$statistic, arch_test$p.value))

# # ---- Optional: save results to a table for LaTeX \input{} ----
# results <- data.frame(
#   Test = c("Ljung-Box Q(10) on X_t",
#            "Ljung-Box Q(10) on |X_t|",
#            "Ljung-Box Q(10) on X_t^2",
#            "ARCH-LM (lag 10)"),
#   Statistic = c(lb_X$statistic, lb_absX$statistic, lb_X2$statistic, arch_test$statistic),
#   p_value   = c(lb_X$p.value, lb_absX$p.value, lb_X2$p.value, arch_test$p.value)
# )

# write.csv(results, "/Users/baitaochen/Documents/MPhil/Diss/Tables/acf_test_results.csv", row.names = FALSE)
# print(results)

# ---- Generate booktabs LaTeX table (acf_tests_table.tex) ----
fmt_p <- function(p) {
    stars <- if (p < 0.01) {
        "^{***}"
    } else if (p < 0.05) {
        "^{**}"
    } else if (p < 0.10) {
        "^{*}"
    } else {
        ""
    }

    if (p < 0.001) {
        paste0("$<0.001", stars, "$")
    } else {
        paste0(sprintf("$%.3f", p), stars, "$")
    }
}

tex_lines <- c(
    "\\begin{table}[htbp]",
    "\\centering",
    sprintf("\\caption[Ljung--Box and ARCH-LM tests]{Ljung--Box tests \\citep{Ljung1978On} on $X_t$, $|X_t|$, and $X_t^2$, and the ARCH-LM test \\citep{Engle1982Autoregressive}, each evaluated at lag 10 ($n=%d$). For the Ljung--Box test, significance indicates rejection of the null hypothesis of no serial correlation. For the ARCH-LM test, significance indicates rejection of the null hypothesis of no ARCH effects.}", n),
    "\\label{tab:acf_tests}",
    "\\begin{tabular}{lccc}",
    "\\toprule",
    "Test & Variable & Statistic & $p$-value \\\\",
    "\\midrule",
    sprintf("Ljung--Box & $X_t$ & $%.2f$ & %s \\\\", lb_X$statistic, fmt_p(lb_X$p.value)),
    sprintf("Ljung--Box & $|X_t|$ & $%.2f$ & %s \\\\", lb_absX$statistic, fmt_p(lb_absX$p.value)),
    sprintf("Ljung--Box & $X_t^2$ & $%.2f$ & %s \\\\", lb_X2$statistic, fmt_p(lb_X2$p.value)),
    sprintf("ARCH-LM & $X_t$ & $%.2f$ & %s \\\\", arch_test$statistic, fmt_p(arch_test$p.value)),
    "\\bottomrule",
    "\\end{tabular}",
    "\\end{table}"
)

writeLines(tex_lines, "/Users/baitaochen/Documents/MPhil/Diss/Tables/acf_tests_table.tex")
cat("\nWrote /Users/baitaochen/Documents/MPhil/Diss/Tables/acf_tests_table.tex\n")

print(packageVersion("FinTS"))
print(citation("FinTS"))