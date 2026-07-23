library(moments)
library(tseries)

# --- Load data ---
df <- read.csv("Data/ftse100_data.csv")
df <- df[!is.na(df$log_return), ]
X <- df$log_return

# --- Compute stats ---
mean_X <- mean(X)
sd_X   <- sd(X)
skew_X <- skewness(X)
kurt_X <- kurtosis(X) - 3   # excess kurtosis
min_X  <- min(X)
max_X  <- max(X)
jb     <- jarque.bera.test(X)

# --- Significance stars for JB test ---
stars_jb <- function(p) {
  if (p < 0.01) return("^{***}")
  else if (p < 0.05) return("^{**}")
  else if (p < 0.10) return("^{*}")
  else return("")
}

# --- Format numbers ---
fmt_pct   <- function(x) sprintf("%.4f\\%%", x * 100)
fmt_num   <- function(x) sprintf("%.3f", x)
fmt_jb    <- function(stat, p) sprintf("%.0f%s", stat, stars_jb(p))

latex <- sprintf(r"(\begin{table}[htbp]
    \centering
    \caption[Summary statistics for FTSE 100 daily log returns and Jarque--Bera test]{Summary statistics for FTSE 100 daily log returns, $X_t$
    and the Jarque--Bera test of normality \citep{Jarque1980Efficient},
    where significance indicates rejection of
    the null hypothesis that $X_t$ is normally distributed.}
    \label{tab:summary_stats}
    \begin{tabular}{lc}
        \toprule
        Statistic & Value \\
        \midrule
        Mean                    & $%s$  \\
        Standard deviation      & $%s$  \\
        Skewness                & $%s$   \\
        Excess kurtosis         & $%s$    \\
        Minimum                 & $%s$ \\
        Maximum                 & $%s$   \\
        Jarque--Bera statistic  & $%s$ \\
        \bottomrule
    \end{tabular}
\end{table}
)",
  fmt_pct(mean_X), fmt_pct(sd_X), fmt_num(skew_X), fmt_num(kurt_X),
  fmt_pct(min_X), fmt_pct(max_X), fmt_jb(jb$statistic, jb$p.value)
)

cat(latex)
writeLines(latex, "Tables/summary_stats_table.tex")
cat("Saved to summary_stats_table.tex\n")