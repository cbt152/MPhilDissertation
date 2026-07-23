# ─────────────────────────────────────────────────────────────────────────
# xgb_covid_regime_break.R
#
# XGBoost sigma2_forecast vs. realised_variance over the COVID-19 crash
# window (Feb-May 2020), with the worst QLIKE-contribution days marked.
# Illustrates that XGBoost's largest forecast errors concentrate at
# volatility regime breaks rather than being randomly distributed.
#
# Follows the same pdf()/par() styling conventions as sf1-sf4 figures.
# ─────────────────────────────────────────────────────────────────────────

df <- read.csv("Forecasts/garch_xgboost_forecasts.csv")
df$date <- as.Date(df$date)

fig <- "Figures"

xgb <- df[df$model == "XGBoost", ]
xgb <- xgb[order(xgb$date), ]

# ── Restrict to the COVID crash window ─────────────────────────────────────
window_start <- as.Date("2020-02-01")
window_end   <- as.Date("2020-05-31")
win <- xgb[xgb$date >= window_start & xgb$date <= window_end, ]

# ── Identify the worst days by QLIKE contribution within this window ──────
# QLIKE_t = log(sigma2) + rv/sigma2, floored the same way as evaluation.py
sigma2_floored <- pmax(win$sigma2_forecast, 1e-12)
win$qlike_obs  <- log(sigma2_floored) + win$realised_variance / sigma2_floored

# Mark the top 4 worst days in this window (matches the worst_qlike_obs.py
# output: 2020-03-12, 2020-03-16, 2020-03-25, 2020-04-21 all fall here)
worst_dates <- win$date[order(-win$qlike_obs)][1:4]

# ── [FIG] XGBoost sigma2_forecast vs realised_variance, COVID window ──────
pdf(file.path(fig, "xgb_covid_regime_break.pdf"), width = 6.5, height = 3.5)
par(mar = c(4, 4, 2, 1), mgp = c(2, 0.7, 0),
    cex.axis = 0.75, cex.lab = 0.85, cex.main = 0.9, bty = "l")

y_max <- max(win$realised_variance, win$sigma2_forecast) * 1.05

plot(win$date, win$realised_variance, type = "l", lwd = 0.9, col = "black",
     xlab = "", ylab = "Variance", ylim = c(0, y_max),
     xaxt = "n", main = "")
axis.Date(1, at = seq(window_start, window_end, by = "2 weeks"),
          format = "%d %b")

lines(win$date, win$sigma2_forecast, lwd = 0.9, col = "grey50", lty = 2)

# Mark the worst days
worst_pts <- win[win$date %in% worst_dates, ]
points(worst_pts$date, worst_pts$realised_variance,
       pch = 19, cex = 0.6, col = "black")
points(worst_pts$date, worst_pts$sigma2_forecast,
       pch = 19, cex = 0.6, col = "grey50")

legend("topright", legend = c("Realised variance", "XGBoost forecast"),
       col = c("black", "grey50"), lty = c(1, 2), lwd = 0.9,
       bty = "n", cex = 0.7)

dev.off()

cat("Saved xgb_covid_regime_break.pdf\n")
cat("Worst days marked (by QLIKE contribution):\n")
print(worst_pts[, c("date", "sigma2_forecast", "realised_variance", "qlike_obs")])