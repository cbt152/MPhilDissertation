df <- read.csv("Data/ftse100_data.csv")
colnames(df) <- c("date", "price", "log_price", "log_return")
df$date <- as.Date(df$date)
df <- na.omit(df)

x   <- df$log_return
fig <- "Figures"

# ── [SF1] ACF of X_t, |X_t|, X_t^2 ──────────────────────────────────────────
pdf(file.path(fig, "sf1_acf.pdf"), width = 9, height = 3)
par(mfrow = c(1, 3), mar = c(3.5, 3.5, 3, 1), mgp = c(2, 0.7, 0),
    cex.axis = 0.75, cex.lab = 0.85, cex.main = 0.9, bty = "l")

acf(x,      lag.max = 40, main = expression(X[t]),
    xlab = "Lag", ylab = "Autocorrelation", lwd = 0.8)
acf(abs(x), lag.max = 40, main = expression(abs(X[t])),
    xlab = "Lag", ylab = "Autocorrelation", lwd = 0.8)
acf(x^2,    lag.max = 40, main = expression(X[t]^2),
    xlab = "Lag", ylab = "Autocorrelation", lwd = 0.8)

dev.off()

# ── [SF2] Time series of X_t^2 ───────────────────────────────────────────────
pdf(file.path(fig, "sf2_volatility_clustering.pdf"),
    width = 6.5,
    height = 3)
par(mar = c(4, 4, 2, 1), mgp = c(2, 0.7, 0), cex.axis = 0.75, cex.lab = 0.85, bty = "l")
plot(df$date, x^2, type = "l", lwd = 0.4,
     xlab = "", ylab = "", xaxt = "n")
axis.Date(1, at = seq(as.Date("2004-01-01"), max(df$date), by = "2 years"),
          format = "%Y")
mtext(expression(X[t]^2), side = 2, line = 2, srt = 90, cex = 0.75)
dev.off()

# ── [SF3] Normal Q-Q plot of X_t ─────────────────────────────────────────────
pdf(file.path(fig, "sf3_qqplot.pdf"), width = 3.5, height = 3.5)
par(mar = c(4, 4, 2, 1), cex.axis = 0.75, cex.lab = 0.85, bty = "l")

qqnorm(x, main = "", xlab = "Normal Quantiles",
       ylab = expression(X[t]*" Quantiles"), pch = 1, cex = 0.3)
qqline(x, lwd = 0.8, lty = 2)

dev.off()

# ── [SF4] Q-Q plot of |X_t| | X_{t-1} < 0 vs |X_t| | X_{t-1} > 0 ───────────
pdf(file.path(fig, "sf4_leverage_qq.pdf"), width = 3.5, height = 3.5)
par(mar = c(4, 4, 2, 1), cex.axis = 0.75, cex.lab = 0.85, bty = "l")

x_lag  <- x[-length(x)]
x_curr <- abs(x[-1])

neg <- sort(x_curr[x_lag < 0])
pos <- sort(x_curr[x_lag > 0])

# Interpolate to common length for Q-Q plot
n     <- min(length(neg), length(pos))
probs <- seq(0, 1, length.out = n)
neg_q <- quantile(neg, probs)
pos_q <- quantile(pos, probs)

plot(pos_q, neg_q, pch = 1, cex = 0.3,
     xlab = expression(abs(X[t])*" | "*X[t-1] > 0),
     ylab = expression(abs(X[t])*" | "*X[t-1] < 0),
     main = "")
abline(0, 1, lty = 2, lwd = 0.8)

dev.off()

cat("Saved all figures.\n")