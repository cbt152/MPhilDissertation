# --- Data Loading ---
df <- read.csv("Data/ftse100_data.csv")
colnames(df) <- c("date", "price", "log_price", "log_return")
df$date <- as.Date(df$date)
df <- na.omit(df)

# --- Plotting Code ---
pdf("Figures/ftse100_plot.pdf", width = 6.5, height = 5)

par(
  mfrow    = c(3, 1),
  mar      = c(3, 5, 1, 2),
  cex.axis = 0.85,
  bty      = "l"
)

plot(df$date, df$price, type = "l", lwd = 0.5, xlab = "", ylab = "", xaxt = "n")
axis.Date(1, 
          at = seq(as.Date("2002-01-01"), max(df$date), by = "2 year"), 
          format = "%Y")
mtext(expression(P[t]), side = 2, line = 2, srt = 90, cex = 0.7)

plot(df$date, df$log_price, type = "l", lwd = 0.5, xlab = "", ylab = "", xaxt = "n")
axis.Date(1, 
          at = seq(as.Date("2002-01-01"), max(df$date), by = "2 year"), 
          format = "%Y")
mtext(expression(plain(log)*plain("(")*P[t]*plain(")")), side = 2, line = 2, srt = 90, cex = 0.7)

plot(df$date, df$log_return, type = "l", lwd = 0.5, xlab = "", ylab = "", xaxt = "n")
axis.Date(1, 
          at = seq(as.Date("2002-01-01"), max(df$date), by = "2 year"), 
          format = "%Y")
abline(h = 0, lwd = 0.5)
mtext(expression(X[t]), side = 2, line = 2, srt = 90, cex = 0.7)

dev.off()
print("PDF plot saved as 'ftse100_plot.pdf'.")