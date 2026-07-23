import yfinance as yf
import pandas as pd
import numpy as np

# Note that, despite starting on 06 June 2003, the calculation of log
# returns will result in the first row being NaN, so the effective start
# date for returns is 09 June 2003 (07-08 June 2003 was a weekend).
# The end date is set to 06 June 2026 to ensure that we capture all data 
# up to and including 05 June 2026.
def download_ftse(start="2003-06-06", end="2026-06-06"):
    ticker = "^FTSE"
    data = yf.download(ticker, start=start, end=end)
    
    # Flatten MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    # Keep only the daily closing prices and rename
    data = data[['Close']].rename(columns={'Close': 'price'})

    # Calculate log prices and log returns
    data['log_price'] = np.log(data['price'])
    data['log_return'] = data['log_price'].diff()
    
    # Drop all NaNs
    data = data.dropna()
    return data

def save_data(data, filename="ftse100_data.csv"):
    data.index.name = "date"
    data.to_csv(filename)
    print(f"Data saved to {filename}")

if __name__ == "__main__":
    df = download_ftse()
    save_data(df, filename="Data/ftse100_data.csv")