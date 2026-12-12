import yfinance as yf

def load_prices(ticker, start, csv=None):
    df = yf.download(ticker, start=start, multi_level_index=False, progress=False)
    
    if csv:
        df.to_csv(f"C:\\Users\\kingk\\OneDrive\\Desktop\\CS50 Final Project\\ml-backtester\\data\\{ticker}.csv")
    
    return df

