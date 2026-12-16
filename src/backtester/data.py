from pathlib import Path
import pandas as pd
import yfinance as yf

# data.py is in ml-backtester/src/backtester, so parents[2] is ml-backtester
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_prices(ticker: str, start: str, cache: bool = True) -> pd.DataFrame:
    """ Return daily prices for ticker from start, using a saved CSV if there is one. """
    path = DATA_DIR / f"{ticker}.csv"

    # Use the saved copy instead of downloading again
    if cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    df = yf.download(ticker, start=start, multi_level_index=False, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for '{ticker}'. Check the ticker symbol.")

    try:
        validate_prices(df, ticker)
    except ValueError as e:
        raise ValueError(f"Invalid data for '{ticker}': {e}")

    if cache:
        DATA_DIR.mkdir(exist_ok=True)

        df.to_csv(path)

    return df


def validate_prices(df: pd.DataFrame, ticker=None) -> None:
    """ Raise an error if the prices DataFrame is missing required columns. """
    zero_volume = {"^IRX"} # Set to skip known indexes that have no volume
    
    required_columns = {"Close","High","Low","Open","Volume"}
    missing_columns = required_columns - set(df.columns)

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be dates.")
    
    if missing_columns:
        raise ValueError(f"Missing required columns in prices DataFrame: {missing_columns}")

    if df.isnull().any().any():
        raise ValueError("Prices DataFrame contains NaN values.")

    if df.index.has_duplicates:
        raise ValueError("Prices DataFrame contains duplicate dates.")  

    if df.index.is_monotonic_increasing is False:
        raise ValueError("Date's must be sorted in ascending order.")

    prices = df[["Open", "High", "Low", "Close"]]
    
    if (df["High"] < prices.max(axis=1)).any() or (df["Low"] > prices.min(axis=1)).any():
        raise ValueError("High or Low doesn't match the day's prices.")
    
    if (prices < 0).any().any():
        raise ValueError("Prices must be positive.")

    if ticker not in zero_volume and (df["Volume"] <= 0).any():
        raise ValueError("Prices DataFrame contains days with zero volume.")
