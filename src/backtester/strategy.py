import pandas as pd

def ma_crossover_signal(close: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """
    ### Returns a signal where 1 is long and 0 is no trade
    * fast is the short moving average (SMA)
    * slow is the long moving average (LMA)
    """        
    slow_ma = close.rolling(slow).mean()
    fast_ma = close.rolling(fast).mean()

    signal = (fast_ma > slow_ma).astype(int)
    return signal