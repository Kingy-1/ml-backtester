import pandas as pd
from backtester.data import load_prices
from backtester.strategy import ma_crossover_signal

def run_backtest(close: pd.Series, signal: pd.Series) -> pd.Series:
    """
    Runs a backtest on close prices given a signal\\n
    **Note**: 
    * Assumes that trades only occur at close
    * Assumes that open trades are closed exactly a day after they are opened
    """

    position = signal.shift(1).fillna(0)
    daily_returns = close / close.shift(1) - 1
    strategy_returns = (position * daily_returns).fillna(0)

    return strategy_returns