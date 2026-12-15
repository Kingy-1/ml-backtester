import pandas as pd

def total_return(equity: pd.Series) -> float:
    """Calculate the total return of an equity curve."""
    if equity.empty:
        raise ValueError("Equity curve is empty.")
    equity = equity.dropna()
    return (equity.iloc[-1] / equity.iloc[0]) - 1


def cagr(equity: pd.Series) -> float:
    """Calculate the compound annual growth rate (CAGR) of an equity curve."""
    if equity.empty:
        raise ValueError("Equity curve is empty.")  
    
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1

def volatility(returns: pd.Series) -> float:
    """Calculate the annualized volatility of daily returns."""
    if returns.empty:
        raise ValueError("Returns series is empty.")
    
    return returns.std() * (252 ** 0.5)


def sharpe(returns: pd.Series, risk_free: pd.Series | None = None) -> float:
    """Annualised Sharpe ratio of daily returns.
    risk_free: yearly rate in percent (like ^IRX), indexed by date."""

    if risk_free is None:
        excess = returns
    else:
        rf_daily = (risk_free / 100 / 252).reindex(returns.index).ffill()
        excess = returns - rf_daily

    return (excess.mean() / excess.std()) * (252 ** 0.5)

def max_drawdown(equity: pd.Series) -> float:
    """Returns max drawdown rate across entire period for equity"""
    # (peak - min) / peak
    running_peak = equity.cummax()
    return ((equity - running_peak)/running_peak).min()