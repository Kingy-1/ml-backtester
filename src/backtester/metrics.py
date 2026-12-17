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

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from backtester.data import load_prices

    prices = load_prices("SPY", "2005-01-01")["Close"]
    irx = load_prices("^IRX", "2005-01-01")["Close"]

    returns = prices.pct_change().dropna()
    equity = (1 + returns).cumprod()

    print(f"Total return: {total_return(equity):.1%}")
    print(f"CAGR:         {cagr(equity):.1%}")
    print(f"Volatility:   {volatility(returns):.1%}")
    print(f"Sharpe:       {sharpe(returns, irx):.2f}")
    print(f"Max drawdown: {max_drawdown(equity):.1%}")

    prices2 = load_prices("AAPL", "2005-01-01")["Close"]
    returns2 = prices2.pct_change().dropna()
    equity2 = (1 + returns2).cumprod()

    print(f"\nTotal return: {total_return(equity2):.1%}")
    print(f"CAGR:         {cagr(equity2):.1%}")
    print(f"Volatility:   {volatility(returns2):.1%}")
    print(f"Sharpe:       {sharpe(returns2, irx):.2f}")
    print(f"Max drawdown: {max_drawdown(equity2):.1%}")

    equity2.plot(logy=True, title="SPY buy and hold")
    plt.ylabel("Growth of $1")
    equity.plot(logy=True, title="SPY buy and hold")
    plt.legend()
    plt.show()

    plt.show()