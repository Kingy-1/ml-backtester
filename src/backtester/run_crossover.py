from backtester.data import load_prices
from backtester.strategy import ma_crossover_signal
from backtester.engine import run_backtest
from backtester.metrics import total_return, cagr, volatility, sharpe, max_drawdown
import matplotlib.pyplot as plt

def print_metrics(name, equity, returns, strategy, irx):
    print(f"Metrics for {name}\nStrategy: {strategy}\n")
    print(f"Total return: {total_return(equity):.1%}")
    print(f"CAGR:         {cagr(equity):.1%}")
    print(f"Volatility:   {volatility(returns):.1%}")
    print(f"Sharpe:       {sharpe(returns, irx):.2f}")
    print(f"Max drawdown: {max_drawdown(equity):.1%}\n")

if __name__ == "__main__":    
    TICKER = "SPY"
    irx = load_prices("^IRX", "2005-01-01")["Close"]

    spy = load_prices(TICKER, "2005-01-01")
    close = spy["Close"]

    signal = ma_crossover_signal(close)
    strategy_returns = run_backtest(close, signal)

    spy_equity = (close / close.iloc[0])
    equity = (1 + strategy_returns).cumprod()

    print_metrics(TICKER, equity, strategy_returns, "MA Crossover", irx)
    print_metrics(TICKER, spy_equity, spy_equity.pct_change().dropna(), "BUY-AND-HOLD", irx)

    equity.plot(logy=True, label="MA Crossover")
    spy_equity.plot(logy=True, label="Buy And Hold")

    plt.title(f"{TICKER} MA Crossover Vs. Buy and Hold")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.show()