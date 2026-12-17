"""Check each metric against answers worked out by hand."""

import pandas as pd
import pytest

import backtester.metrics as bm


# Ten days of made-up prices, small enough to check on paper.
DATES = pd.date_range("2024-01-01", periods=10, freq="D")
TEN_DAYS = pd.Series([100, 102, 101, 105, 103, 108, 110, 107, 112, 115], index=DATES)

# Returns that alternate between +2% and 0%: mean 1%, sample std about 1.155%.
RETURNS = pd.Series([0.02, 0.00, 0.02, 0.00])


def test_total_return():#c
    # 100 to 115 is a 15% gain.
    assert bm.total_return(TEN_DAYS) == pytest.approx(0.15)


def test_max_drawdown():
    # The worst fall from a peak is 110 to 107: (107 - 110) / 110.
    assert bm.max_drawdown(TEN_DAYS) == pytest.approx(-3 / 110)


def test_max_drawdown_never_falls():
    # A curve that only goes up has no drawdown.
    rising = pd.Series([100, 101, 102, 103])
    assert bm.max_drawdown(rising) == pytest.approx(0.0)


def test_cagr():
    # 100 to 121 over two years is 10% a year, since 1.1 * 1.1 = 1.21.
    # The dates are 731 days apart, not exactly 2 years, hence the tolerance.
    two_years = pd.Series([100, 121], index=pd.to_datetime(["2024-01-01", "2026-01-01"]))
    assert bm.cagr(two_years) == pytest.approx(0.10, abs=1e-3)


def test_volatility():
    # Daily std 0.011547, times sqrt(252) = 0.1833.
    assert bm.volatility(RETURNS) == pytest.approx(0.1833, abs=1e-4)


def test_sharpe():
    # Mean / std = 0.01 / 0.011547 = 0.866, times sqrt(252) = 13.75.
    assert bm.sharpe(RETURNS) == pytest.approx(13.75, abs=1e-2)