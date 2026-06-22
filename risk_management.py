"""Risk metrics and sizing helpers for OpenClaw Quant Engine.

The functions in this module are intentionally dependency-light and operate on
plain pandas Series objects, so they can be reused by backtests, live paper
trading, or notebook research.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class RiskSnapshot:
    """Compact risk summary for an equity curve or return stream."""

    total_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    value_at_risk: float
    conditional_value_at_risk: float


def to_returns(prices: pd.Series) -> pd.Series:
    """Convert a price series into simple percentage returns."""

    if prices.empty:
        return pd.Series(dtype=float)
    return prices.astype(float).pct_change().dropna()


def max_drawdown(equity_curve: pd.Series) -> float:
    """Return the maximum drawdown as a negative decimal value."""

    if equity_curve.empty:
        return 0.0

    curve = equity_curve.astype(float)
    running_peak = curve.cummax()
    drawdown = curve / running_peak - 1.0
    return float(drawdown.min())


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Calculate annualized volatility from periodic returns."""

    clean_returns = returns.dropna().astype(float)
    if len(clean_returns) < 2:
        return 0.0
    return float(clean_returns.std(ddof=1) * sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calculate annualized Sharpe ratio from periodic returns."""

    clean_returns = returns.dropna().astype(float)
    if len(clean_returns) < 2:
        return 0.0

    period_risk_free = risk_free_rate / periods_per_year
    excess_returns = clean_returns - period_risk_free
    volatility = clean_returns.std(ddof=1)
    if volatility == 0:
        return 0.0
    return float(excess_returns.mean() / volatility * sqrt(periods_per_year))


def historical_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """Estimate one-period historical Value at Risk as a negative decimal."""

    _validate_confidence(confidence_level)
    clean_returns = returns.dropna().astype(float)
    if clean_returns.empty:
        return 0.0

    tail_probability = 1.0 - confidence_level
    return float(np.quantile(clean_returns, tail_probability))


def conditional_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """Estimate Conditional Value at Risk, also known as expected shortfall."""

    var = historical_var(returns, confidence_level)
    clean_returns = returns.dropna().astype(float)
    tail = clean_returns[clean_returns <= var]
    if tail.empty:
        return var
    return float(tail.mean())


def fixed_fractional_position_size(
    account_equity: float,
    risk_per_trade: float,
    entry_price: float,
    stop_loss_price: float,
) -> int:
    """Compute whole-unit position size from account risk and stop distance."""

    if account_equity <= 0:
        raise ValueError("account_equity must be positive")
    if not 0 < risk_per_trade < 1:
        raise ValueError("risk_per_trade must be between 0 and 1")
    if entry_price <= 0 or stop_loss_price <= 0:
        raise ValueError("entry_price and stop_loss_price must be positive")

    risk_budget = account_equity * risk_per_trade
    risk_per_unit = abs(entry_price - stop_loss_price)
    if risk_per_unit == 0:
        raise ValueError("entry_price and stop_loss_price cannot be equal")
    return int(risk_budget // risk_per_unit)


def build_risk_snapshot(
    returns: pd.Series,
    equity_curve: pd.Series,
    risk_free_rate: float = 0.0,
    confidence_level: float = 0.95,
) -> RiskSnapshot:
    """Create a normalized risk report for strategy evaluation."""

    clean_returns = returns.dropna().astype(float)
    if equity_curve.empty:
        total_return = 0.0
    else:
        total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)

    return RiskSnapshot(
        total_return=total_return,
        annualized_volatility=annualized_volatility(clean_returns),
        sharpe_ratio=sharpe_ratio(clean_returns, risk_free_rate=risk_free_rate),
        max_drawdown=max_drawdown(equity_curve),
        value_at_risk=historical_var(clean_returns, confidence_level=confidence_level),
        conditional_value_at_risk=conditional_var(clean_returns, confidence_level=confidence_level),
    )


def _validate_confidence(confidence_level: float) -> None:
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
