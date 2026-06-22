"""Minimal vectorized backtesting engine for OpenClaw Quant Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd

from risk_management import RiskSnapshot, build_risk_snapshot


SignalFunction = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    transaction_cost_bps: float = 2.0
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.Series
    trades: pd.Series
    risk: RiskSnapshot

    def summary(self) -> dict[str, float]:
        """Return a JSON-friendly summary of key performance metrics."""

        return asdict(self.risk)


def moving_average_crossover_signals(
    market_data: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 60,
) -> pd.Series:
    """Generate long/flat signals using a moving-average crossover rule."""

    if short_window >= long_window:
        raise ValueError("short_window must be smaller than long_window")

    close = market_data["close"].astype(float)
    short_ma = close.rolling(short_window).mean()
    long_ma = close.rolling(long_window).mean()
    signals = np.where(short_ma > long_ma, 1.0, 0.0)
    return pd.Series(signals, index=market_data.index, name="signal").fillna(0.0)


def run_vector_backtest(
    market_data: pd.DataFrame,
    signal_fn: SignalFunction = moving_average_crossover_signals,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a simple close-to-close backtest with transaction costs."""

    config = config or BacktestConfig()
    _validate_market_data(market_data)

    prices = market_data["close"].astype(float)
    raw_signals = signal_fn(market_data).reindex(market_data.index).fillna(0.0)
    positions = raw_signals.clip(lower=-1.0, upper=1.0).shift(1).fillna(0.0)

    asset_returns = prices.pct_change().fillna(0.0)
    turnover = positions.diff().abs().fillna(positions.abs())
    trading_costs = turnover * (config.transaction_cost_bps / 10_000.0)
    strategy_returns = positions * asset_returns - trading_costs
    equity_curve = config.initial_cash * (1.0 + strategy_returns).cumprod()

    risk = build_risk_snapshot(
        returns=strategy_returns,
        equity_curve=equity_curve,
        risk_free_rate=config.risk_free_rate,
    )

    return BacktestResult(
        equity_curve=equity_curve.rename("equity"),
        returns=strategy_returns.rename("strategy_return"),
        positions=positions.rename("position"),
        trades=turnover.rename("turnover"),
        risk=risk,
    )


def load_csv_market_data(path: str) -> pd.DataFrame:
    """Load OHLCV market data from a CSV file with a date column."""

    data = pd.read_csv(path, parse_dates=["date"])
    return data.set_index("date").sort_index()


def _validate_market_data(market_data: pd.DataFrame) -> None:
    if "close" not in market_data.columns:
        raise ValueError("market_data must include a 'close' column")
    if market_data.empty:
        raise ValueError("market_data cannot be empty")
    if market_data["close"].isna().any():
        raise ValueError("market_data['close'] cannot contain missing values")


if __name__ == "__main__":
    dates = pd.date_range("2024-01-01", periods=180, freq="B")
    close = 100 + np.cumsum(np.random.default_rng(42).normal(0.05, 1.0, len(dates)))
    demo_data = pd.DataFrame({"close": close}, index=dates)
    result = run_vector_backtest(demo_data)
    print(result.summary())
