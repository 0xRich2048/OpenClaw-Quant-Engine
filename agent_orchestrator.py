"""Agent orchestration layer for research, backtesting, and risk review.

This module is designed to work offline by default. If an OpenAI API key is
available, a later implementation can add model-backed research commentary
without changing the backtesting and risk contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from backtest_engine import BacktestConfig, BacktestResult, run_vector_backtest


@dataclass(frozen=True)
class AgentTask:
    symbol: str
    objective: str = "Evaluate baseline trend-following strategy"
    tags: tuple[str, ...] = ("research", "backtest", "risk")


@dataclass(frozen=True)
class AgentReport:
    task: AgentTask
    created_at: str
    metrics: dict[str, float]
    observations: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)


class QuantAgentOrchestrator:
    """Coordinate the first research-to-risk workflow for a quant strategy."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run_research_cycle(self, task: AgentTask, market_data: pd.DataFrame) -> AgentReport:
        """Run a deterministic research cycle and return an auditable report."""

        backtest = run_vector_backtest(market_data, config=self.config)
        observations = self._build_observations(backtest)
        next_actions = self._suggest_next_actions(backtest)

        return AgentReport(
            task=task,
            created_at=datetime.now(timezone.utc).isoformat(),
            metrics=backtest.summary(),
            observations=observations,
            next_actions=next_actions,
        )

    def _build_observations(self, backtest: BacktestResult) -> list[str]:
        metrics = backtest.summary()
        observations = [
            f"Total return: {metrics['total_return']:.2%}",
            f"Max drawdown: {metrics['max_drawdown']:.2%}",
            f"Sharpe ratio: {metrics['sharpe_ratio']:.2f}",
            f"Historical VaR(95%): {metrics['value_at_risk']:.2%}",
        ]

        if metrics["max_drawdown"] < -0.2:
            observations.append("Drawdown exceeds the default research risk threshold.")
        if metrics["sharpe_ratio"] < 0.5:
            observations.append("Risk-adjusted return is weak and needs further signal research.")
        return observations

    def _suggest_next_actions(self, backtest: BacktestResult) -> list[str]:
        metrics = backtest.summary()
        actions = [
            "Add benchmark comparison against buy-and-hold.",
            "Run parameter sweeps for moving-average windows.",
            "Add slippage model and walk-forward validation.",
        ]

        if metrics["conditional_value_at_risk"] < -0.03:
            actions.append("Investigate tail-risk controls before any live or paper deployment.")
        return actions


def report_to_markdown(report: AgentReport) -> str:
    """Render an agent report as Markdown for issues, PRs, or release notes."""

    lines: list[str] = [
        f"# OpenClaw Agent Report: {report.task.symbol}",
        "",
        f"- Objective: {report.task.objective}",
        f"- Created at: {report.created_at}",
        f"- Tags: {', '.join(report.task.tags)}",
        "",
        "## Metrics",
    ]

    for key, value in report.metrics.items():
        lines.append(f"- {key}: {value:.6f}")

    lines.extend(["", "## Observations"])
    lines.extend(f"- {item}" for item in report.observations)
    lines.extend(["", "## Next Actions"])
    lines.extend(f"- {item}" for item in report.next_actions)
    return "\n".join(lines) + "\n"


def run_demo() -> dict[str, Any]:
    """Run a small synthetic demo that is useful for smoke testing."""

    import numpy as np

    dates = pd.date_range("2024-01-01", periods=220, freq="B")
    close = 100 + np.cumsum(np.random.default_rng(7).normal(0.03, 1.2, len(dates)))
    market_data = pd.DataFrame({"close": close}, index=dates)

    task = AgentTask(symbol="DEMO")
    report = QuantAgentOrchestrator().run_research_cycle(task, market_data)
    return {"markdown": report_to_markdown(report), "metrics": report.metrics}


if __name__ == "__main__":
    demo = run_demo()
    print(demo["markdown"])
