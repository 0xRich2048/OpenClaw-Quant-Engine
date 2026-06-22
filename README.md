# OpenClaw Quant Engine

OpenClaw Quant Engine is an early-stage open-source framework for AI-assisted quantitative research. The project connects three practical layers: agent orchestration, vectorized backtesting, and portfolio risk management.

The current repository is intentionally small but real: it includes runnable Python modules for a baseline moving-average strategy, common risk metrics, and a deterministic agent-style research report. The long-term goal is to become a transparent maintenance and automation toolkit for independent quant developers.

## Why This Project Exists

I am applying for the Open Source Software Codex program because my work depends on maintaining and improving practical open-source tooling. A quant research project needs repeated code review, issue triage, test coverage, release notes, documentation, and careful security hygiene around data and API keys.

Codex and ChatGPT Pro can help reduce that maintenance burden by assisting with:

- reviewing pull requests for numerical bugs, edge cases, and API safety;
- classifying issues into research, backtesting, risk, documentation, and release tasks;
- drafting versioned changelogs and release workflows;
- generating tests for financial metrics where silent errors are expensive;
- improving documentation so new contributors can understand the project quickly.

This repository is a public starting point for that workflow. It is not a promise of live trading performance, financial advice, or a production trading system. It is a maintainable open-source codebase that can grow in public.

## Architecture

```mermaid
flowchart LR
    A["Market Data<br/>CSV / API / Notebook"] --> B["Backtest Engine<br/>signals, positions, equity curve"]
    B --> C["Risk Management<br/>drawdown, VaR, CVaR, Sharpe"]
    C --> D["Agent Orchestrator<br/>research report and next actions"]
    D --> E["Maintainer Workflow<br/>issues, PR review, releases"]
```

## Repository Layout

```text
.
├── agent_orchestrator.py   # Coordinates research, backtest, and risk reporting
├── backtest_engine.py      # Minimal vectorized close-to-close backtester
├── risk_management.py      # Drawdown, volatility, Sharpe, VaR, CVaR, sizing helpers
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT license
└── README.md
```

## Quick Start

```bash
git clone https://github.com/0xRich2048/OpenClaw-Quant-Engine.git
cd OpenClaw-Quant-Engine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python agent_orchestrator.py
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python agent_orchestrator.py
```

## Current Capabilities

- Baseline moving-average crossover signal generation.
- Vectorized backtesting with transaction cost assumptions.
- Maximum drawdown, annualized volatility, Sharpe ratio, historical VaR, and CVaR.
- Fixed-fractional position sizing helper.
- Agent-style Markdown research report for maintainers.

## Example

```python
import pandas as pd

from agent_orchestrator import AgentTask, QuantAgentOrchestrator

market_data = pd.read_csv("data/sample_prices.csv", parse_dates=["date"]).set_index("date")
task = AgentTask(symbol="BTC-USD", objective="Evaluate baseline trend-following behavior")
report = QuantAgentOrchestrator().run_research_cycle(task, market_data)

print(report.metrics)
```

## Roadmap

- Add a formal test suite for risk metrics and backtest invariants.
- Add benchmark comparison against buy-and-hold returns.
- Add walk-forward validation and parameter sweep utilities.
- Add OpenAI-powered research notes as an optional plugin layer.
- Add GitHub Actions for linting, tests, and release checks.
- Publish sample notebooks and small public datasets.

## Maintainer Principles

- Keep financial calculations auditable and covered by tests.
- Separate research code from live execution code.
- Never commit private market data, API keys, or account details.
- Prefer simple, readable modules before adding heavy abstractions.
- Document assumptions such as fees, slippage, data frequency, and execution timing.

## License

MIT License. See [LICENSE](LICENSE).

## Disclaimer

This project is for research and education only. It is not financial advice and does not guarantee trading results.
