from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from .assertions import AssertionOutcome
from .differ import PromptDiff
from .runner import RunResult


@dataclass
class PromptReport:
    prompt_id: str
    status: str
    response: str | None
    error: str | None
    assertions: list[AssertionOutcome]
    input_tokens: int
    output_tokens: int
    latency_ms: int
    tags: list[str]

    @property
    def assertions_passed(self) -> bool:
        return all(a.passed for a in self.assertions)


@dataclass
class RunReport:
    run_id: int
    suite: str
    model: str
    prompts: list[PromptReport]
    diffs: list[PromptDiff]
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost: float
    threshold: float

    @property
    def ok(self) -> bool:
        no_errors = all(p.status == "ok" for p in self.prompts)
        no_assert_fail = all(p.assertions_passed for p in self.prompts)
        no_regression = not any(d.regression for d in self.diffs)
        return no_errors and no_assert_fail and no_regression


def build_reports(
    run: RunResult,
    assertion_map: dict[str, list[AssertionOutcome]],
) -> list[PromptReport]:
    reports: list[PromptReport] = []
    for r in run.results:
        reports.append(
            PromptReport(
                prompt_id=r.case.id,
                status=r.status,
                response=r.response,
                error=r.error,
                assertions=assertion_map.get(r.case.id, []),
                input_tokens=r.input_tokens,
                output_tokens=r.output_tokens,
                latency_ms=r.latency_ms,
                tags=r.case.tags,
            )
        )
    return reports


def render_terminal(report: RunReport, console: Console | None = None) -> None:
    console = console or Console()
    title = f"Run #{report.run_id}  suite={report.suite}  model={report.model}"
    console.print(Panel.fit(title, style="bold cyan"))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Prompt", style="cyan", no_wrap=True)
    table.add_column("Status")
    table.add_column("Assertions")
    table.add_column("Similarity")
    table.add_column("Tokens")
    table.add_column("Latency")

    diff_map = {d.prompt_id: d for d in report.diffs}
    for p in report.prompts:
        if p.status != "ok":
            status_cell = "[red]error[/red]"
        else:
            status_cell = "[green]ok[/green]"
        if p.assertions:
            passed = sum(1 for a in p.assertions if a.passed)
            total = len(p.assertions)
            if passed == total:
                assert_cell = f"[green]{passed}/{total}[/green]"
            else:
                assert_cell = f"[red]{passed}/{total}[/red]"
        else:
            assert_cell = "-"
        d = diff_map.get(p.prompt_id)
        if d is None:
            sim_cell = "-"
        else:
            style = "red" if d.regression else "green"
            sim_cell = f"[{style}]{d.similarity:.2f}[/{style}]"
        tokens_cell = f"{p.input_tokens}+{p.output_tokens}"
        table.add_row(
            p.prompt_id,
            status_cell,
            assert_cell,
            sim_cell,
            tokens_cell,
            f"{p.latency_ms}ms",
        )
    console.print(table)

    for p in report.prompts:
        failures = [a for a in p.assertions if not a.passed]
        if failures or p.status != "ok":
            body_lines = []
            if p.status != "ok":
                body_lines.append(f"[red]error:[/red] {p.error}")
            for a in failures:
                body_lines.append(f"[red]✗[/red] {a.type}: {a.detail}")
            if p.response:
                body_lines.append(f"[dim]response:[/dim] {p.response[:300]}")
            console.print(Panel("\n".join(body_lines), title=p.prompt_id, border_style="red"))

    for d in report.diffs:
        if d.regression and d.unified:
            console.print(
                Panel(
                    Syntax(d.unified, "diff", theme="ansi_dark"),
                    title=f"regression {d.prompt_id} similarity={d.similarity:.2f}",
                    border_style="yellow",
                )
            )

    summary = (
        f"tokens: {report.total_input_tokens} in / {report.total_output_tokens} out  "
        f"estimated cost: ${report.estimated_cost:.4f}  "
        f"threshold: {report.threshold}"
    )
    console.print(Panel.fit(summary, style="bold"))
    status_line = "[green]PASS[/green]" if report.ok else "[red]FAIL[/red]"
    console.print(status_line)


def to_json(report: RunReport) -> str:
    payload: dict[str, Any] = {
        "run_id": report.run_id,
        "suite": report.suite,
        "model": report.model,
        "ok": report.ok,
        "threshold": report.threshold,
        "total_input_tokens": report.total_input_tokens,
        "total_output_tokens": report.total_output_tokens,
        "estimated_cost": report.estimated_cost,
        "prompts": [
            {
                "id": p.prompt_id,
                "status": p.status,
                "error": p.error,
                "response": p.response,
                "tags": p.tags,
                "input_tokens": p.input_tokens,
                "output_tokens": p.output_tokens,
                "latency_ms": p.latency_ms,
                "assertions": [
                    {
                        "type": a.type,
                        "config": a.config,
                        "passed": a.passed,
                        "detail": a.detail,
                    }
                    for a in p.assertions
                ],
            }
            for p in report.prompts
        ],
        "diffs": [
            {
                "prompt_id": d.prompt_id,
                "similarity": d.similarity,
                "regression": d.regression,
            }
            for d in report.diffs
        ],
    }
    return json.dumps(payload, indent=2)
