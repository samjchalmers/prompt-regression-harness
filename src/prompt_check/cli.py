from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import assertions as assertions_mod
from . import differ as differ_mod
from . import reporter as reporter_mod
from .config import load_config
from .runner import run_suite
from .store import Store
from .suite import load_suite

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Prompt regression test harness.",
)
baseline_app = typer.Typer(no_args_is_help=True, help="Manage baselines.")
app.add_typer(baseline_app, name="baseline")

console = Console()


def _estimate_cost(cfg, in_tokens: int, out_tokens: int) -> float:
    return (in_tokens / 1000) * cfg.price_per_1k_input + (out_tokens / 1000) * cfg.price_per_1k_output


def _build_report(store: Store, cfg, run_id: int, threshold: float) -> reporter_mod.RunReport:
    run_row = store.get_run(run_id)
    if run_row is None:
        raise typer.BadParameter(f"run {run_id} not found")
    outputs = store.get_outputs(run_id)
    prompts: list[reporter_mod.PromptReport] = []
    for o in outputs:
        a_rows = store.get_assertions(o["id"])
        outcomes = [
            assertions_mod.AssertionOutcome(
                type=r["assertion_type"],
                config=json.loads(r["assertion_config"]),
                passed=bool(r["passed"]),
                detail=r["detail"] or "",
            )
            for r in a_rows
        ]
        prompts.append(
            reporter_mod.PromptReport(
                prompt_id=o["prompt_id"],
                status=o["status"],
                response=o["response"],
                error=o["error"],
                assertions=outcomes,
                input_tokens=o["input_tokens"],
                output_tokens=o["output_tokens"],
                latency_ms=o["latency_ms"],
                tags=json.loads(o["tags"]) if o["tags"] else [],
            )
        )

    diffs: list[differ_mod.PromptDiff] = []
    baseline = store.get_baseline(run_row["suite"])
    if baseline and baseline["run_id"] != run_id:
        base_outputs = {
            r["prompt_id"]: r["response"]
            for r in store.get_outputs(baseline["run_id"])
        }
        current_outputs = {p.prompt_id: p.response for p in prompts}
        diffs = differ_mod.diff_runs(base_outputs, current_outputs, threshold)

    return reporter_mod.RunReport(
        run_id=run_id,
        suite=run_row["suite"],
        model=run_row["model"],
        prompts=prompts,
        diffs=diffs,
        total_input_tokens=run_row["total_input_tokens"],
        total_output_tokens=run_row["total_output_tokens"],
        estimated_cost=run_row["estimated_cost"],
        threshold=threshold,
    )


@app.command()
def run(
    suite_path: Path = typer.Argument(..., exists=True, readable=True),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override the model"),
    tag: Optional[str] = typer.Option(None, "--tag", "-t", help="Only run prompts with this tag"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.toml"),
    json_output: bool = typer.Option(False, "--json", help="Print JSON report to stdout"),
) -> None:
    """Run a suite against a model."""
    cfg = load_config(config)
    suite = load_suite(suite_path)
    cases = suite.filter_by_tag(tag)
    if not cases:
        console.print(f"[yellow]no prompts matched tag={tag}[/yellow]")
        raise typer.Exit(code=0)
    effective_model = model or suite.model or cfg.default_model

    store = Store(cfg.db_path)
    run_id = store.create_run(suite.name, effective_model, suite.config_hash(effective_model))
    console.print(f"[dim]run id: {run_id}[/dim]")

    try:
        run_result = run_suite(suite, cases, effective_model, cfg)
    except Exception as e:
        store.finalize_run(run_id, "error", 0, 0, 0, 0.0)
        console.print(f"[red]run failed:[/red] {e}")
        raise typer.Exit(code=1)

    for pr in run_result.results:
        output_id = store.record_output(
            run_id=run_id,
            prompt_id=pr.case.id,
            prompt_text=pr.case.prompt,
            response=pr.response,
            status=pr.status,
            error=pr.error,
            input_tokens=pr.input_tokens,
            output_tokens=pr.output_tokens,
            latency_ms=pr.latency_ms,
            tags=pr.case.tags,
        )
        if pr.status == "ok" and pr.response is not None:
            outcomes = assertions_mod.evaluate(pr.response, pr.case.assertions)
            for o in outcomes:
                store.record_assertion(output_id, o.type, o.config, o.passed, o.detail)

    cost = _estimate_cost(cfg, run_result.total_input_tokens, run_result.total_output_tokens)
    status = "completed"
    store.finalize_run(
        run_id=run_id,
        status=status,
        total_prompts=len(run_result.results),
        total_input_tokens=run_result.total_input_tokens,
        total_output_tokens=run_result.total_output_tokens,
        estimated_cost=cost,
    )

    report = _build_report(store, cfg, run_id, cfg.similarity_threshold)
    if json_output:
        sys.stdout.write(reporter_mod.to_json(report) + "\n")
    else:
        reporter_mod.render_terminal(report, console)
    store.close()
    raise typer.Exit(code=0 if report.ok else 1)


@baseline_app.command("set")
def baseline_set(run_id: int, config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    cfg = load_config(config)
    store = Store(cfg.db_path)
    row = store.get_run(run_id)
    if row is None:
        console.print(f"[red]run {run_id} not found[/red]")
        raise typer.Exit(code=1)
    store.set_baseline(row["suite"], run_id)
    console.print(f"[green]baseline set[/green] suite={row['suite']} run={run_id}")
    store.close()


@app.command()
def diff(
    run_a: int,
    run_b: int,
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    cfg = load_config(config)
    store = Store(cfg.db_path)
    a = {r["prompt_id"]: r["response"] for r in store.get_outputs(run_a)}
    b = {r["prompt_id"]: r["response"] for r in store.get_outputs(run_b)}
    results = differ_mod.diff_runs(a, b, cfg.similarity_threshold)
    table = Table(title=f"diff {run_a} → {run_b}")
    table.add_column("Prompt")
    table.add_column("Similarity")
    table.add_column("Regression")
    for d in results:
        table.add_row(
            d.prompt_id,
            f"{d.similarity:.2f}",
            "[red]yes[/red]" if d.regression else "no",
        )
    console.print(table)
    for d in results:
        if d.regression and d.unified:
            console.print(d.unified)
    store.close()


@app.command()
def history(
    suite: Optional[str] = typer.Option(None, "--suite", "-s"),
    limit: int = typer.Option(20, "--limit", "-n"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    cfg = load_config(config)
    store = Store(cfg.db_path)
    rows = store.list_runs(suite=suite, limit=limit)
    table = Table(title="runs")
    table.add_column("id")
    table.add_column("suite")
    table.add_column("model")
    table.add_column("status")
    table.add_column("started_at")
    table.add_column("tokens")
    table.add_column("cost")
    for r in rows:
        table.add_row(
            str(r["id"]),
            r["suite"],
            r["model"],
            r["status"],
            r["started_at"],
            f"{r['total_input_tokens']}+{r['total_output_tokens']}",
            f"${r['estimated_cost']:.4f}",
        )
    console.print(table)
    store.close()


@app.command()
def report(
    run_id: int,
    output: str = typer.Option("terminal", "--output", "-o", help="terminal|json"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    cfg = load_config(config)
    store = Store(cfg.db_path)
    rep = _build_report(store, cfg, run_id, cfg.similarity_threshold)
    if output == "json":
        sys.stdout.write(reporter_mod.to_json(rep) + "\n")
    else:
        reporter_mod.render_terminal(rep, console)
    store.close()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
