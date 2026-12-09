"""CLI interface for llm-evals."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console

console = Console(force_terminal=True)

app = typer.Typer(
    name="llm-evals",
    help="A 3-stage LLM evaluation framework: deterministic, persona, and LLM-as-a-judge.",
    no_args_is_help=True,
)


@app.command()
def run(
    suite_path: str = typer.Argument(..., help="Path to eval suite YAML or directory"),
    stage: str = typer.Option("all", help="Stage to run: all, deterministic, persona, judge"),
    output: str = typer.Option("console", help="Output format: console, json, html"),
    output_dir: str = typer.Option("./eval-results", help="Directory for output files"),
    save_baseline: bool = typer.Option(False, "--save-baseline", help="Save results as baseline"),
    compare_baseline: bool = typer.Option(
        False, "--compare-baseline", help="Compare against baseline"
    ),
    fail_on_regression: bool = typer.Option(
        False, "--fail-on-regression", help="Exit code 1 on regression"
    ),
    provider: Optional[str] = typer.Option(
        None, help="Override provider for both the model-under-test and judge"
    ),
    model: Optional[str] = typer.Option(None, help="Override model"),
    concurrency: int = typer.Option(5, help="Parallel eval cases"),
    repeat: int = typer.Option(
        1, "--repeat", min=1, help="Run each case k times and report pass@1, pass@k and pass^k"
    ),
    min_pass_hat_k: Optional[float] = typer.Option(
        None, "--min-pass-hat-k", help="Exit 1 when the pass^k rate is below this (needs --repeat > 1)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed output"),
):
    """Run an evaluation suite through the pipeline."""
    from llm_evals.config import load_suite
    from llm_evals.providers.base import get_provider
    from llm_evals.reporting.console import print_results
    from llm_evals.reporting.html import generate_html_report
    from llm_evals.reporting.json_report import save_json_report
    from llm_evals.reporting.regression import compare_baseline as do_compare
    from llm_evals.reporting.regression import save_baseline as do_save
    from llm_evals.runner import EvalRunner

    # A typo'd path, wrong directory, or hand-edited YAML is a user mistake,
    # not a bug -- report it like validate does instead of dumping a traceback.
    try:
        suite = load_suite(suite_path)
    except (OSError, ValueError, yaml.YAMLError) as e:
        console.print(f"[red]FAIL: {e}[/red]")
        raise typer.Exit(code=1)
    if model:
        suite.model = model
    if provider:
        suite.provider = provider
        if suite.judge is not None:
            suite.judge.provider = provider

    stages_filter = None if stage == "all" else [stage]

    model_provider = get_provider(suite.provider)
    _load_mock_sequences(model_provider, suite)
    runner = EvalRunner(
        suite=suite,
        model_provider=model_provider,
        concurrency=concurrency,
        stages_filter=stages_filter,
        repeats=repeat,
    )

    console.print(f"[bold]Running eval suite:[/bold] {suite.name}")
    console.print(f"  Model: {suite.model} ({suite.provider})")
    console.print(f"  Stages: {', '.join(s.name for s in runner.stages)}")
    console.print(f"  Cases: {len(suite.cases)}")
    console.print()

    result = runner.run()

    # Baseline comparison
    if compare_baseline or fail_on_regression:
        regression = do_compare(result, tolerance=suite.thresholds.regression_tolerance)
        result.regression = regression
        if regression is None and not save_baseline:
            console.print("No saved baseline for this suite. Create one with --save-baseline.")

    # Output
    if output == "console" or output == "all":
        print_results(result, verbose=verbose)
        if result.reliability is not None:
            _print_reliability(result.reliability)

    if output in ("json", "all"):
        path = save_json_report(result, output_dir)
        console.print(f"[dim]JSON report saved to {path}[/dim]")

    if output in ("html", "all"):
        path = generate_html_report(result, output_dir)
        console.print(f"[dim]HTML report saved to {path}[/dim]")

    # With no baseline there is nothing to regress against; --save-baseline creates it.
    if result.regression is None:
        baseline_gate_failed = fail_on_regression and not save_baseline
    else:
        baseline_gate_failed = fail_on_regression and not result.regression.passed
    if save_baseline and not baseline_gate_failed:
        path = do_save(result)
        console.print(f"[dim]Baseline saved to {path}[/dim]")

    # Exit code
    if min_pass_hat_k is not None and result.reliability is not None:
        if result.reliability.pass_hat_k < min_pass_hat_k:
            console.print(
                f"[red]pass^{result.reliability.k} {result.reliability.pass_hat_k:.0%} is below "
                f"{min_pass_hat_k:.0%} -- exiting with code 1[/red]"
            )
            raise typer.Exit(code=1)
    if baseline_gate_failed:
        console.print("[red]Baseline comparison failed -- exiting with code 1[/red]")
        raise typer.Exit(code=1)

    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def validate(
    target: Optional[str] = typer.Argument(
        None,
        help="Suite YAML file or directory to validate. Defaults to eval_suites.",
    ),
    suite: Optional[str] = typer.Option(
        None,
        "--suite",
        help="Validate a single eval suite YAML file.",
    ),
):
    """Validate eval suite configurations without running them."""
    from llm_evals.config import discover_suites, validate_suite

    if suite is not None:
        if target is not None:
            typer.echo("ERROR pass either a positional target or --suite, not both", err=True)
            raise typer.Exit(code=2)
        suite_paths = [_readable_suite_file(Path(suite))]
    else:
        suite_paths = _suite_paths_for_target(Path(target or "eval_suites"), discover_suites)

    failed_count = 0
    for path in suite_paths:
        issues = validate_suite(path)
        if issues:
            reason = "; ".join(_one_line(issue) for issue in issues)
            typer.echo(f"FAIL {path}: {reason}")
            failed_count += 1
        else:
            typer.echo(f"OK {path}")

    if failed_count:
        raise typer.Exit(code=1)


def _load_mock_sequences(provider, suite) -> None:
    """Give the mock provider each case's scripted per-attempt responses (metadata.mock_responses)."""
    from llm_evals.providers.mock import MockProvider

    if not isinstance(provider, MockProvider):
        return
    for case in suite.cases:
        responses = case.metadata.get("mock_responses")
        if responses:
            provider.sequences[case.prompt] = [str(r) for r in responses]


def _print_reliability(reliability) -> None:
    k = reliability.k
    console.print()
    console.print(f"[bold]Reliability over {k} attempts[/bold]")
    console.print(
        f"  pass@1 {reliability.pass_at_1:.0%}   pass@{k} {reliability.pass_at_k:.0%}   "
        f"pass^{k} {reliability.pass_hat_k:.0%}"
    )
    for case in reliability.cases:
        marks = "".join("P" if a else "F" for a in case.attempts)
        flag = "" if case.pass_hat_k else "  <- not every time"
        console.print(f"  {case.case_id:<32} {marks}{flag}")


def _suite_paths_for_target(target: Path, discover_suites) -> list[Path]:
    """Resolve the default validation target into suite files."""
    try:
        exists = target.exists()
    except OSError as e:
        _print_path_error(f"{target}: {e}")
        raise typer.Exit(code=2)

    if not exists:
        _print_path_error(f"{target}: path does not exist")
        raise typer.Exit(code=2)

    if target.is_file():
        return [_readable_suite_file(target)]

    if not target.is_dir():
        _print_path_error(f"{target}: expected a file or directory")
        raise typer.Exit(code=2)

    if not os.access(target, os.R_OK):
        _print_path_error(f"{target}: path is not readable")
        raise typer.Exit(code=2)

    suites = discover_suites(target)
    if not suites:
        typer.echo(f"FAIL {target}: no suites found")
        raise typer.Exit(code=1)

    return suites


def _readable_suite_file(path: Path) -> Path:
    try:
        exists = path.exists()
    except OSError as e:
        _print_path_error(f"{path}: {e}")
        raise typer.Exit(code=2)

    if not exists:
        _print_path_error(f"{path}: path does not exist")
        raise typer.Exit(code=2)

    if path.is_dir():
        _print_path_error(f"{path}: expected a file, got a directory")
        raise typer.Exit(code=2)

    if not path.is_file():
        _print_path_error(f"{path}: expected a file")
        raise typer.Exit(code=2)

    if not os.access(path, os.R_OK):
        _print_path_error(f"{path}: path is not readable")
        raise typer.Exit(code=2)

    return path


def _one_line(message: str) -> str:
    return " ".join(str(message).split())


def _print_path_error(message: str) -> None:
    typer.echo(f"ERROR {message}", err=True)


@app.command(name="list")
def list_suites(
    directory: str = typer.Option("eval_suites", help="Directory to search for suites"),
):
    """List available eval suites."""
    from llm_evals.config import discover_suites, load_suite

    suites = discover_suites(directory)
    if not suites:
        console.print(f"[yellow]No eval suites found in {directory}[/yellow]")
        return

    from rich.table import Table

    table = Table(title="Available Eval Suites")
    table.add_column("Name", style="cyan")
    table.add_column("Path")
    table.add_column("Cases", justify="right")
    table.add_column("Stages")
    table.add_column("Model")

    for suite_path in suites:
        try:
            suite = load_suite(suite_path)
            table.add_row(
                suite.name,
                str(suite_path.parent.relative_to(Path(directory))),
                str(len(suite.cases)),
                ", ".join(suite.stages),
                suite.model,
            )
        except Exception as e:
            table.add_row(str(suite_path), "", "ERR", str(e), "")

    console.print(table)


@app.command()
def init(
    name: str = typer.Argument(..., help="Name for the new eval suite"),
    directory: str = typer.Option("eval_suites", help="Parent directory"),
):
    """Scaffold a new eval suite."""
    import yaml

    suite_dir = Path(directory) / name
    cases_dir = suite_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    suite_config = {
        "name": name,
        "description": f"Eval suite for {name}",
        "version": "1.0",
        "model": "claude-sonnet-4-20250514",
        "provider": "anthropic",
        "stages": ["deterministic", "persona", "judge"],
        "fail_fast": True,
        "thresholds": {
            "deterministic_pass_rate": 0.9,
            "persona_min_score": 3.5,
            "judge_min_score": 3.5,
            "regression_tolerance": 0.05,
        },
        "personas": [
            {
                "name": "domain_expert",
                "description": (
                    "You are a domain expert evaluating this response for accuracy "
                    "and completeness."
                ),
                "weight": 1.0,
                "rubric": [
                    {
                        "name": "accuracy",
                        "description": "Is the information correct?",
                        "weight": 2.0,
                    },
                    {
                        "name": "completeness",
                        "description": "Does it address all aspects?",
                        "weight": 1.0,
                    },
                ],
            }
        ],
        "judge": {
            "model": "claude-sonnet-4-20250514",
            "provider": "anthropic",
            "require_chain_of_thought": True,
            "confidence_threshold": 0.7,
            "rubric": [
                {
                    "name": "overall_quality",
                    "description": "Holistic quality assessment",
                    "weight": 1.0,
                },
                {
                    "name": "faithfulness",
                    "description": "Is the response grounded in facts?",
                    "weight": 2.0,
                },
            ],
        },
        "cases": ["cases/example.yaml"],
    }

    example_case = {
        "id": f"{name}-example-001",
        "description": "Example test case",
        "prompt": "Hello, how can you help me?",
        "reference_output": "I can help you with a variety of tasks. How can I assist you today?",
        "assertions": [
            {"type": "contains", "value": "help"},
            {"type": "max_length", "value": 500},
        ],
        "tags": ["example"],
    }

    with open(suite_dir / "suite.yaml", "w") as f:
        yaml.dump(suite_config, f, default_flow_style=False, sort_keys=False)

    with open(cases_dir / "example.yaml", "w") as f:
        yaml.dump(example_case, f, default_flow_style=False, sort_keys=False)

    console.print(f"[green]PASS: Created eval suite at {suite_dir}[/green]")
    console.print(f"  - {suite_dir / 'suite.yaml'}")
    console.print(f"  - {cases_dir / 'example.yaml'}")


@app.command()
def report(
    results_path: str = typer.Argument(..., help="Path to results JSON file"),
    output_dir: str = typer.Option("./eval-results", help="Directory for HTML report"),
):
    """Generate an HTML report from saved JSON results."""
    from llm_evals.reporting.html import generate_html_report
    from llm_evals.reporting.json_report import load_json_report

    result = load_json_report(results_path)
    path = generate_html_report(result, output_dir)
    console.print(f"[green]PASS: HTML report generated at {path}[/green]")


if __name__ == "__main__":
    app()
