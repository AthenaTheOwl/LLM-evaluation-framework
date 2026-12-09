import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from llm_evals.models import EvalCase, EvalSuite, JudgeConfig, Persona, RubricDimension
from llm_evals.providers.mock import MockProvider
from llm_evals.reporting.regression import compare_baseline, save_baseline
from llm_evals.runner import EvalRunner

ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_gate_names_lost_assertions_in_every_output(tmp_path):
    suite = tmp_path / "suite"
    shutil.copytree(ROOT / "examples/quickstart_eval", suite)
    case_file = suite / "cases/mock_response.yaml"
    case = yaml.safe_load(case_file.read_text(encoding="utf-8"))
    original = list(case["assertions"])
    case["assertions"].append(original[0])
    case_file.write_text(yaml.safe_dump(case), encoding="utf-8")

    def run(*flags):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "llm_evals.cli",
                "run",
                "suite",
                "--provider",
                "mock",
                "--stage",
                "deterministic",
                "--output",
                "all",
                "--output-dir",
                "reports",
                *flags,
            ],
            cwd=tmp_path,
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"},
        )

    assert run("--save-baseline").returncode == 0
    path = tmp_path / "baselines/quickstart-smoke.json"
    baseline = path.read_bytes()
    case["assertions"] = [original[1], original[0], original[0]]
    case_file.write_text(yaml.safe_dump(case), encoding="utf-8")
    assert run("--fail-on-regression").returncode == 0
    case["assertions"] = []
    case_file.write_text(yaml.safe_dump(case), encoding="utf-8")
    failure = run("--fail-on-regression", "--save-baseline")
    assert failure.returncode == 1 and "Missing baseline checks" in failure.stdout
    assert path.read_bytes() == baseline
    report = json.loads((tmp_path / "reports/results.json").read_text(encoding="utf-8"))
    assert report["aggregate_scores"] == {"deterministic": 1.0}
    gate = report["regression"]
    assert not gate["passed"] and gate["missing_case_ids"] == [] and gate["missing_metrics"] == []
    missing = gate["missing_checks"]["mock-response-smoke"]
    assert sorted(
        (json.loads(label.split(" ", 1)[1])["type"], n) for label, n in missing.items()
    ) == [
        ("contains", 2),
        ("not_contains", 1),
    ]
    html = (tmp_path / "reports/quickstart-smoke_report.html").read_text(encoding="utf-8")
    assert all(
        text in html
        for text in ("Missing baseline checks", "2 missing", "Traceback", "mock response")
    )

    legacy = json.loads(baseline)
    del legacy["case_checks"]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    older = run("--fail-on-regression")
    assert older.returncode == 0 and "Per-case check coverage unavailable" in older.stdout


def test_rubric_gate_tracks_scores_actually_supplied_for_each_case_and_persona(tmp_path):
    dimensions = [RubricDimension(name=name, description=name) for name in ("accuracy", "clarity")]
    suite = EvalSuite(
        name="rubric",
        model="mock",
        stages=["persona", "judge"],
        cases=[EvalCase(id="a", prompt="hello")],
        personas=[
            Persona(name=name, description=name, rubric=dimensions) for name in ("editor", "reader")
        ],
        judge=JudgeConfig(rubric=dimensions),
    )
    both = json.dumps({"dimension_scores": {"accuracy": 5, "clarity": 5}, "overall_score": 5})
    one = json.dumps({"dimension_scores": {"accuracy": 5}, "overall_score": 5})
    provider = MockProvider(default_response=both)
    runner = EvalRunner(suite, model_provider=MockProvider(), judge_provider=provider)
    save_baseline(runner.run(), tmp_path)
    # One persona and the judge now return only an overall rating for clarity.
    # The reader still reports both. Aggregate scores are identical.
    provider.responses = {"as a editor": one, "your assessment": one}
    result = runner.run()
    report = compare_baseline(result, baselines_dir=tmp_path)
    assert not report.passed and report.score_deltas == {"persona": 0.0, "judge": 0.0}
    missing = report.missing_checks["a"]
    labels = [(label.split(" ", 1)[0], json.loads(label.split(" ", 1)[1])) for label in missing]
    assert [(stage, config.get("persona"), config["name"]) for stage, config in labels] == [
        ("judge", None, "clarity"),
        ("persona", "editor", "clarity"),
    ]


def test_only_later_attempt_loses_rubric_evidence(tmp_path):
    criterion = RubricDimension(name="clarity", description="clear explanation")
    suite = EvalSuite(
        name="repeat-coverage",
        model="mock",
        stages=["judge"],
        cases=[EvalCase(id="a", prompt="hello")],
        judge=JudgeConfig(rubric=[criterion]),
    )
    full = json.dumps({"dimension_scores": {"clarity": 5}, "overall_score": 5})
    empty = json.dumps({"dimension_scores": {}, "overall_score": 5})
    provider = MockProvider(default_response=full)

    def evaluate(repeats):
        return EvalRunner(suite, MockProvider(), provider, repeats=repeats).run()

    save_baseline(evaluate(2), tmp_path)
    assert compare_baseline(evaluate(1), baselines_dir=tmp_path).passed
    assert compare_baseline(evaluate(3), baselines_dir=tmp_path).passed
    judge_prompt = provider.call_log[0]["prompt"]
    provider.sequences[judge_prompt] = [full, empty, full]
    result = evaluate(3)
    assert result.case_results[0].observed_checks() == {criterion.coverage_label("judge"): 1}
    assert result.case_results[0].guaranteed_checks == {}
    report = compare_baseline(result, baselines_dir=tmp_path)
    assert not report.passed and report.score_deltas == {"judge": 0.0}
    assert report.missing_checks == {"a": {criterion.coverage_label("judge"): 1}}


def _run_quickstart(tmp_path, *flags):
    suite = tmp_path / "suite"
    if not suite.exists():
        shutil.copytree(ROOT / "examples/quickstart_eval", suite)
    return subprocess.run(
        [
            sys.executable, "-m", "llm_evals.cli", "run", "suite", "--provider", "mock",
            "--stage", "deterministic", "--output", "console", "--output-dir", "reports", *flags,
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"},
    )


def test_first_run_can_gate_and_save_the_baseline_together(tmp_path):
    without_save = _run_quickstart(tmp_path, "--fail-on-regression")
    assert without_save.returncode == 1
    assert "Create one with --save-baseline" in without_save.stdout
    assert not (tmp_path / "baselines").exists()

    first = _run_quickstart(tmp_path, "--fail-on-regression", "--save-baseline")
    assert first.returncode == 0, first.stdout
    assert "Create one with --save-baseline" not in first.stdout
    assert (tmp_path / "baselines/quickstart-smoke.json").exists()


def test_regression_still_fails_and_keeps_the_saved_baseline(tmp_path):
    assert _run_quickstart(tmp_path, "--save-baseline").returncode == 0
    path = tmp_path / "baselines/quickstart-smoke.json"
    baseline = path.read_bytes()
    case_file = tmp_path / "suite/cases/mock_response.yaml"
    case = yaml.safe_load(case_file.read_text(encoding="utf-8"))
    case["assertions"] = []
    case_file.write_text(yaml.safe_dump(case), encoding="utf-8")
    failure = _run_quickstart(tmp_path, "--fail-on-regression", "--save-baseline")
    assert failure.returncode == 1 and "Missing baseline checks" in failure.stdout
    assert path.read_bytes() == baseline
