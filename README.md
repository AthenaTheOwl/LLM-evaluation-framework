# LLM evaluation framework

Forty-nine cases sit in seven eval suites. A refund answer can pass its JSON shape and still fail the safety reviewer. This runner keeps those failures separate.

## What it does

This repo is a small evaluation bench for language-model behavior. It is built around fixtures, judge prompts, and repeatable reports rather than one grand score.

It checks:

- answer quality against expected behavior
- refusal behavior on unsafe or unsupported requests
- citation and grounding claims where the fixture includes source text
- structured-output shape
- regression drift across saved report runs

The point is modest and useful: make a model answer survive the same set of questions twice.

## Try it

Install the package, then run the evaluation suite:

```bash
python -m pip install -e .
llm-evals run eval_suites --output console
```

Three public research cases test whether an answer keeps the right denominator. ADK can report three passes and one crash as a 100% pass rate among verdicts. The same run delivered a passing result on 75% of attempts. The other cases test the comparison count in HarnessTax and whether the METR speed-up interval excludes 1. The mock responses are reference answers for testing the assertions. [Research grounding suite](eval_suites/research_grounding/suite.yaml)

Validate the checked-in suites without running models:

```bash
llm-evals validate eval_suites
```

Run the API-free quickstart fixture and write a JSON report:

```bash
llm-evals run examples/quickstart_eval --stage deterministic --provider mock --output json --output-dir examples/reports
```

The checked-in example report is `examples/reports/quickstart-smoke.json`.

Run each case more than once. A case that passes on the first try and fails on the second is not a case you can put in front of a customer, and a single run cannot see it:

```bash
llm-evals run examples/reliability_eval --stage deterministic --provider mock --repeat 3
```

```text
Reliability over 3 attempts
  pass@1 100%   pass@3 100%   pass^3 50%
  steady-refund-answer             PPP
  flaky-refund-window              PFP  <- not every time
```

pass@1 is the first attempt, pass@k is any attempt, and pass^k is every attempt. Add `--min-pass-hat-k 1.0` to exit 1 when any case is not reliable. The mock provider replays each case's `metadata.mock_responses` in order, one per attempt, so the fixture needs no API key.

The [handoff evaluation example](examples/handoff_eval/README.md) adds an offline
reviewer exercise covering failed verification, stale approval, missing effects,
and a clean control. Its deliberately intermittent mock verdict shows why a
passing first attempt can still fail the repeated-run reliability gate.

```bash
llm-evals run examples/handoff_eval --provider mock --stage deterministic --repeat 3 --min-pass-hat-k 1.0  # exit 1
```

With `--repeat`, a baseline comparison shows how much scores varied between runs next to each change, and calls a drop smaller than that variation within noise rather than a regression. `--save-baseline` stores each attempt's scores and their spread (max minus min); a later `--compare-baseline` flags a regression only when the drop exceeds the regression tolerance plus the larger of the two spreads. Max minus min over a few attempts is a crude measure and widens the band where nothing counts as a regression; the tolerance stays as the lower limit. Baselines saved without `--repeat` compare as before.

```bash
llm-evals run examples/reliability_eval --stage deterministic --provider mock --repeat 3 --save-baseline
llm-evals run examples/reliability_eval_drift_small --stage deterministic --provider mock --repeat 3 --compare-baseline --fail-on-regression  # within_noise, exit 0
llm-evals run examples/reliability_eval_drift_large --stage deterministic --provider mock --repeat 3 --compare-baseline --fail-on-regression  # regression, exit 1
```

### Checking baseline coverage

Save a run with `--save-baseline`, then use `--fail-on-regression` on the next run.
The gate lists missing case IDs, stages and checks per case. For example, the quickstart
case contains two assertions. Removing both still gives the empty deterministic stage
a score of 1.0, but the baseline gate exits 1 and names both missing checks.

Assertion identity includes its type, configured value and weight. Reordering assertions
or mapping keys preserves coverage. Two identical assertions count twice. For persona
and judge rubrics, coverage records a criterion's name, description, weight and scale
when the response supplies a finite score for that name. Each persona has its own
inventory. An overall rating alone supplies no evidence for individual criteria.
For repeated runs the gate uses the smallest count observed across all attempts.
If the judge supplied a clarity score on every baseline attempt and skips it once on
the next run, the gate flags that loss even when the first attempt was complete.
Runs with different repeat counts can be compared on the same basis.

Earlier baselines retain the comparisons their data supports. Save a fresh baseline to
enable the per-case check inventory or to accept an intentional suite change.

## Live demo

This repo ships a Streamlit wrapper for the same local runner.

<!-- live-url -->

Streamlit entrypoint:

```text
streamlit_app.py
```

Local run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Repo shape

```text
llm_eval_framework/
  cli.py
  runner.py
  schemas.py
  scoring.py
fixtures/
  suites/
  cases/
reports/
tests/
streamlit_app.py
```

## Why this exists

Most model demos make failure feel anecdotal. This repo makes it boring enough to repeat.

Each case has a fixture. Each run writes a report. The report can be checked in, compared, and used as evidence when a prompt, model, or scoring rule changes.

## Development

Run tests:

```bash
python -m pytest
```

Run formatting or linting only if the local checkout has those tools installed. The test suite is the contract for this repo.

## License

MIT.
