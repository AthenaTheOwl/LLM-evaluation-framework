"""Core data models for the llm-evals framework."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

# ── Config Models (loaded from YAML) ──────────────────────────────────────────


class AssertionType(str, Enum):
    EXACT_MATCH = "exact_match"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    REGEX = "regex"
    JSON_SCHEMA = "json_schema"
    MAX_LENGTH = "max_length"
    MIN_LENGTH = "min_length"
    STARTS_WITH = "starts_with"


class Assertion(BaseModel):
    type: AssertionType
    value: Any
    weight: float = 1.0

    def coverage_label(self) -> str:
        definition = self.model_dump(mode="json")
        return "deterministic " + json.dumps(definition, sort_keys=True, ensure_ascii=False)


class RubricDimension(BaseModel):
    name: str
    description: str
    weight: float = 1.0
    scale_min: int = 1
    scale_max: int = 5

    def coverage_label(self, stage: str, persona: Optional[str] = None) -> str:
        definition = self.model_dump(mode="json")
        if persona is not None:
            definition["persona"] = persona
        return stage + " " + json.dumps(definition, sort_keys=True, ensure_ascii=False)


class Persona(BaseModel):
    name: str
    description: str
    rubric: list[RubricDimension]
    weight: float = 1.0


class JudgeConfig(BaseModel):
    model: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    rubric: list[RubricDimension] = Field(default_factory=list)
    require_chain_of_thought: bool = True
    confidence_threshold: float = 0.7
    human_baseline: Optional[dict[str, float]] = None


class QualityThresholds(BaseModel):
    deterministic_pass_rate: float = 0.9
    persona_min_score: float = 3.5
    judge_min_score: float = 3.5
    regression_tolerance: float = 0.05


class EvalCase(BaseModel):
    id: str
    description: str = ""
    prompt: str
    system_prompt: Optional[str] = None
    reference_output: Optional[str] = None
    variables: dict[str, str] = Field(default_factory=dict)
    assertions: list[Assertion] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalSuite(BaseModel):
    name: str
    description: str = ""
    version: str = "1.0"
    model: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    stages: list[str] = Field(default_factory=lambda: ["deterministic", "persona", "judge"])
    fail_fast: bool = False
    personas: list[Persona] = Field(default_factory=list)
    judge: Optional[JudgeConfig] = None
    cases: list[EvalCase] = Field(default_factory=list)
    thresholds: QualityThresholds = Field(default_factory=QualityThresholds)


# ── Result Models ─────────────────────────────────────────────────────────────


class AssertionResult(BaseModel):
    type: AssertionType
    value: Any
    weight: float = 1.0
    passed: bool
    actual_value: Optional[str] = None
    message: str = ""


class StageResult(BaseModel):
    stage: str
    score: float
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    evaluated_checks: list[str] = Field(default_factory=list)


class DeterministicResult(StageResult):
    stage: str = "deterministic"
    assertion_results: list[AssertionResult] = Field(default_factory=list)


class PersonaScore(BaseModel):
    persona_name: str
    evaluated_checks: list[str] = Field(default_factory=list)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float = 0.0
    reasoning: str = ""


class PersonaResult(StageResult):
    stage: str = "persona"
    persona_scores: dict[str, PersonaScore] = Field(default_factory=dict)


class JudgeResult(StageResult):
    stage: str = "judge"
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float = 0.0
    reasoning: str = ""
    confidence: float = 0.0
    calibration_delta: Optional[float] = None


class EvalCaseResult(BaseModel):
    case_id: str
    model_output: str
    stage_results: list[StageResult] = Field(default_factory=list)
    # On repeat runs, the minimum observed count for each check across all attempts.
    guaranteed_checks: dict[str, int] | None = None
    overall_score: float = 0.0
    passed: bool = False
    latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)

    def observed_checks(self) -> Counter[str]:
        return Counter(check for stage in self.stage_results for check in stage.evaluated_checks)


class RegressionReport(BaseModel):
    baseline_run_id: str
    score_deltas: dict[str, float] = Field(default_factory=dict)
    regressions: list[str] = Field(default_factory=list)
    passed: bool = True
    # Older baselines recorded aggregate scores without listing their cases.
    missing_case_ids: list[str] | None = None
    missing_metrics: list[str] = Field(default_factory=list)
    # case_id -> check description -> number of missing occurrences.
    # None means the saved baseline has no per-check inventory.
    missing_checks: dict[str, dict[str, int]] | None = None
    # Filled only when the baseline was saved with --repeat > 1 (it carries a spread).
    baseline_spread: dict[str, float] = Field(default_factory=dict)
    current_spread: dict[str, float] = Field(default_factory=dict)
    verdicts: dict[str, str] = Field(default_factory=dict)


class CaseReliability(BaseModel):
    """One case run k times. pass^k asks whether it passed every time."""

    case_id: str
    attempts: list[bool] = Field(default_factory=list)
    pass_at_1: bool = False
    pass_at_k: bool = False
    pass_hat_k: bool = False


class ReliabilityReport(BaseModel):
    k: int
    pass_at_1: float = 0.0
    pass_at_k: float = 0.0
    pass_hat_k: float = 0.0
    cases: list[CaseReliability] = Field(default_factory=list)


class EvalSuiteResult(BaseModel):
    suite_name: str
    model: str
    run_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    case_results: list[EvalCaseResult] = Field(default_factory=list)
    aggregate_scores: dict[str, float] = Field(default_factory=dict)
    stage_thresholds: dict[str, float] = Field(default_factory=dict)
    stage_passed: dict[str, bool] = Field(default_factory=dict)
    pass_rate: float = 0.0
    passed: bool = False
    regression: Optional[RegressionReport] = None
    reliability: Optional[ReliabilityReport] = None
    # One aggregate-score dict per attempt; set only when --repeat > 1.
    attempt_scores: list[dict[str, float]] = Field(default_factory=list)
