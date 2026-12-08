"""Abstract base class for evaluation stages."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from llm_evals.models import EvalCase, EvalSuite, RubricDimension, StageResult


def read_rubric_scores(
    rubric: list[RubricDimension], supplied: dict[str, Any], stage: str, persona: str | None = None
) -> tuple[dict[str, float], list[str]]:
    """Keep a dimension's existing score fallback separate from evidence returned by the grader."""
    dimension_scores = {}
    evaluated_checks = []
    for dimension in rubric:
        raw = supplied.get(dimension.name, 0.0)
        score = float(raw)
        if dimension.name in supplied and not isinstance(raw, bool) and math.isfinite(score):
            evaluated_checks.append(dimension.coverage_label(stage, persona))
        dimension_scores[dimension.name] = max(dimension.scale_min, min(dimension.scale_max, score))
    return dimension_scores, evaluated_checks


class EvalStage(ABC):
    """Base class for all evaluation stages."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stage identifier (e.g., 'deterministic', 'persona', 'judge')."""
        ...

    @abstractmethod
    def evaluate(self, case: EvalCase, model_output: str, suite: EvalSuite) -> StageResult:
        """Evaluate a single case's model output. Returns a StageResult."""
        ...
