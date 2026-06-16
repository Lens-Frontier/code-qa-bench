"""Data models for code_qa_bench."""

from __future__ import annotations

from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Category(str, Enum):
    """Level-1 question type based on SWE-QA taxonomy."""

    WHAT = "what"  # Factual inquiry: architecture, concept, dependency
    WHY = "why"  # Causal explanation: design rationale, purpose, performance
    WHERE = "where"  # Location identification: data/control-flow, feature, identifier
    HOW = "how"  # Procedural explanation: system design, algorithm, API/framework

    # Legacy values kept for backward compatibility with existing tasks.json
    BEHAVIOR = "behavior"
    LOCALIZATION = "localization"
    ARCHITECTURE = "architecture"


class SubType(str, Enum):
    """Level-2 question intention (12 fine-grained types from SWE-QA taxonomy)."""

    # What
    ARCHITECTURE_EXPLORATION = "architecture_exploration"
    CONCEPT_DEFINITION = "concept_definition"
    DEPENDENCY_TRACING = "dependency_tracing"
    # Why
    DESIGN_RATIONALE = "design_rationale"
    PURPOSE_EXPLORATION = "purpose_exploration"
    PERFORMANCE = "performance"
    # Where
    DATA_CONTROL_FLOW = "data_control_flow"
    FEATURE_LOCATION = "feature_location"
    IDENTIFIER_LOCATION = "identifier_location"
    # How
    SYSTEM_DESIGN = "system_design"
    ALGORITHM_IMPLEMENTATION = "algorithm_implementation"
    API_FRAMEWORK_SUPPORT = "api_framework_support"


# Mapping from Level-2 sub-type to Level-1 category
SUBTYPE_TO_CATEGORY: dict[SubType, Category] = {
    SubType.ARCHITECTURE_EXPLORATION: Category.WHAT,
    SubType.CONCEPT_DEFINITION: Category.WHAT,
    SubType.DEPENDENCY_TRACING: Category.WHAT,
    SubType.DESIGN_RATIONALE: Category.WHY,
    SubType.PURPOSE_EXPLORATION: Category.WHY,
    SubType.PERFORMANCE: Category.WHY,
    SubType.DATA_CONTROL_FLOW: Category.WHERE,
    SubType.FEATURE_LOCATION: Category.WHERE,
    SubType.IDENTIFIER_LOCATION: Category.WHERE,
    SubType.SYSTEM_DESIGN: Category.HOW,
    SubType.ALGORITHM_IMPLEMENTATION: Category.HOW,
    SubType.API_FRAMEWORK_SUPPORT: Category.HOW,
}

# Mapping from Level-1 category to its Level-2 sub-types
CATEGORY_SUBTYPES: dict[Category, list[SubType]] = {
    Category.WHAT: [SubType.ARCHITECTURE_EXPLORATION, SubType.CONCEPT_DEFINITION, SubType.DEPENDENCY_TRACING],
    Category.WHY: [SubType.DESIGN_RATIONALE, SubType.PURPOSE_EXPLORATION, SubType.PERFORMANCE],
    Category.WHERE: [SubType.DATA_CONTROL_FLOW, SubType.FEATURE_LOCATION, SubType.IDENTIFIER_LOCATION],
    Category.HOW: [SubType.SYSTEM_DESIGN, SubType.ALGORITHM_IMPLEMENTATION, SubType.API_FRAMEWORK_SUPPORT],
}

# Legacy category mapping (old → new)
LEGACY_CATEGORY_MAP: dict[str, Category] = {
    "behavior": Category.HOW,
    "localization": Category.WHERE,
    "architecture": Category.WHAT,
}


# ---------------------------------------------------------------------------
# Task definition (loaded from tasks.json)
# ---------------------------------------------------------------------------


class Task(BaseModel):
    """A single Q&A task in the benchmark."""

    id: str
    repo: str  # repo key matching repos.json
    question: str
    category: Category
    sub_type: SubType | None = None  # Level-2 intention (optional for legacy tasks)
    gold_answer: str
    rubric: list[str] = Field(default_factory=list)  # key points for scoring
    key_files: list[str] = Field(default_factory=list)  # relevant files for diagnosis
    source_doc: str | None = None  # original documentation chunk used to generate this task
    verification_verdict: str | None = None  # "pass", "fail", "warn", or None if skipped
    verification_issues: list[str] = Field(default_factory=list)  # issues found by doc-verification
    strip_verify_leakage: float | None = None  # fraction of claims that are doc-leakage (0.0-1.0)
    strip_verify_summary: str | None = None  # one-line summary of strip verification
    generation_status: str = "completed"  # "completed" or "failed"
    generation_error: str | None = None  # error message if failed


# ---------------------------------------------------------------------------
# Agent answer
# ---------------------------------------------------------------------------


class AgentAnswer(BaseModel):
    """An answer produced by an agent for a single task."""

    task_id: str
    model: str
    answer: str
    files_read: list[str] = Field(default_factory=list)  # files the agent opened
    trajectory: list[dict] = Field(default_factory=list)  # full agent conversation history
    status: str = "completed"  # "completed" or "failed"
    error: str | None = None  # error message if failed


# ---------------------------------------------------------------------------
# Judge results
# ---------------------------------------------------------------------------


class LLMJudgeScores(BaseModel):
    accuracy: float = Field(ge=0, le=5)
    completeness: float = Field(ge=0, le=5)
    specificity: float = Field(ge=0, le=5)
    explanation: str = ""

    @property
    def normalized(self) -> float:
        """Average of 3 axes, normalized to 0-1."""
        return (self.accuracy + self.completeness + self.specificity) / 15.0


class JudgeSample(BaseModel):
    """A single judge invocation (one of N samples)."""

    scores: LLMJudgeScores
    position: str = "gold_first"  # "gold_first" or "agent_first"


class JudgeResult(BaseModel):
    """Result of evaluating one agent answer."""

    task_id: str
    scores: LLMJudgeScores  # aggregated (median) scores
    samples: list[JudgeSample] = Field(default_factory=list)  # individual samples
    status: str = "completed"  # "completed" or "failed"
    error: str | None = None  # error message if failed

    @property
    def score(self) -> float:
        """Unified 0-1 score."""
        return self.scores.normalized


# ---------------------------------------------------------------------------
# Benchmark report
# ---------------------------------------------------------------------------


class CategoryScore(BaseModel):
    category: Category
    avg_score: float
    count: int


class RepoScore(BaseModel):
    repo: str
    avg_score: float
    count: int


class BenchmarkReport(BaseModel):
    """Aggregated results for one model run."""

    model: str
    overall_score: float
    category_scores: list[CategoryScore]
    repo_scores: list[RepoScore]
    results: list[JudgeResult]
    weaknesses: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent protocol
# ---------------------------------------------------------------------------


class AgentCallable(Protocol):
    async def __call__(self, repo_path: str, question: str) -> Any: ...
