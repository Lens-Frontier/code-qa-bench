"""Judge — evaluate agent answers via LLM judge.

Every question is scored by an LLM on 3 axes (accuracy / completeness /
specificity), each 0-5, normalized to a 0-1 score.

Improvements over naive single-shot judging:
- Think-then-score: the judge reasons step-by-step before assigning scores.
- Score anchoring: each axis has per-level descriptions (0-5).
- Position randomization: gold/agent answer order is randomized per sample.
- Multi-sample judging: run N times and take the median per axis.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from typing import Any

from .client import UnifiedClient, get_client, get_judge_samples
from .models import (
    AgentAnswer,
    JudgeResult,
    JudgeSample,
    LLMJudgeScores,
    Task,
)

# ---------------------------------------------------------------------------
# Prompt — think-then-score with anchoring
# ---------------------------------------------------------------------------

# Two prompt variants for position randomization.
# {answer_a} and {answer_b} are filled with gold/agent in either order.

_JUDGE_PROMPT_TEMPLATE = """\
You are an expert judge evaluating answers about a code repository.

## Question
{question}

## Answer A
{answer_a}

## Answer B
{answer_b}

## Key Points the Answer Should Cover (Rubric)
{rubric}

{position_instruction}

## Step 1: Analyze

Before scoring, reason through each axis carefully:

- **Accuracy analysis**: Compare {target_label}'s factual claims against the reference. \
List any incorrect statements about the code (wrong file paths, wrong function behavior, \
wrong class relationships).
- **Completeness analysis**: Go through each rubric point and note whether {target_label} \
covers it, partially covers it, or misses it entirely.
- **Specificity analysis**: List the specific code references {target_label} makes \
(file paths, function/class names, code patterns). Note any vague or generic statements.

## Step 2: Score

After your analysis, score {target_label} on three axes using these anchored scales:

### Accuracy (0-5)
- **5**: All factual claims are correct; no errors about code behavior or structure
- **4**: Minor inaccuracy that does not affect overall understanding
- **3**: Partially correct; some claims are wrong but core understanding is right
- **2**: Significant errors that undermine the answer's reliability
- **1**: Mostly wrong; fundamental misunderstanding of the code
- **0**: Completely incorrect or fabricated

### Completeness (0-5)
- **5**: All rubric points are thoroughly covered
- **4**: Most rubric points covered; one minor point missing
- **3**: About half of the rubric points covered
- **2**: Only a few rubric points addressed
- **1**: Barely touches on the topic; most points missing
- **0**: Does not address any rubric point

### Specificity (0-5)
- **5**: References specific files, functions, classes, and code patterns throughout
- **4**: Most claims cite specific code locations; one or two vague statements
- **3**: Mix of specific and generic statements
- **2**: Mostly generic with a few specific references
- **1**: Almost entirely vague; one or two names mentioned without context
- **0**: Entirely vague; no specific code references at all

## Output Format

First write your analysis, then output a JSON block:

```json
{{
  "accuracy": <0-5>,
  "completeness": <0-5>,
  "specificity": <0-5>,
  "explanation": "<brief justification summarizing your analysis>"
}}
```
"""

_POSITION_GOLD_FIRST = (
    "Answer A is the reference answer. "
    "Your job is to evaluate **Answer B** (the agent's answer) against Answer A and the rubric."
)
_POSITION_AGENT_FIRST = (
    "Answer B is the reference answer. "
    "Your job is to evaluate **Answer A** (the agent's answer) against Answer B and the rubric."
)


def _build_judge_prompt(
    question: str,
    gold_answer: str,
    agent_answer: str,
    rubric_text: str,
    gold_first: bool = True,
) -> str:
    """Build the judge prompt with the specified answer ordering."""
    if gold_first:
        answer_a = gold_answer
        answer_b = agent_answer
        position_instruction = _POSITION_GOLD_FIRST
        target_label = "Answer B"
    else:
        answer_a = agent_answer
        answer_b = gold_answer
        position_instruction = _POSITION_AGENT_FIRST
        target_label = "Answer A"

    return _JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        answer_a=answer_a,
        answer_b=answer_b,
        rubric=rubric_text,
        position_instruction=position_instruction,
        target_label=target_label,
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _sanitize_json_string(s: str) -> str:
    """Fix common LLM JSON mistakes: escaped single quotes, trailing commas."""
    s = s.replace("\\'", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _try_json_loads(s: str):
    """Try json.loads with sanitization fallback. Returns parsed object or None."""
    for text in (s, _sanitize_json_string(s)):
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _parse_judge_response(text: str) -> dict[str, Any]:
    """Extract JSON scores from judge response that includes analysis text."""
    # Strategy 1: fenced code block
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        result = _try_json_loads(fence_match.group(1).strip())
        if result is not None:
            return result

    # Strategy 2: find last { ... } block (the analysis comes first)
    brace_matches = list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))
    if brace_matches:
        for match in reversed(brace_matches):
            result = _try_json_loads(match.group(0))
            if result is not None and "accuracy" in result:
                return result

    # Strategy 3: greedy match from first { to last }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        result = _try_json_loads(text[first_brace : last_brace + 1])
        if result is not None:
            return result

    raise ValueError(f"Could not extract JSON scores from judge response ({len(text)} chars). Preview: {text[:300]!r}")


# ---------------------------------------------------------------------------
# Single judge call
# ---------------------------------------------------------------------------


async def _judge_single(
    task: Task,
    answer: str,
    model: str,
    client: UnifiedClient,
    gold_first: bool = True,
) -> JudgeSample:
    """Run one judge call and return a JudgeSample."""
    rubric_text = "\n".join(f"- {point}" for point in task.rubric) if task.rubric else "(no rubric)"

    prompt = _build_judge_prompt(
        question=task.question,
        gold_answer=task.gold_answer,
        agent_answer=answer,
        rubric_text=rubric_text,
        gold_first=gold_first,
    )

    response = await client.create_message(
        model=model,
        max_tokens=2048,  # more room for chain-of-thought + JSON
        messages=[{"role": "user", "content": prompt}],
    )

    text_blocks = [b for b in response.content if b.type == "text"]
    if not text_blocks:
        raise ValueError("Judge returned empty response (no text content)")
    text = text_blocks[0].text.strip()

    data = _parse_judge_response(text)
    scores = LLMJudgeScores(
        accuracy=float(data["accuracy"]),
        completeness=float(data["completeness"]),
        specificity=float(data["specificity"]),
        explanation=data.get("explanation", ""),
    )
    return JudgeSample(
        scores=scores,
        position="gold_first" if gold_first else "agent_first",
    )


# ---------------------------------------------------------------------------
# Multi-sample aggregation
# ---------------------------------------------------------------------------


def _aggregate_samples(samples: list[JudgeSample]) -> LLMJudgeScores:
    """Aggregate multiple judge samples by taking the median of each axis."""
    if len(samples) == 1:
        return samples[0].scores

    accuracies = [s.scores.accuracy for s in samples]
    completeness_vals = [s.scores.completeness for s in samples]
    specificities = [s.scores.specificity for s in samples]

    explanations = [s.scores.explanation for s in samples if s.scores.explanation]
    combined_explanation = (
        f"Median of {len(samples)} samples. " + " | ".join(explanations[:2])  # include first 2 explanations for context
    )

    return LLMJudgeScores(
        accuracy=statistics.median(accuracies),
        completeness=statistics.median(completeness_vals),
        specificity=statistics.median(specificities),
        explanation=combined_explanation,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def judge_open_ended(
    task: Task,
    answer: str,
    model: str = "claude-sonnet-4-20250514",
    client: UnifiedClient | None = None,
    num_samples: int | None = None,
) -> JudgeResult:
    """Score an answer using multi-sample judging with position randomization.

    Args:
        task: The benchmark task (includes question, gold answer, rubric).
        answer: The agent's answer to judge.
        model: Model ID for the judge LLM.
        client: Optional pre-configured client.
        num_samples: How many judge calls to make. Defaults to config
            ``judge_samples`` (fallback: 1). Each sample randomizes the
            position of the gold vs agent answer.

    Returns:
        JudgeResult with aggregated (median) scores and individual samples.
    """
    if num_samples is None:
        num_samples = get_judge_samples()
    num_samples = max(1, num_samples)

    client = client or get_client()

    samples: list[JudgeSample] = []
    for i in range(num_samples):
        # Randomize position for each sample
        gold_first = random.choice([True, False])
        sample = await _judge_single(
            task,
            answer,
            model,
            client,
            gold_first=gold_first,
        )
        samples.append(sample)

    aggregated = _aggregate_samples(samples)

    return JudgeResult(
        task_id=task.id,
        scores=aggregated,
        samples=samples,
    )


async def judge_answer(
    task: Task,
    agent_answer: AgentAnswer,
    judge_model: str = "claude-sonnet-4-20250514",
    client: UnifiedClient | None = None,
    num_samples: int | None = None,
) -> JudgeResult:
    """Judge a single agent answer using the LLM judge."""
    return await judge_open_ended(
        task,
        agent_answer.answer,
        model=judge_model,
        client=client,
        num_samples=num_samples,
    )
