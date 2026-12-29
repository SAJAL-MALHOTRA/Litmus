from __future__ import annotations

import json
import math
import re
from collections import Counter
from importlib.metadata import entry_points
from typing import Any, Protocol

from touchstone.models import Case, Score, Trace


class Scorer(Protocol):
    name: str
    component: str

    def score(self, case: Case, trace: Trace) -> Score: ...


class ExactScorer:
    name = "exact"
    component = "generation"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        passed = actual == case.expected
        return _score(case, trace, self.name, case.expected, actual, passed,
                      "output equals expected text" if passed else "output differs from expected text")


class ContainsScorer:
    name = "contains"
    component = "generation"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        passed = case.expected in actual
        return _score(case, trace, self.name, case.expected, actual, passed,
                      "output contains expected text" if passed else "output does not contain expected text")


class RegexScorer:
    name = "regex"
    component = "generation"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        try:
            passed = re.search(case.expected, actual) is not None
            details = "pattern matched" if passed else "pattern did not match"
        except re.error as exc:
            passed = False
            details = f"invalid regex: {exc}"
        return _score(case, trace, self.name, case.expected, actual, passed, details)


class RetrievalScorer:
    component = "retrieval"

    def __init__(self, k: int | None = None):
        self.k = k

    def score(self, case: Case, trace: Trace) -> Score:
        raise NotImplementedError

    def _score_metric(
        self,
        case: Case,
        trace: Trace,
        value: float,
        relevant: set[str],
        retrieved: list[str],
        matched: int,
    ) -> Score:
        thresholds = case.metadata.get("score_thresholds", {})
        if not isinstance(thresholds, dict):
            return _score(
                case, trace, self.name, ",".join(sorted(relevant)), ",".join(retrieved),
                False, "score_thresholds must be an object", component=self.component,
                value=value,
            )
        threshold = thresholds.get(self.name)
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            return _score(
                case, trace, self.name, ",".join(sorted(relevant)), ",".join(retrieved),
                False, f"invalid threshold for {self.name}", component=self.component,
                value=value,
            )
        passed = threshold is None or value >= threshold
        details = f"{self.name}={value:.3f}; matched {matched} relevant document(s)"
        if threshold is not None:
            details += f"; threshold={threshold:.3f}"
        return _score(
            case, trace, self.name, ",".join(sorted(relevant)), ",".join(retrieved),
            passed, details, component=self.component, value=value,
            threshold=threshold,
        )

    def _inputs(self, case: Case, trace: Trace) -> tuple[set[str], list[str]] | Score:
        raw_relevant = case.metadata.get("relevant_document_ids")
        if (
            not isinstance(raw_relevant, list)
            or not raw_relevant
            or any(not isinstance(item, str) or not item for item in raw_relevant)
        ):
            return _score(
                case, trace, self.name, "", "", False,
                "metadata.relevant_document_ids must be a non-empty list of IDs",
                component=self.component,
            )
        relevant = set(raw_relevant)
        documents = trace.retrieved_documents[:self.k] if self.k else trace.retrieved_documents
        retrieved = [document.id for document in documents]
        return relevant, retrieved


class RecallAtKScorer(RetrievalScorer):
    def __init__(self, k: int = 5):
        super().__init__(k)
        self.name = f"recall@{k}"

    def score(self, case: Case, trace: Trace) -> Score:
        inputs = self._inputs(case, trace)
        if isinstance(inputs, Score):
            return inputs
        relevant, retrieved = inputs
        matched = len(relevant.intersection(retrieved))
        value = matched / len(relevant)
        return self._score_metric(case, trace, value, relevant, retrieved, matched)


class PrecisionAtKScorer(RetrievalScorer):
    def __init__(self, k: int = 5):
        super().__init__(k)
        self.name = f"precision@{k}"

    def score(self, case: Case, trace: Trace) -> Score:
        inputs = self._inputs(case, trace)
        if isinstance(inputs, Score):
            return inputs
        relevant, retrieved = inputs
        matched = len(relevant.intersection(retrieved))
        value = matched / self.k
        return self._score_metric(case, trace, value, relevant, retrieved, matched)


class MeanReciprocalRankScorer(RetrievalScorer):
    name = "mrr"

    def __init__(self):
        super().__init__()

    def score(self, case: Case, trace: Trace) -> Score:
        inputs = self._inputs(case, trace)
        if isinstance(inputs, Score):
            return inputs
        relevant, retrieved = inputs
        rank = next(
            (index for index, document_id in enumerate(retrieved, start=1)
             if document_id in relevant),
            None,
        )
        value = 1 / rank if rank else 0.0
        return self._score_metric(
            case, trace, value, relevant, retrieved, int(rank is not None)
        )


class TaskSuccessScorer:
    name = "task-success"
    component = "agent"

    def score(self, case: Case, trace: Trace) -> Score:
        has_outcome = "expected_outcome" in case.metadata
        has_state = "expected_state" in case.metadata
        if not has_outcome and not has_state:
            return _score(
                case, trace, self.name, "", trace.output or "", False,
                "metadata.expected_outcome or metadata.expected_state is required",
                component=self.component,
            )
        checks: list[bool] = []
        expected_parts: list[str] = []
        if has_outcome:
            expected = case.metadata["expected_outcome"]
            if not isinstance(expected, str):
                return _score(
                    case, trace, self.name, str(expected), trace.output or "", False,
                    "metadata.expected_outcome must be a string",
                    component=self.component,
                )
            expected_parts.append(f"outcome={expected!r}")
            checks.append(trace.output == expected)
        if has_state:
            expected_state = case.metadata["expected_state"]
            if not isinstance(expected_state, dict):
                return _score(
                    case, trace, self.name, str(expected_state),
                    json.dumps(trace.final_state, sort_keys=True), False,
                    "metadata.expected_state must be an object",
                    component=self.component,
                )
            expected_parts.append(f"state={json.dumps(expected_state, sort_keys=True)}")
            checks.append(_is_subset(expected_state, trace.final_state))
        passed = all(checks)
        actual = json.dumps(
            {"output": trace.output, "final_state": trace.final_state},
            sort_keys=True,
        )
        return _score(
            case, trace, self.name, "; ".join(expected_parts), actual, passed,
            "expected outcome and state matched" if passed else "expected outcome or state did not match",
            component=self.component, value=1.0 if passed else 0.0,
        )


class ToolCallValidityScorer:
    name = "tool-validity"
    component = "agent"

    def score(self, case: Case, trace: Trace) -> Score:
        allowed = case.metadata.get("valid_tools")
        if not isinstance(allowed, list) or any(not isinstance(item, str) for item in allowed):
            return _score(
                case, trace, self.name, "", ",".join(step.tool_name for step in trace.agent_steps),
                False, "metadata.valid_tools must be a list of tool names",
                component=self.component,
            )
        invalid = [step.tool_name for step in trace.agent_steps if step.tool_name not in allowed]
        return _score(
            case, trace, self.name, ",".join(allowed),
            ",".join(step.tool_name for step in trace.agent_steps),
            not invalid,
            "all tool calls are allowed" if not invalid else f"invalid tool calls: {', '.join(invalid)}",
            component=self.component, value=1.0 if not invalid else 0.0,
        )


class StepEfficiencyScorer:
    name = "step-efficiency"
    component = "agent"

    def score(self, case: Case, trace: Trace) -> Score:
        max_steps = case.metadata.get("max_steps")
        actual_steps = len(trace.agent_steps)
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
            return _score(
                case, trace, self.name, "", str(actual_steps), False,
                "metadata.max_steps must be a non-negative integer",
                component=self.component,
            )
        passed = actual_steps <= max_steps
        return _score(
            case, trace, self.name, str(max_steps), str(actual_steps), passed,
            f"{actual_steps} step(s); limit={max_steps}",
            component=self.component,
            value=float(actual_steps),
            threshold=float(max_steps),
        )


class LoopDetectionScorer:
    name = "loop-detection"
    component = "agent"

    def score(self, case: Case, trace: Trace) -> Score:
        threshold = case.metadata.get("loop_threshold", 3)
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 2:
            return _score(
                case, trace, self.name, "repeat threshold >= 2",
                str(len(trace.agent_steps)), False,
                "metadata.loop_threshold must be an integer of at least 2",
                component=self.component,
            )
        signatures = Counter(
            (step.tool_name, json.dumps(step.arguments, sort_keys=True, separators=(",", ":")))
            for step in trace.agent_steps
        )
        repeated = [tool for (tool, _), count in signatures.items() if count >= threshold]
        passed = not repeated
        return _score(
            case, trace, self.name, f"fewer than {threshold} identical calls",
            ",".join(step.tool_name for step in trace.agent_steps), passed,
            "no repeated tool-call loop detected" if passed
            else f"repeated tool-call loop: {', '.join(sorted(set(repeated)))}",
            component=self.component, value=1.0 if passed else 0.0,
        )


SCORERS: dict[str, type[Scorer]] = {
    ExactScorer.name: ExactScorer,
    ContainsScorer.name: ContainsScorer,
    RegexScorer.name: RegexScorer,
    MeanReciprocalRankScorer.name: MeanReciprocalRankScorer,
    TaskSuccessScorer.name: TaskSuccessScorer,
    ToolCallValidityScorer.name: ToolCallValidityScorer,
    StepEfficiencyScorer.name: StepEfficiencyScorer,
    LoopDetectionScorer.name: LoopDetectionScorer,
}


def _score(
    case: Case,
    trace: Trace,
    scorer: str,
    expected: str,
    actual: str,
    passed: bool,
    details: str,
    *,
    component: str = "generation",
    value: float | None = None,
    threshold: float | None = None,
) -> Score:
    if trace.error:
        passed = False
        details = f"target error: {trace.error}"
    return Score(
        trace_id=trace.id,
        case_id=case.id,
        target=trace.target,
        trial_index=trace.trial_index,
        scorer=scorer,
        passed=passed,
        expected=expected,
        actual=actual,
        details=details,
        component=component,
        value=value,
        threshold=threshold,
    )


def _is_subset(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return all(
        key in actual and (
            _is_subset(value, actual[key])
            if isinstance(value, dict) and isinstance(actual.get(key), dict)
            else actual[key] == value
        )
        for key, value in expected.items()
    )


def build_scorer(name: str) -> Scorer:
    if name in SCORERS:
        return SCORERS[name]()
    match = re.fullmatch(r"(recall|precision)@([1-9]\d*)", name)
    if match:
        k = int(match.group(2))
        return RecallAtKScorer(k) if match.group(1) == "recall" else PrecisionAtKScorer(k)
    for entry_point in _scorer_entry_points():
        if entry_point.name != name:
            continue
        loaded = entry_point.load()
        scorer = loaded() if callable(loaded) else loaded
        if (
            getattr(scorer, "name", None) != name
            or not isinstance(getattr(scorer, "component", None), str)
            or not scorer.component
            or not callable(getattr(scorer, "score", None))
        ):
            raise ValueError(
                f"scorer plugin {name!r} must provide a matching name, component, and score method"
            )
        return scorer
    raise ValueError(f"unknown scorer {name!r}")


def _scorer_entry_points():
    discovered = entry_points()
    if hasattr(discovered, "select"):
        return discovered.select(group="touchstone.scorers")
    return discovered.get("touchstone.scorers", [])
