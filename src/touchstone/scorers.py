from __future__ import annotations

import re
from typing import Protocol

from touchstone.models import Case, Score, Trace


class Scorer(Protocol):
    name: str

    def score(self, case: Case, trace: Trace) -> Score: ...


class ExactScorer:
    name = "exact"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        passed = actual == case.expected
        return _score(case, trace, self.name, actual, passed,
                      "output equals expected text" if passed else "output differs from expected text")


class ContainsScorer:
    name = "contains"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        passed = case.expected in actual
        return _score(case, trace, self.name, actual, passed,
                      "output contains expected text" if passed else "output does not contain expected text")


class RegexScorer:
    name = "regex"

    def score(self, case: Case, trace: Trace) -> Score:
        actual = trace.output or ""
        try:
            passed = re.search(case.expected, actual) is not None
            details = "pattern matched" if passed else "pattern did not match"
        except re.error as exc:
            passed = False
            details = f"invalid regex: {exc}"
        return _score(case, trace, self.name, actual, passed, details)


SCORERS: dict[str, type[Scorer]] = {
    ExactScorer.name: ExactScorer,
    ContainsScorer.name: ContainsScorer,
    RegexScorer.name: RegexScorer,
}


def _score(
    case: Case, trace: Trace, scorer: str, actual: str, passed: bool, details: str
) -> Score:
    if trace.error:
        passed = False
        details = f"target error: {trace.error}"
    return Score(
        trace_id=trace.id,
        case_id=case.id,
        target=trace.target,
        scorer=scorer,
        passed=passed,
        expected=case.expected,
        actual=actual,
        details=details,
    )
