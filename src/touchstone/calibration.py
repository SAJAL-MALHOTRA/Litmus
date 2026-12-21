from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from touchstone.models import Score


@dataclass(frozen=True)
class CalibrationMetrics:
    target: str
    samples: int
    mean_absolute_error: float
    mean_bias: float
    brier_score: float


def judge_calibration(scores: list[Score]) -> list[CalibrationMetrics]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for score in scores:
        if (
            score.scorer == "llm-judge"
            and score.value is not None
            and score.human_label is not None
        ):
            grouped[score.target].append((score.value, score.human_label))

    summaries: list[CalibrationMetrics] = []
    for target, pairs in sorted(grouped.items()):
        differences = [predicted - human for predicted, human in pairs]
        summaries.append(CalibrationMetrics(
            target=target,
            samples=len(pairs),
            mean_absolute_error=sum(abs(diff) for diff in differences) / len(pairs),
            mean_bias=sum(differences) / len(pairs),
            brier_score=sum(diff * diff for diff in differences) / len(pairs),
        ))
    return summaries
