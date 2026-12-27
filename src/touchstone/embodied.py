"""FindingDory offline frame-matching proxy scorers and trace helpers for Touchstone.

IMPORTANT SCIENTIFIC NOTE:
All generation scorers in this module evaluate *offline frame-index matching* as a
proxy metric. FindingDory's official High-Level Success Rate (HL-SR) requires
running the Habitat simulator (teleporting the robot to the predicted frame's
camera pose and checking distance, orientation, and target visibility). Never
report these offline frame-match proxy numbers as equivalent to published HL-SR.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from touchstone.models import Case, RetrievedDocument, Run, Score, Trace
from touchstone.runner import write_jsonl
from touchstone.scorers import _score


def parse_frame_lists(raw: str | Sequence[Any]) -> list[list[int]]:
    """Parse a FindingDory frame-list string into `list[list[int]]`.

    Accepts:
      - `"[[12, 13, 14]]"` -> `[[12, 13, 14]]`
      - `"[[12, 13], [45, 46]]"` -> `[[12, 13], [45, 46]]`
      - `"[12, 13]"` -> `[[12, 13]]`
      - Free-form text ending with a bracketed list, e.g. `"Answer: [[12, 13]]"`
    Returns `[]` on parse failure or non-integer contents.
    """
    if isinstance(raw, (list, tuple)):
        parsed: Any = list(raw)
    else:
        text = str(raw).strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            end = text.rfind("]")
            if end == -1:
                return []
            depth = 0
            start = -1
            for idx in range(end, -1, -1):
                ch = text[idx]
                if ch == "]":
                    depth += 1
                elif ch == "[":
                    depth -= 1
                    if depth == 0:
                        start = idx
                        break
            if start == -1:
                return []
            try:
                parsed = ast.literal_eval(text[start : end + 1])
            except Exception:
                return []

    if not isinstance(parsed, list) or not parsed:
        return []

    if all(isinstance(x, int) and not isinstance(x, bool) for x in parsed):
        return [[int(x) for x in parsed]]

    if all(
        isinstance(sub, list)
        and all(isinstance(x, int) and not isinstance(x, bool) for x in sub)
        for sub in parsed
    ):
        return [[int(x) for x in sub] for sub in parsed]

    return []


def _extract_index_map(trace: Trace) -> dict[int, int]:
    """Build local-position -> original-video-frame-index lookup from a Trace.

    Checks `trace.final_state["frame_index_map"]` first (list or dict), then
    falls back to the chronological order of `trace.retrieved_documents`.
    """
    raw_map = trace.final_state.get("frame_index_map")
    if isinstance(raw_map, list):
        return {pos: int(orig) for pos, orig in enumerate(raw_map)}
    if isinstance(raw_map, dict):
        result: dict[int, int] = {}
        for k, v in raw_map.items():
            try:
                result[int(k)] = int(v)
            except (TypeError, ValueError):
                continue
        return result

    # Fallback: position in trace.retrieved_documents -> original_frame_idx or doc.id
    fallback: dict[int, int] = {}
    for pos, doc in enumerate(trace.retrieved_documents):
        if "original_frame_idx" in doc.metadata:
            fallback[pos] = int(doc.metadata["original_frame_idx"])
        else:
            try:
                fallback[pos] = int(doc.id)
            except ValueError:
                continue
    return fallback


def _extract_retrieved_original_indices(trace: Trace) -> list[int]:
    """Return original video frame indices present in `trace.retrieved_documents`."""
    indices: list[int] = []
    for doc in trace.retrieved_documents:
        if "original_frame_idx" in doc.metadata:
            indices.append(int(doc.metadata["original_frame_idx"]))
        else:
            try:
                indices.append(int(doc.id))
            except ValueError:
                continue
    if indices:
        return indices
    # Fallback to frame_index_map values if retrieved_documents wasn't populated
    idx_map = _extract_index_map(trace)
    return [idx_map[pos] for pos in sorted(idx_map)]


def map_frame_lists_to_original(
    frame_lists: Sequence[Sequence[int]],
    trace: Trace,
) -> tuple[list[list[int]], int]:
    """Map predicted frame indices back to original full-video frame indices.

    Behavior depends on `trace.final_state.get("prediction_index_space", "original")`:
      - `"original"`: predictions already refer to original video frame indices
        (e.g., burned-in top-left frame numbers from `yali30/findingdory`).
      - `"local"`: predictions are 0-based positions in the subsampled/retrieved
        frame sequence (`0 .. K-1`), mapped via `frame_index_map` or
        `trace.retrieved_documents`.

    Returns:
      (mapped_lists, unmapped_count)
      Any out-of-range local index increments `unmapped_count` and is replaced
      with `-1` sentinel so it cannot accidentally match a valid frame.
    """
    index_space = str(trace.final_state.get("prediction_index_space", "original")).lower()
    if index_space == "original":
        return [[int(x) for x in sub] for sub in frame_lists], 0

    if index_space not in {"local", "subsampled"}:
        raise ValueError(
            f"unsupported prediction_index_space {index_space!r}; expected 'original' or 'local'"
        )

    idx_map = _extract_index_map(trace)
    mapped: list[list[int]] = []
    unmapped = 0
    for sub in frame_lists:
        mapped_sub: list[int] = []
        for pos in sub:
            key = int(pos)
            if key in idx_map:
                mapped_sub.append(idx_map[key])
            else:
                unmapped += 1
                mapped_sub.append(-1)
        mapped.append(mapped_sub)
    return mapped, unmapped


def map_gt_to_original(case: Case) -> list[list[int]]:
    """Parse ground-truth `case.expected` and map to original indices if `gt_index_map` is set."""
    gt_lists = parse_frame_lists(case.expected)
    raw_gt_map = case.metadata.get("gt_index_map")
    if not raw_gt_map:
        return gt_lists

    if isinstance(raw_gt_map, list):
        gt_map = {pos: int(orig) for pos, orig in enumerate(raw_gt_map)}
    elif isinstance(raw_gt_map, dict):
        gt_map = {int(k): int(v) for k, v in raw_gt_map.items()}
    else:
        return gt_lists

    return [[gt_map.get(int(x), -1) for x in sub] for sub in gt_lists]


def is_ordered_task(case: Case) -> bool:
    """Determine whether a multi-goal FindingDory task enforces subgoal order.

    Respects explicit `case.metadata["ordered"]` (bool) when present; otherwise
    treats categories containing `"unordered"` (e.g. Unordered Revisitation) as
    unordered and all other tasks as ordered.
    """
    if "ordered" in case.metadata and isinstance(case.metadata["ordered"], bool):
        return case.metadata["ordered"]
    low_cat = str(case.metadata.get("low_level_category", "")).lower()
    task_id = str(case.metadata.get("task_id", "")).lower()
    if "unordered" in low_cat or "unordered" in task_id:
        return False
    return True


def _sublist_precision(pred_sub: Sequence[int], gt_sub: Sequence[int]) -> float:
    if len(pred_sub) == 0 and len(gt_sub) == 0:
        return 1.0
    if len(pred_sub) == 0 or len(gt_sub) == 0:
        return 0.0
    gt_set = set(gt_sub)
    hits = sum(1 for elem in pred_sub if elem in gt_set)
    return hits / len(pred_sub)


def _sublist_any_hit(pred_sub: Sequence[int], gt_sub: Sequence[int]) -> bool:
    if len(pred_sub) == 0 and len(gt_sub) == 0:
        return True
    if len(pred_sub) == 0 or len(gt_sub) == 0:
        return False
    gt_set = set(gt_sub)
    return any(elem in gt_set for elem in pred_sub)


@dataclass(frozen=True)
class FrameMatchResult:
    """Offline frame-match proxy scores (NOT Habitat simulator HL-SR)."""

    precision_product: float
    strict_match: bool
    any_hit_all_subgoals: bool
    ordered: bool
    unmapped_indices: int
    mapped_pred: list[list[int]]
    gt_original: list[list[int]]


def evaluate_frame_match_proxy(
    pred_lists: Sequence[Sequence[int]],
    gt_lists: Sequence[Sequence[int]],
    *,
    ordered: bool = True,
    unmapped_indices: int = 0,
) -> FrameMatchResult:
    """Compute ordered or unordered multi-goal offline frame-match proxy scores.

    - Multiple valid frames per subgoal are supported (`gt_lists[m]` is any non-empty
      set of valid original frame indices for subgoal `m`).
    - When `ordered=True`: sublists are paired strictly in sequence `(pred[m], gt[m])`.
    - When `ordered=False`: finds the optimal one-to-one bipartite assignment between
      predicted sublists and ground-truth sublists (preventing duplicate matching to
      the same ground-truth subgoal) that maximizes `precision_product`.
    """
    pred = [[int(x) for x in sub] for sub in pred_lists]
    gt = [[int(x) for x in sub] for sub in gt_lists]

    if not pred or not gt or len(pred) != len(gt):
        return FrameMatchResult(
            precision_product=0.0,
            strict_match=False,
            any_hit_all_subgoals=False,
            ordered=ordered,
            unmapped_indices=unmapped_indices,
            mapped_pred=pred,
            gt_original=gt,
        )

    n_goals = len(gt)
    if ordered or n_goals == 1:
        precs = [_sublist_precision(p, g) for p, g in zip(pred, gt)]
        prod = float(math.prod(precs))
        all_hit = all(_sublist_any_hit(p, g) for p, g in zip(pred, gt))
    else:
        # Build precision matrix P[i][j] = precision(pred[i], gt[j])
        matrix = [
            [_sublist_precision(pred[i], gt[j]) for j in range(n_goals)]
            for i in range(n_goals)
        ]
        hit_matrix = [
            [_sublist_any_hit(pred[i], gt[j]) for j in range(n_goals)]
            for i in range(n_goals)
        ]
        if n_goals <= 7:
            best_prod = -1.0
            best_all_hit = False
            for perm in itertools.permutations(range(n_goals)):
                p_val = float(math.prod(matrix[i][perm[i]] for i in range(n_goals)))
                h_val = all(hit_matrix[i][perm[i]] for i in range(n_goals))
                if p_val > best_prod or (p_val == best_prod and h_val and not best_all_hit):
                    best_prod = p_val
                    best_all_hit = h_val
            prod = max(0.0, best_prod)
            all_hit = best_all_hit
        else:
            # Greedy one-to-one fallback for unusually large subgoal counts
            used_gt: set[int] = set()
            precs = []
            hits = []
            for i in range(n_goals):
                best_j = max(
                    (j for j in range(n_goals) if j not in used_gt),
                    key=lambda j: (matrix[i][j], hit_matrix[i][j]),
                )
                used_gt.add(best_j)
                precs.append(matrix[i][best_j])
                hits.append(hit_matrix[i][best_j])
            prod = float(math.prod(precs))
            all_hit = all(hits)

    strict = (prod == 1.0) and (unmapped_indices == 0)
    return FrameMatchResult(
        precision_product=prod,
        strict_match=strict,
        any_hit_all_subgoals=all_hit and (unmapped_indices == 0),
        ordered=ordered,
        unmapped_indices=unmapped_indices,
        mapped_pred=pred,
        gt_original=gt,
    )


def compute_goal_coverage_proxy(
    retrieved_original_indices: Sequence[int],
    gt_lists: Sequence[Sequence[int]],
) -> tuple[bool, float]:
    """Return `(all_subgoals_covered, fractional_subgoal_recall)` in original frame space."""
    if not gt_lists:
        return False, 0.0
    ret_set = set(int(i) for i in retrieved_original_indices)
    hits = [1.0 if any(int(g) in ret_set for g in sub) else 0.0 for sub in gt_lists]
    return all(h == 1.0 for h in hits), sum(hits) / len(hits)


# ---------------------------------------------------------------------------
# Touchstone Scorer Plugins (registered under `touchstone.scorers`)
# ---------------------------------------------------------------------------


class GoalCoverageProxyScorer:
    """Retrieval scorer: 1.0 iff every ground-truth subgoal has >=1 retrieved frame."""

    name = "fd-goal-coverage-proxy"
    component = "retrieval"

    def score(self, case: Case, trace: Trace) -> Score:
        gt_orig = map_gt_to_original(case)
        retrieved = _extract_retrieved_original_indices(trace)
        if not gt_orig:
            return _score(
                case, trace, self.name, case.expected, str(retrieved), False,
                "invalid ground-truth frame list (offline coverage proxy; not Habitat HL-SR)",
                component=self.component, value=0.0,
            )
        all_cov, sub_recall = compute_goal_coverage_proxy(retrieved, gt_orig)
        val = 1.0 if all_cov else 0.0
        details = (
            f"goal_coverage_proxy={val:.1f}, subgoal_recall={sub_recall:.3f} "
            f"over {len(retrieved)} retrieved frames (offline proxy; not Habitat HL-SR)"
        )
        return _score(
            case, trace, self.name, json.dumps(gt_orig), json.dumps(retrieved),
            all_cov, details, component=self.component, value=val, threshold=1.0,
        )


class SubgoalRecallProxyScorer:
    """Retrieval scorer: fraction of ground-truth subgoals with >=1 retrieved frame."""

    name = "fd-subgoal-recall-proxy"
    component = "retrieval"

    def score(self, case: Case, trace: Trace) -> Score:
        gt_orig = map_gt_to_original(case)
        retrieved = _extract_retrieved_original_indices(trace)
        if not gt_orig:
            return _score(
                case, trace, self.name, case.expected, str(retrieved), False,
                "invalid ground-truth frame list (offline recall proxy; not Habitat HL-SR)",
                component=self.component, value=0.0,
            )
        all_cov, sub_recall = compute_goal_coverage_proxy(retrieved, gt_orig)
        details = (
            f"subgoal_recall_proxy={sub_recall:.3f} over {len(gt_orig)} subgoal(s) "
            f"(offline proxy; not Habitat HL-SR)"
        )
        return _score(
            case, trace, self.name, json.dumps(gt_orig), json.dumps(retrieved),
            all_cov, details, component=self.component, value=sub_recall, threshold=1.0,
        )


class FrameMatchProxyScorer:
    """Generation scorer: strict offline frame-match proxy (precision=1.0 across all subgoals).

    Maps predictions back to original video frames, supports multiple valid frames
    per subgoal, and respects ordered vs. unordered multi-goal tasks.
    Explicitly labeled as an offline frame-match proxy (NOT Habitat HL-SR).
    """

    name = "fd-frame-match-proxy"
    component = "generation"

    def score(self, case: Case, trace: Trace) -> Score:
        gt_orig = map_gt_to_original(case)
        raw_pred = parse_frame_lists(trace.output or "")
        if not gt_orig:
            return _score(
                case, trace, self.name, case.expected, trace.output or "", False,
                "invalid ground-truth frame list (offline frame-match proxy; not Habitat HL-SR)",
                component=self.component, value=0.0, threshold=1.0,
            )
        if not raw_pred:
            return _score(
                case, trace, self.name, json.dumps(gt_orig), trace.output or "", False,
                "failed to parse predicted frame list (offline frame-match proxy; not Habitat HL-SR)",
                component=self.component, value=0.0, threshold=1.0,
            )
        mapped_pred, unmapped = map_frame_lists_to_original(raw_pred, trace)
        ordered = is_ordered_task(case)
        res = evaluate_frame_match_proxy(
            mapped_pred, gt_orig, ordered=ordered, unmapped_indices=unmapped
        )
        mode = "ordered" if ordered else "unordered"
        details = (
            f"strict_frame_match_proxy={int(res.strict_match)} "
            f"(precision_product={res.precision_product:.3f}, mode={mode}, "
            f"unmapped={unmapped}; offline frame-match proxy, not Habitat HL-SR)"
        )
        return _score(
            case, trace, self.name, json.dumps(gt_orig), json.dumps(mapped_pred),
            res.strict_match, details, component=self.component,
            value=1.0 if res.strict_match else 0.0, threshold=1.0,
        )


class RelaxedFrameProxyScorer:
    """Generation scorer: product of per-subgoal precisions (offline relaxed proxy)."""

    name = "fd-relaxed-proxy"
    component = "generation"

    def __init__(self, pass_threshold: float = 1.0):
        self.pass_threshold = pass_threshold

    def score(self, case: Case, trace: Trace) -> Score:
        gt_orig = map_gt_to_original(case)
        raw_pred = parse_frame_lists(trace.output or "")
        if not gt_orig or not raw_pred:
            return _score(
                case, trace, self.name, json.dumps(gt_orig), trace.output or "", False,
                "parse failure (offline relaxed frame-match proxy; not Habitat HL-SR)",
                component=self.component, value=0.0, threshold=self.pass_threshold,
            )
        mapped_pred, unmapped = map_frame_lists_to_original(raw_pred, trace)
        ordered = is_ordered_task(case)
        res = evaluate_frame_match_proxy(
            mapped_pred, gt_orig, ordered=ordered, unmapped_indices=unmapped
        )
        val = 0.0 if unmapped > 0 else res.precision_product
        passed = val >= self.pass_threshold
        mode = "ordered" if ordered else "unordered"
        details = (
            f"relaxed_frame_proxy={val:.3f} (mode={mode}, unmapped={unmapped}; "
            f"offline frame-match proxy, not Habitat HL-SR)"
        )
        return _score(
            case, trace, self.name, json.dumps(gt_orig), json.dumps(mapped_pred),
            passed, details, component=self.component, value=val,
            threshold=self.pass_threshold,
        )


# ---------------------------------------------------------------------------
# Trace Export & 32- vs. 96-Frame Paired Contingency Analysis (PASS 2 Check)
# ---------------------------------------------------------------------------


def build_findingdory_case(
    *,
    case_id: str,
    question: str,
    answer: str,
    ep_id: str,
    video: str,
    task_id: str,
    high_level_category: str,
    low_level_category: str,
    num_interactions: int,
    total_frames: int,
    ordered: bool | None = None,
    gt_index_map: list[int] | None = None,
) -> Case:
    """Create a Touchstone `Case` for a FindingDory query without altering contracts."""
    metadata: dict[str, Any] = {
        "ep_id": str(ep_id),
        "video": str(video),
        "task_id": str(task_id),
        "high_level_category": str(high_level_category),
        "low_level_category": str(low_level_category),
        "num_interactions": int(num_interactions),
        "total_frames": int(total_frames),
    }
    if ordered is not None:
        metadata["ordered"] = bool(ordered)
    if gt_index_map is not None:
        metadata["gt_index_map"] = [int(i) for i in gt_index_map]
    return Case(id=case_id, prompt=question, expected=answer, metadata=metadata)


def build_findingdory_trace(
    *,
    case_id: str,
    target_name: str,
    prompt: str,
    output: str | None,
    selected_original_indices: Sequence[int],
    frame_scores: Sequence[float] | None = None,
    visual_change_scores: Sequence[float] | None = None,
    total_frames: int | None = None,
    model_variant: str = "unknown",
    budget_frames: int | None = None,
    prediction_index_space: str = "original",
    retrieval_duration_ms: float = 0.0,
    generation_duration_ms: float = 0.0,
    input_tokens: int | None = None,
    peak_vram_mb: float | None = None,
    error: str | None = None,
) -> Trace:
    """Create a Touchstone `Trace` storing retrieved frames & VLM prediction."""
    orig_list = [int(i) for i in selected_original_indices]
    docs: list[RetrievedDocument] = []
    for pos, orig_idx in enumerate(orig_list):
        sim = float(frame_scores[pos]) if frame_scores is not None else None
        meta: dict[str, Any] = {
            "local_pos": pos,
            "original_frame_idx": orig_idx,
        }
        if visual_change_scores is not None:
            meta["visual_change_dt"] = float(visual_change_scores[pos])
        if total_frames is not None:
            meta["total_frames"] = int(total_frames)
        docs.append(
            RetrievedDocument(
                id=str(orig_idx),
                content=f"frame_{orig_idx}",
                score=sim,
                metadata=meta,
            )
        )

    final_state: dict[str, Any] = {
        "model_variant": model_variant,
        "budget_frames": int(budget_frames if budget_frames is not None else len(orig_list)),
        "prediction_index_space": prediction_index_space,
        "frame_index_map": orig_list,
    }
    if total_frames is not None:
        final_state["total_frames"] = int(total_frames)
    if input_tokens is not None:
        final_state["input_tokens"] = int(input_tokens)
    if peak_vram_mb is not None:
        final_state["peak_vram_mb"] = float(peak_vram_mb)

    return Trace(
        case_id=case_id,
        target=target_name,
        prompt=prompt,
        output=output,
        duration_ms=float(retrieval_duration_ms + generation_duration_ms),
        error=error,
        target_kind="rag",
        components=["retrieval", "generation"],
        retrieved_documents=docs,
        final_state=final_state,
        component_durations_ms={
            "retrieval": float(retrieval_duration_ms),
            "generation": float(generation_duration_ms),
        },
    )


def export_cases_jsonl(cases: Sequence[Case], path: Path) -> None:
    """Write Touchstone `Case` objects to JSONL compatible with `touchstone replay`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for case in cases:
            fh.write(json.dumps(case.model_dump(mode="json")) + "\n")


def export_traces_jsonl(traces: Sequence[Trace], dataset_label: str, path: Path) -> None:
    """Write Touchstone `Trace` objects to JSONL compatible with `touchstone replay`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    targets = list(dict.fromkeys(t.target for t in traces))
    run = Run(dataset=dataset_label, targets=targets, traces=list(traces), scores=[])
    write_jsonl(run, path)


@dataclass(frozen=True)
class BudgetComparison:
    """Paired 32- vs. 96-frame offline frame-match proxy contingency counts."""

    model_label: str
    target_32: str
    target_96: str
    scorer_name: str
    n_cases: int
    both_right: int
    only_32_right: int
    only_96_right: int
    both_wrong: int

    @property
    def acc_32_proxy(self) -> float:
        return (self.both_right + self.only_32_right) / self.n_cases if self.n_cases else 0.0

    @property
    def acc_96_proxy(self) -> float:
        return (self.both_right + self.only_96_right) / self.n_cases if self.n_cases else 0.0

    @property
    def net_96_gain(self) -> int:
        return self.only_96_right - self.only_32_right


def compare_budget_outcomes(
    scores_32: Sequence[Score],
    scores_96: Sequence[Score],
    *,
    model_label: str,
    scorer_name: str = "fd-frame-match-proxy",
) -> BudgetComparison:
    """Compare paired 32-frame and 96-frame outcomes on identical pilot case IDs.

    Raises ValueError if the two runs do not cover the exact same set of cases
    or if either contains multiple targets for the selected scorer.
    """
    map_32: dict[str, Score] = {}
    targets_32: set[str] = set()
    for s in scores_32:
        if s.scorer == scorer_name:
            if s.case_id in map_32:
                raise ValueError(f"duplicate 32-frame score for case {s.case_id!r}")
            map_32[s.case_id] = s
            targets_32.add(s.target)

    map_96: dict[str, Score] = {}
    targets_96: set[str] = set()
    for s in scores_96:
        if s.scorer == scorer_name:
            if s.case_id in map_96:
                raise ValueError(f"duplicate 96-frame score for case {s.case_id!r}")
            map_96[s.case_id] = s
            targets_96.add(s.target)

    if len(targets_32) != 1 or len(targets_96) != 1:
        raise ValueError(
            f"expected exactly one target per budget for scorer {scorer_name!r}, "
            f"got 32={sorted(targets_32)} and 96={sorted(targets_96)}"
        )

    if set(map_32) != set(map_96):
        missing_in_96 = sorted(set(map_32) - set(map_96))
        missing_in_32 = sorted(set(map_96) - set(map_32))
        raise ValueError(
            f"case ID mismatch between 32- and 96-frame runs: "
            f"only_in_32={missing_in_32[:5]}, missing_in_96={missing_in_96[:5]}"
        )

    both_right = 0
    only_32_right = 0
    only_96_right = 0
    both_wrong = 0
    for cid in sorted(map_32):
        ok32 = bool(map_32[cid].passed)
        ok96 = bool(map_96[cid].passed)
        if ok32 and ok96:
            both_right += 1
        elif ok32 and not ok96:
            only_32_right += 1
        elif not ok32 and ok96:
            only_96_right += 1
        else:
            both_wrong += 1

    return BudgetComparison(
        model_label=model_label,
        target_32=next(iter(targets_32)),
        target_96=next(iter(targets_96)),
        scorer_name=scorer_name,
        n_cases=len(map_32),
        both_right=both_right,
        only_32_right=only_32_right,
        only_96_right=only_96_right,
        both_wrong=both_wrong,
    )


def format_budget_comparison_markdown(comparisons: Sequence[BudgetComparison]) -> str:
    """Format paired 32- vs. 96-frame contingency tables (Base and SFT kept separate)."""
    lines = [
        "### Offline Frame-Match Proxy: 32-Frame vs. 96-Frame Contingency Table",
        "",
        "> **Note:** Offline frame-match proxy only — **not** Habitat simulator HL-SR.",
        "",
        "| Model | N | Both Right | Only 32 Right | Only 96 Right | Both Wrong | 32-Frame Proxy | 96-Frame Proxy | Net 96 Gain |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in comparisons:
        lines.append(
            f"| {c.model_label} | {c.n_cases} | {c.both_right} | {c.only_32_right} | "
            f"{c.only_96_right} | {c.both_wrong} | {c.acc_32_proxy:.1%} | "
            f"{c.acc_96_proxy:.1%} | {c.net_96_gain:+d} |"
        )
    return "\n".join(lines)
