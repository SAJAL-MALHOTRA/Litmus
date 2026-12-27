"""Unit tests for FindingDory offline frame-match proxy scorers and 32 vs 96 trace analysis."""

from touchstone.embodied import (
    FrameMatchProxyScorer,
    GoalCoverageProxyScorer,
    RelaxedFrameProxyScorer,
    SubgoalRecallProxyScorer,
    build_findingdory_case,
    build_findingdory_trace,
    compare_budget_outcomes,
    evaluate_frame_match_proxy,
    export_cases_jsonl,
    export_traces_jsonl,
    format_budget_comparison_markdown,
    map_frame_lists_to_original,
    parse_frame_lists,
)
from touchstone.dataset import load_dataset
from touchstone.runner import load_traces, replay


def _sample_case(
    *,
    case_id: str = "ep1_q0",
    answer: str = "[[40, 41, 42]]",
    low_level_category: str = "Object Recall",
    ordered: bool | None = None,
):
    return build_findingdory_case(
        case_id=case_id,
        question="Navigate to the mug.",
        answer=answer,
        ep_id="ep1",
        video="videos/val/ep_1.mp4",
        task_id="task_0",
        high_level_category="Single-Goal Spatial Tasks",
        low_level_category=low_level_category,
        num_interactions=3,
        total_frames=500,
        ordered=ordered,
    )


def test_parse_frame_lists_variants():
    assert parse_frame_lists("[[12, 13, 14]]") == [[12, 13, 14]]
    assert parse_frame_lists("[[10], [20, 21]]") == [[10], [20, 21]]
    assert parse_frame_lists("Frames: [[7, 8]]") == [[7, 8]]
    assert parse_frame_lists("[5, 6]") == [[5, 6]]
    assert parse_frame_lists("no list") == []


def test_map_local_predicted_indices_back_to_original_frames():
    # Retrieved 4 non-uniform frames from a 500-frame original video
    selected_orig = [15, 41, 210, 389]
    trace = build_findingdory_trace(
        case_id="ep1_q0",
        target_name="base-32",
        prompt="Navigate to the mug.",
        output="[[1], [3]]",  # local positions 1 -> 41, 3 -> 389
        selected_original_indices=selected_orig,
        prediction_index_space="local",
        model_variant="base",
        budget_frames=32,
    )
    mapped, unmapped = map_frame_lists_to_original([[1], [3]], trace)
    assert mapped == [[41], [389]]
    assert unmapped == 0

    # Out-of-range local index must be flagged as unmapped (sentinel -1)
    mapped_oob, unmapped_oob = map_frame_lists_to_original([[1, 99]], trace)
    assert mapped_oob == [[41, -1]]
    assert unmapped_oob == 1


def test_local_index_remapping_scores_against_original_ground_truth():
    case = _sample_case(answer="[[40, 41, 42], [388, 389]]", low_level_category="Ordered Revisitation")
    selected_orig = [15, 41, 210, 389]
    trace = build_findingdory_trace(
        case_id=case.id,
        target_name="base-32",
        prompt=case.prompt,
        output="[[1], [3]]",
        selected_original_indices=selected_orig,
        prediction_index_space="local",
    )
    score = FrameMatchProxyScorer().score(case, trace)
    assert score.passed
    assert score.value == 1.0
    assert score.actual == "[[41], [389]]"
    assert "not Habitat HL-SR" in score.details


def test_multiple_valid_frames_and_ordered_vs_unordered_multigoal():
    gt = [[10, 11, 12], [50, 51, 52]]

    # Reversed prediction fails under ordered=True, passes under ordered=False
    pred_reversed = [[51], [10, 12]]
    res_ord = evaluate_frame_match_proxy(pred_reversed, gt, ordered=True)
    res_unord = evaluate_frame_match_proxy(pred_reversed, gt, ordered=False)
    assert not res_ord.strict_match
    assert res_ord.precision_product == 0.0
    assert res_unord.strict_match
    assert res_unord.precision_product == 1.0

    # Unordered matching must be one-to-one: predicting the SAME subgoal twice must fail!
    pred_duplicate = [[10], [11]]
    res_dup = evaluate_frame_match_proxy(pred_duplicate, gt, ordered=False)
    assert not res_dup.strict_match
    assert res_dup.precision_product == 0.0

    # Partial precision across multiple valid frames
    pred_partial = [[10, 99], [52]]
    res_partial = evaluate_frame_match_proxy(pred_partial, gt, ordered=True)
    assert not res_partial.strict_match
    assert res_partial.precision_product == 0.5
    assert res_partial.any_hit_all_subgoals


def test_category_infers_unordered_vs_ordered_and_labels_proxies():
    case_unordered = _sample_case(
        answer="[[10, 11], [50, 51]]",
        low_level_category="Unordered Revisitation",
    )
    case_ordered = _sample_case(
        answer="[[10, 11], [50, 51]]",
        low_level_category="Ordered Revisitation",
    )
    trace = build_findingdory_trace(
        case_id=case_unordered.id,
        target_name="sft-32",
        prompt=case_unordered.prompt,
        output="[[50], [11]]",
        selected_original_indices=[11, 25, 50],
        prediction_index_space="original",
    )

    s_unord = FrameMatchProxyScorer().score(case_unordered, trace)
    s_ord = FrameMatchProxyScorer().score(case_ordered, trace)
    assert s_unord.passed
    assert not s_ord.passed

    for scorer in (
        GoalCoverageProxyScorer(),
        SubgoalRecallProxyScorer(),
        FrameMatchProxyScorer(),
        RelaxedFrameProxyScorer(),
    ):
        assert scorer.name.endswith("-proxy")
        out = scorer.score(case_unordered, trace)
        assert "not Habitat HL-SR" in out.details


def test_replay_export_and_32_vs_96_contingency_counts(tmp_path):
    cases = [
        _sample_case(case_id="q1", answer="[[10, 11]]"),  # both right
        _sample_case(case_id="q2", answer="[[20, 21]]"),  # only 32 right
        _sample_case(case_id="q3", answer="[[30, 31]]"),  # only 96 right
        _sample_case(case_id="q4", answer="[[40, 41]]"),  # both wrong
    ]

    traces_32 = [
        build_findingdory_trace(case_id="q1", target_name="sft-32", prompt="p", output="[[10]]", selected_original_indices=[10, 20], model_variant="sft", budget_frames=32),
        build_findingdory_trace(case_id="q2", target_name="sft-32", prompt="p", output="[[21]]", selected_original_indices=[21, 30], model_variant="sft", budget_frames=32),
        build_findingdory_trace(case_id="q3", target_name="sft-32", prompt="p", output="[[99]]", selected_original_indices=[1, 2], model_variant="sft", budget_frames=32),
        build_findingdory_trace(case_id="q4", target_name="sft-32", prompt="p", output="[[99]]", selected_original_indices=[1, 2], model_variant="sft", budget_frames=32),
    ]
    traces_96 = [
        build_findingdory_trace(case_id="q1", target_name="sft-96", prompt="p", output="[[11]]", selected_original_indices=[11, 20], model_variant="sft", budget_frames=96),
        build_findingdory_trace(case_id="q2", target_name="sft-96", prompt="p", output="[[99]]", selected_original_indices=[20, 30], model_variant="sft", budget_frames=96),
        build_findingdory_trace(case_id="q3", target_name="sft-96", prompt="p", output="[[30]]", selected_original_indices=[30, 40], model_variant="sft", budget_frames=96),
        build_findingdory_trace(case_id="q4", target_name="sft-96", prompt="p", output="[[99]]", selected_original_indices=[40, 50], model_variant="sft", budget_frames=96),
    ]

    cases_path = tmp_path / "pilot_cases.jsonl"
    t32_path = tmp_path / "sft_32_traces.jsonl"
    t96_path = tmp_path / "sft_96_traces.jsonl"
    export_cases_jsonl(cases, cases_path)
    export_traces_jsonl(traces_32, "pilot_cases.jsonl", t32_path)
    export_traces_jsonl(traces_96, "pilot_cases.jsonl", t96_path)

    loaded_cases = load_dataset(cases_path)
    scorers = [GoalCoverageProxyScorer(), FrameMatchProxyScorer(), RelaxedFrameProxyScorer()]
    run_32 = replay(loaded_cases, load_traces(t32_path), scorers, str(cases_path))
    run_96 = replay(loaded_cases, load_traces(t96_path), scorers, str(cases_path))

    comp = compare_budget_outcomes(run_32.scores, run_96.scores, model_label="Qwen2.5-VL-3B SFT")
    assert comp.n_cases == 4
    assert comp.both_right == 1
    assert comp.only_32_right == 1
    assert comp.only_96_right == 1
    assert comp.both_wrong == 1
    assert comp.net_96_gain == 0

    md = format_budget_comparison_markdown([comp])
    assert "not** Habitat simulator HL-SR" in md
    assert "| Qwen2.5-VL-3B SFT | 4 | 1 | 1 | 1 | 1 |" in md
