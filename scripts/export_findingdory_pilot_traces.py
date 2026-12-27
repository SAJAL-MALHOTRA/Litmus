#!/usr/bin/env python3
"""PASS 2 Pilot Runner: Export 32- and 96-frame FindingDory traces into Touchstone format.

Runs BOTH Base (`Qwen/Qwen2.5-VL-3B-Instruct`) and FindingDory SFT
(`yali30/findingdory-qwen2.5-VL-3B-finetuned`) separately over the exact same
pilot queries at 32 frames and 96 frames, replays them with offline frame-match
proxy scorers (NOT Habitat HL-SR), and outputs the paired contingency counts:
  both_right | only_32_right | only_96_right | both_wrong

Usage (Google Colab L4 24GB recommended):
    python scripts/export_findingdory_pilot_traces.py \
        --out-dir outputs/pass2_pilot \
        --num-episodes 10 \
        --max-queries 40
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from touchstone.dataset import load_dataset as load_touchstone_cases
from touchstone.embodied import (
    FrameMatchProxyScorer,
    GoalCoverageProxyScorer,
    RelaxedFrameProxyScorer,
    SubgoalRecallProxyScorer,
    build_findingdory_case,
    build_findingdory_trace,
    compare_budget_outcomes,
    export_cases_jsonl,
    export_traces_jsonl,
    format_budget_comparison_markdown,
    parse_frame_lists,
)
from touchstone.runner import load_traces, replay

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SFT_MODEL_ID = "yali30/findingdory-qwen2.5-VL-3B-finetuned"

BASE_SYSTEM_PROMPT = (
    "You are an expert embodied question answering agent. "
    "You will be shown a sequence of frames collected by a robot navigating a house and interacting with objects. "
    "Each frame has its original frame index and time of day printed in the top-left corner. "
    "Find the frame indices that solve the user's task and respond ONLY with a Python list of lists of integers, "
    "e.g. [[12, 13]] for a single goal or [[12, 13], [45, 46]] for multiple goals in order."
)


def uniform_indices(total_frames: int, budget_k: int) -> list[int]:
    if total_frames <= budget_k:
        return list(range(total_frames))
    idx = np.linspace(0, total_frames - 1, num=budget_k, dtype=int)
    return sorted(set(int(i) for i in idx))


def select_pilot_rows(dataset, num_episodes: int, max_queries: int, seed: int = 42):
    """Select unique validation episodes covering temporal/multi-goal + control categories."""
    rng = random.Random(seed)
    target_keywords = [
        "conditional",
        "interaction order",
        "interaction-order",
        "ordered revisitation",
        "ordered-revisitation",
        "unordered revisitation",
        "unordered-revisitation",
        "object recall",
        "object-recall",
    ]
    ep_to_rows: dict[str, list[int]] = defaultdict(list)
    ep_to_cats: dict[str, set[str]] = defaultdict(set)

    for idx, row in enumerate(dataset):
        cat = str(row.get("low_level_category", "")).lower()
        if any(k in cat for k in target_keywords):
            ep_id = str(row["ep_id"])
            ep_to_rows[ep_id].append(idx)
            ep_to_cats[ep_id].add(cat)

    eps = list(ep_to_rows.keys())
    rng.shuffle(eps)
    eps.sort(key=lambda ep: (len(ep_to_cats[ep]), len(ep_to_rows[ep])), reverse=True)
    selected_eps = eps[:num_episodes]

    rows: list[int] = []
    for ep in selected_eps:
        rows.extend(ep_to_rows[ep])
    rows = sorted(rows)
    if max_queries > 0 and len(rows) > max_queries:
        # Stratified cap while keeping whole selected episodes balanced
        rng.shuffle(rows)
        rows = sorted(rows[:max_queries])
    return selected_eps, rows


def fetch_videos_selectively(dataset_repo: str, rel_paths: Sequence[str], video_dir: Path) -> dict[str, Path]:
    from remotezip import RemoteZip

    video_dir.mkdir(parents=True, exist_ok=True)
    unique_paths = sorted(set(rel_paths))
    missing = [p for p in unique_paths if not (video_dir / p).exists()]
    if missing:
        zip_url = f"https://huggingface.co/datasets/{dataset_repo}/resolve/main/videos.zip"
        print(f"Downloading {len(missing)} pilot video(s) via HTTP range requests from {dataset_repo}...")
        with RemoteZip(zip_url) as rz:
            names = set(rz.namelist())
            for rel in missing:
                key = rel if rel in names else rel.lstrip("./")
                if key not in names:
                    raise FileNotFoundError(f"{rel} not found in {dataset_repo}/videos.zip")
                dest = video_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with rz.open(key) as src, dest.open("wb") as dst:
                    dst.write(src.read())
                print(f"  [OK] {rel}")
    return {p: video_dir / p for p in unique_paths}


def decode_frames(video_path: Path, indices: Sequence[int] | None = None):
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    want = set(int(i) for i in indices) if indices is not None else None
    frames, got, idx = [], [], 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        if want is None or idx in want:
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            got.append(idx)
        idx += 1
    cap.release()
    return frames, got, idx


def run_model_for_budgets(
    *,
    model_id: str,
    model_variant: str,
    use_system_prompt: bool,
    cases,
    video_map: dict[str, Path],
    frame_counts: dict[str, int],
    budgets: tuple[int, int] = (32, 96),
) -> dict[int, list]:
    import torch
    from qwen_vl_utils import process_vision_info
    from tqdm.auto import tqdm
    from transformers import AutoModelForVision2Seq, AutoProcessor

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if cc_major >= 8 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    print(f"\nLoading {model_variant} ({model_id}) | dtype={dtype} | attn=sdpa ...")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    traces_by_budget: dict[int, list] = {b: [] for b in budgets}
    sys_msg = BASE_SYSTEM_PROMPT if use_system_prompt else ""

    for budget in budgets:
        target_name = f"{model_variant}-uniform-{budget}"
        for case in tqdm(cases, desc=target_name):
            rel_video = case.metadata["video"]
            total_f = frame_counts[rel_video]
            t_ret0 = time.perf_counter()
            selected_idx = uniform_indices(total_f, budget)
            frames, got_idx, _ = decode_frames(video_map[rel_video], indices=selected_idx)
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            messages = [
                {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames, "max_pixels": 360 * 420},
                        {"type": "text", "text": case.prompt},
                    ],
                },
            ]

            error_msg = None
            pred_text = None
            n_tokens = None
            peak_mb = None
            t_gen0 = time.perf_counter()
            try:
                text_prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                _, video_inputs = process_vision_info(messages)
                inputs = processor(text=[text_prompt], videos=video_inputs, return_tensors="pt").to(model.device)
                n_tokens = int(inputs["input_ids"].shape[1])

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    out_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
                if torch.cuda.is_available():
                    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

                gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
                pred_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            except Exception as exc:
                error_msg = str(exc)
            gen_ms = (time.perf_counter() - t_gen0) * 1000.0

            traces_by_budget[budget].append(
                build_findingdory_trace(
                    case_id=case.id,
                    target_name=target_name,
                    prompt=case.prompt,
                    output=pred_text,
                    selected_original_indices=got_idx,
                    total_frames=total_f,
                    model_variant=model_variant,
                    budget_frames=budget,
                    prediction_index_space="original",
                    retrieval_duration_ms=ret_ms,
                    generation_duration_ms=gen_ms,
                    input_tokens=n_tokens,
                    peak_vram_mb=peak_mb,
                    error=error_msg,
                )
            )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return traces_by_budget


def main() -> int:
    parser = argparse.ArgumentParser(description="PASS 2 FindingDory 32 vs 96 pilot trace exporter")
    parser.add_argument("--dataset", default="yali30/findingdory", help="HuggingFace dataset repo")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-dir", type=Path, default=Path("videos"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/pass2_pilot"))
    args = parser.parse_args()

    from datasets import load_dataset as load_hf_dataset

    hf_ds = load_hf_dataset(args.dataset, split=args.split)
    selected_eps, selected_rows = select_pilot_rows(
        hf_ds, num_episodes=args.num_episodes, max_queries=args.max_queries, seed=args.seed
    )
    pilot_ds = hf_ds.select(selected_rows)
    print(f"Selected {len(selected_eps)} episodes, {len(pilot_ds)} pilot queries.")

    video_map = fetch_videos_selectively(args.dataset, pilot_ds["video"], args.video_dir)
    frame_counts = {rel: decode_frames(path, indices=[0])[2] for rel, path in video_map.items()}

    cases = []
    for idx, row in enumerate(pilot_ds):
        gt = parse_frame_lists(row["answer"])
        total_f = frame_counts[row["video"]]
        max_gt = max((i for sub in gt for i in sub), default=-1)
        if not gt or max_gt >= total_f:
            print(f"[SKIP] Integrity mismatch on ep={row['ep_id']} max_gt={max_gt} total={total_f}")
            continue
        cases.append(
            build_findingdory_case(
                case_id=f"{row['ep_id']}__q{idx:04d}",
                question=row["question"],
                answer=row["answer"],
                ep_id=row["ep_id"],
                video=row["video"],
                task_id=row["task_id"],
                high_level_category=row["high_level_category"],
                low_level_category=row["low_level_category"],
                num_interactions=row["num_interactions"],
                total_frames=total_f,
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.out_dir / "pilot_cases.jsonl"
    export_cases_jsonl(cases, cases_path)
    print(f"Exported {len(cases)} Touchstone cases to {cases_path}")

    # Run Base and SFT strictly separately on the exact same cases
    base_traces = run_model_for_budgets(
        model_id=BASE_MODEL_ID,
        model_variant="base-qwen2.5-vl-3b",
        use_system_prompt=True,
        cases=cases,
        video_map=video_map,
        frame_counts=frame_counts,
    )
    sft_traces = run_model_for_budgets(
        model_id=SFT_MODEL_ID,
        model_variant="sft-qwen2.5-vl-3b",
        use_system_prompt=False,
        cases=cases,
        video_map=video_map,
        frame_counts=frame_counts,
    )

    paths = {
        "base_32": args.out_dir / "base_32_traces.jsonl",
        "base_96": args.out_dir / "base_96_traces.jsonl",
        "sft_32": args.out_dir / "sft_32_traces.jsonl",
        "sft_96": args.out_dir / "sft_96_traces.jsonl",
    }
    export_traces_jsonl(base_traces[32], str(cases_path), paths["base_32"])
    export_traces_jsonl(base_traces[96], str(cases_path), paths["base_96"])
    export_traces_jsonl(sft_traces[32], str(cases_path), paths["sft_32"])
    export_traces_jsonl(sft_traces[96], str(cases_path), paths["sft_96"])

    # Replay all 4 trace sets with Touchstone offline proxy scorers
    loaded_cases = load_touchstone_cases(cases_path)
    scorers = [
        GoalCoverageProxyScorer(),
        SubgoalRecallProxyScorer(),
        FrameMatchProxyScorer(),
        RelaxedFrameProxyScorer(),
    ]
    runs = {
        key: replay(loaded_cases, load_traces(path), scorers, str(cases_path))
        for key, path in paths.items()
    }

    comp_base = compare_budget_outcomes(
        runs["base_32"].scores,
        runs["base_96"].scores,
        model_label="Base Qwen2.5-VL-3B-Instruct",
        scorer_name="fd-frame-match-proxy",
    )
    comp_sft = compare_budget_outcomes(
        runs["sft_32"].scores,
        runs["sft_96"].scores,
        model_label="FindingDory SFT Qwen2.5-VL-3B",
        scorer_name="fd-frame-match-proxy",
    )

    summary_md = format_budget_comparison_markdown([comp_base, comp_sft])
    (args.out_dir / "pass2_32_vs_96_summary.md").write_text(summary_md + "\n", encoding="utf-8")
    (args.out_dir / "pass2_32_vs_96_summary.json").write_text(
        json.dumps([comp_base.__dict__, comp_sft.__dict__], indent=2),
        encoding="utf-8",
    )
    print("\n" + summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
