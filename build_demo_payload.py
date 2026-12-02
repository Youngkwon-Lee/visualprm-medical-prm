#!/usr/bin/env python3
"""
Build a UI demo payload from a step-level VisualPRM-style JSONL file.

The frontend "Demo Mock" mode replays precomputed rollout results instead of
calling a live model. This script groups step-level rows (one row per
case x solution x step) back into the case/solution structure the UI expects,
so the demo data is always a projection of a real rollout file rather than
hand-written numbers.

Usage:
    python build_demo_payload.py \
        --input runpod_data/pathvqa_visualprm_style_vlm100_step_level.jsonl \
        --cases-file pathvqa_for_app.json \
        --max-cases 6 \
        --output demo/pathvqa_demo.json
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def group_rows(rows: list[dict]) -> "OrderedDict[str, dict]":
    cases: "OrderedDict[str, dict]" = OrderedDict()
    for row in rows:
        case_id = row.get("case_id") or row.get("id", "").split("::")[1]
        solution_index = int(row.get("solution_index", 1))
        step = row.get("current_step", {})
        step_index = int(step.get("step_index", len(cases.get(case_id, {}).get("solutions", [])) + 1))

        case = cases.setdefault(
            case_id,
            {
                "id": case_id,
                "dataset": row.get("dataset", ""),
                "case_type": row.get("case_type", ""),
                "modality": row.get("modality", ""),
                "question": row.get("question", ""),
                "options": row.get("options", []),
                "gold": row.get("gold_index"),
                "gold_letter": row.get("gold_letter"),
                "solutions": OrderedDict(),
            },
        )

        solution = case["solutions"].setdefault(
            solution_index,
            {
                "solution_index": solution_index,
                "final_answer_index": row.get("final_answer_index"),
                "final_answer_letter": row.get("final_answer_letter"),
                "final_answer_correct": bool(row.get("final_answer_correct")),
                "solution_expected_accuracy": row.get("solution_expected_accuracy"),
                "solution_label": row.get("solution_label"),
                "steps": [],
            },
        )

        solution["steps"].append(
            {
                "step_index": step_index,
                "title": step.get("title", "Step"),
                "text": step.get("text", ""),
                "expected_accuracy": row.get("expected_accuracy"),
                "label": row.get("label"),
                "rollout_success": row.get("rollout_success"),
                "rollout_total": row.get("rollout_total"),
            }
        )

    for case in cases.values():
        ordered = [case["solutions"][k] for k in sorted(case["solutions"])]
        for solution in ordered:
            solution["steps"].sort(key=lambda s: s["step_index"])
        case["solutions"] = ordered
    return cases


def to_payload(case: dict) -> dict:
    """Convert one grouped case into the shape app.js expects."""
    solutions = []
    for solution in case["solutions"]:
        solutions.append(
            {
                "final_answer_index": solution["final_answer_index"],
                "final_answer_letter": solution["final_answer_letter"],
                "final_answer_correct": solution["final_answer_correct"],
                "solution_expected_accuracy": solution["solution_expected_accuracy"],
                "solution_label": solution["solution_label"],
                "steps": [{"title": s["title"], "text": s["text"]} for s in solution["steps"]],
                "step_results": [
                    {
                        "step_index": s["step_index"],
                        "title": s["title"],
                        "text": s["text"],
                        "success": s["rollout_success"],
                        "total": s["rollout_total"],
                        "mc_score": s["expected_accuracy"],
                        "label": s["label"],
                    }
                    for s in solution["steps"]
                ],
            }
        )
    return {
        "id": case["id"],
        "dataset": case["dataset"],
        "case_type": case["case_type"],
        "modality": case["modality"],
        "question": case["question"],
        "options": case["options"],
        "gold": case["gold"],
        "gold_letter": case["gold_letter"],
        "solutions": solutions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UI demo payload from step-level JSONL.")
    parser.add_argument("--input", required=True, help="Step-level JSONL (one row per step)")
    parser.add_argument("--output", required=True, help="Output demo JSON path")
    parser.add_argument(
        "--cases-file",
        default="",
        help="Optional *_for_app.json case list used to keep the demo ids/case text aligned with the UI",
    )
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument(
        "--prefer-mixed",
        action="store_true",
        help="Prefer cases that contain both a correct and an incorrect solution",
    )
    args = parser.parse_args()

    grouped = group_rows(load_jsonl(Path(args.input)))

    known = None
    if args.cases_file:
        known = {row.get("id"): row for row in json.loads(Path(args.cases_file).read_text(encoding="utf-8"))}
        grouped = OrderedDict((k, v) for k, v in grouped.items() if k in known)

    cases = list(grouped.values())
    if args.prefer_mixed:
        mixed = [c for c in cases if len({s["final_answer_correct"] for s in c["solutions"]}) > 1]
        cases = mixed + [c for c in cases if c not in mixed]
    cases = cases[: args.max_cases]

    payload_cases = []
    for case in cases:
        payload = to_payload(case)
        if known:
            reference = known[case["id"]]
            # Keep the question text the UI already shows for this case id.
            if reference.get("question"):
                payload["question"] = reference["question"]
            if reference.get("options"):
                options = reference["options"]
                payload["options"] = json.loads(options) if isinstance(options, str) else options
        payload_cases.append(payload)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "source": Path(args.input).name,
                "note": "Projection of a real rollout file; MC scores are rollout_success / rollout_total.",
                "cases": payload_cases,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(payload_cases)} cases to {output}")


if __name__ == "__main__":
    main()
