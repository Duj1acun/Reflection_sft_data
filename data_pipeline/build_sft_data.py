from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from R_grpo_sft.data_pipeline.common import file_sha256, iter_jsonl, load_latest_by_id, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the two JSONL files consumed by Phase 1 and Phase 2 SFT.")
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reflective-target", type=int, default=7632)
    parser.add_argument("--perfect-target", type=int, default=2057)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-quotas", action="store_true")
    return parser.parse_args()


def deterministic_key(row_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()


def main() -> None:
    args = parse_args()
    rollouts = load_latest_by_id(args.rollouts)
    teacher = load_latest_by_id(args.teacher)

    reflective = []
    reflective_ids = set()
    for row_id, transformed in teacher.items():
        if transformed.get("status") != "accepted":
            continue
        reflective_ids.add(row_id)
        reflective.append(
            {
                "id": row_id,
                "problem": transformed["problem"],
                "cut_point": transformed["cut_point"],
                "reflection_text": transformed["reflection_text"],
                "reasoning": transformed["reasoning"],
                "answer": transformed["answer"],
                "verified_states": transformed["verified_states"],
                "error_reason": transformed["error_reason"],
                "new_direction": transformed["new_direction"],
                "student_trajectory": transformed["student_trajectory"],
                "student_model": transformed.get("student_model", ""),
                "teacher_model": transformed.get("teacher_model", ""),
                "source": transformed.get("source", "unknown"),
                "domain": transformed.get("domain", []),
            }
        )

    perfect = []
    for row_id, rollout in rollouts.items():
        if row_id in reflective_ids or not rollout.get("is_perfect_candidate", rollout.get("is_correct")):
            continue
        perfect.append(
            {
                "id": row_id,
                "problem": rollout["problem"],
                "full_reasoning": rollout["trajectory"],
                "answer": rollout["answer"],
                "student_model": rollout.get("student_model", ""),
                "source": rollout.get("source", "unknown"),
                "domain": rollout.get("domain", []),
            }
        )

    reflective.sort(key=lambda row: deterministic_key(row["id"], args.seed))
    perfect.sort(key=lambda row: deterministic_key(row["id"], args.seed))
    reflective = reflective[: args.reflective_target]
    perfect = perfect[: args.perfect_target]

    if args.strict_quotas and len(reflective) < args.reflective_target:
        raise SystemExit(f"Only {len(reflective)} accepted reflective rows; target is {args.reflective_target}.")
    if args.strict_quotas and len(perfect) < args.perfect_target:
        raise SystemExit(f"Only {len(perfect)} perfect rows; target is {args.perfect_target}.")

    output_dir = Path(args.output_dir)
    reflection_path = output_dir / "reasoning_outputs.jsonl"
    perfect_path = output_dir / "reflection_data_prepared_perfect.jsonl"
    write_jsonl(reflection_path, reflective)
    write_jsonl(perfect_path, perfect)
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "reflective_count": len(reflective),
        "perfect_count": len(perfect),
        "reflective_target": args.reflective_target,
        "perfect_target": args.perfect_target,
        "provenance": {
            "source_selection": next(
                (row.get("source_selection", {}) for row in rollouts.values() if row.get("source_selection")),
                {},
            ),
            "student_models": sorted({str(row.get("student_model", "")) for row in rollouts.values()} - {""}),
            "teacher_models": sorted({str(row.get("teacher_model", "")) for row in teacher.values()} - {""}),
        },
        "inputs": {
            "rollouts": {"path": str(Path(args.rollouts).resolve()), "sha256": file_sha256(args.rollouts)},
            "teacher": {"path": str(Path(args.teacher).resolve()), "sha256": file_sha256(args.teacher)},
        },
        "outputs": {
            "reflection": {"path": str(reflection_path.resolve()), "sha256": file_sha256(reflection_path)},
            "perfect": {"path": str(perfect_path.resolve()), "sha256": file_sha256(perfect_path)},
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build] reflective={len(reflective)} perfect={len(perfect)} -> {output_dir}")


if __name__ == "__main__":
    main()
