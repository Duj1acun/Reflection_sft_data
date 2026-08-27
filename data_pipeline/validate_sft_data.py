from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from R_grpo_sft.data_pipeline.common import REFLECTION_RE, iter_jsonl, problem_id, score_math


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate REFLECT+ Phase 1/2 cold-start JSONL files.")
    parser.add_argument("--reflection", required=True)
    parser.add_argument("--perfect", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--heldout-jsonl", action="append", default=[])
    parser.add_argument("--expected-reflective", type=int, default=0)
    parser.add_argument("--expected-perfect", type=int, default=0)
    parser.add_argument("--skip-math-verifier", action="store_true")
    return parser.parse_args()


def heldout_ids(paths: list[str]) -> set[str]:
    values = set()
    for path in paths:
        for row in iter_jsonl(path):
            problem = str(row.get("problem", row.get("question", ""))).strip()
            if problem:
                values.add(problem_id(problem))
    return values


def main() -> None:
    args = parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    counters = Counter()
    seen_ids = set()
    heldout = heldout_ids(args.heldout_jsonl)

    reflection_rows = list(iter_jsonl(args.reflection))
    perfect_rows = list(iter_jsonl(args.perfect))
    for index, row in enumerate(reflection_rows, 1):
        prefix = f"reflection:{index}"
        row_id = str(row.get("id", ""))
        for field in ("problem", "cut_point", "reflection_text", "reasoning", "answer"):
            if not str(row.get(field, "")).strip():
                errors.append(f"{prefix}: missing {field}")
        if row_id in seen_ids:
            errors.append(f"{prefix}: duplicate id {row_id}")
        seen_ids.add(row_id)
        if problem_id(str(row.get("problem", ""))) in heldout:
            errors.append(f"{prefix}: held-out leakage {row_id}")
        trajectory = str(row.get("student_trajectory", ""))
        cut_point = str(row.get("cut_point", ""))
        if trajectory and not trajectory.startswith(cut_point):
            errors.append(f"{prefix}: cut_point is not a student trajectory prefix")
        reflection = str(row.get("reflection_text", ""))
        if not REFLECTION_RE.fullmatch(reflection.strip()):
            errors.append(f"{prefix}: malformed fixed reflection template")
        reasoning = str(row.get("reasoning", ""))
        if "<reflection" in reasoning.lower():
            errors.append(f"{prefix}: corrected continuation contains reflection markup")
        if not args.skip_math_verifier and reasoning and row.get("answer"):
            if score_math(reasoning, str(row["answer"])) <= 0.5:
                errors.append(f"{prefix}: corrected continuation fails verifier")
        counters["reflective"] += 1

    for index, row in enumerate(perfect_rows, 1):
        prefix = f"perfect:{index}"
        row_id = str(row.get("id", ""))
        for field in ("problem", "full_reasoning", "answer"):
            if not str(row.get(field, "")).strip():
                errors.append(f"{prefix}: missing {field}")
        if row_id in seen_ids:
            errors.append(f"{prefix}: duplicate/cross-type id {row_id}")
        seen_ids.add(row_id)
        if problem_id(str(row.get("problem", ""))) in heldout:
            errors.append(f"{prefix}: held-out leakage {row_id}")
        solution = str(row.get("full_reasoning", ""))
        if "<reflection" in solution.lower():
            errors.append(f"{prefix}: perfect solution contains reflection markup")
        if not args.skip_math_verifier and solution and row.get("answer"):
            if score_math(solution, str(row["answer"])) <= 0.5:
                errors.append(f"{prefix}: perfect solution fails verifier")
        counters["perfect"] += 1

    if args.expected_reflective and counters["reflective"] != args.expected_reflective:
        errors.append(f"reflective count {counters['reflective']} != expected {args.expected_reflective}")
    if args.expected_perfect and counters["perfect"] != args.expected_perfect:
        errors.append(f"perfect count {counters['perfect']} != expected {args.expected_perfect}")
    if counters["reflective"] and counters["perfect"]:
        ratio = counters["reflective"] / (counters["reflective"] + counters["perfect"])
        if not 0.70 <= ratio <= 0.90:
            warnings.append(f"reflective fraction {ratio:.3f} is outside the expected cold-start range")

    report = {
        "valid": not errors,
        "counts": dict(counters),
        "heldout_problem_count": len(heldout),
        "errors": errors,
        "warnings": warnings,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
