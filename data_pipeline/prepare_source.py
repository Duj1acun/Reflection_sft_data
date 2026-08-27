from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Iterable

from R_grpo_sft.data_pipeline.common import iter_jsonl, stable_id, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize and select the Big-Math hard source pool.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-jsonl", default="", help="Offline input; bypasses Hugging Face datasets.")
    parser.add_argument("--dataset", default="SynthLabsAI/Big-Math-RL-Verified")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--hard-max-solve-rate",
        type=float,
        default=0.5,
        help="Keep llama8b_solve_rate <= this value. The REFLECT+ paper does not publish its threshold.",
    )
    parser.add_argument("--source-limit", type=int, default=30000)
    parser.add_argument("--order", choices=("hardest_first", "shuffle"), default="shuffle")
    parser.add_argument("--allow-missing-solve-rate", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def source_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    if args.input_jsonl:
        yield from iter_jsonl(args.input_jsonl)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install `datasets` or provide --input-jsonl.") from exc
    yield from load_dataset(args.dataset, split=args.split)


def normalize(row: dict[str, Any]) -> dict[str, Any] | None:
    problem = str(row.get("problem", "")).strip()
    answer = str(row.get("answer", "")).strip()
    if not problem or not answer:
        return None
    solve_rate_raw = row.get("llama8b_solve_rate", row.get("solve_rate"))
    try:
        solve_rate = float(solve_rate_raw)
    except (TypeError, ValueError):
        solve_rate = None
    return {
        "id": stable_id(problem, answer),
        "problem": problem,
        "answer": answer,
        "source": row.get("source", "unknown"),
        "domain": row.get("domain", []),
        "llama8b_solve_rate": solve_rate,
    }


def main() -> None:
    args = parse_args()
    deduplicated: dict[str, dict[str, Any]] = {}
    for raw in source_rows(args):
        row = normalize(dict(raw))
        if row is None:
            continue
        solve_rate = row["llama8b_solve_rate"]
        if solve_rate is None and not args.allow_missing_solve_rate:
            continue
        if solve_rate is not None and solve_rate > args.hard_max_solve_rate:
            continue
        deduplicated.setdefault(row["id"], row)

    rows = list(deduplicated.values())
    if args.order == "hardest_first":
        rows.sort(key=lambda item: (item["llama8b_solve_rate"] is None, item["llama8b_solve_rate"] or 0, item["id"]))
    else:
        random.Random(args.seed).shuffle(rows)
    if args.source_limit > 0:
        rows = rows[: args.source_limit]
    selection = {
        "dataset": args.dataset,
        "split": args.split,
        "hard_max_solve_rate": args.hard_max_solve_rate,
        "order": args.order,
        "seed": args.seed,
        "source_limit": args.source_limit,
        "allow_missing_solve_rate": args.allow_missing_solve_rate,
    }
    for row in rows:
        row["source_selection"] = selection
    count = write_jsonl(args.output, rows)
    print(f"[source] wrote {count} rows to {Path(args.output)}")


if __name__ == "__main__":
    main()
