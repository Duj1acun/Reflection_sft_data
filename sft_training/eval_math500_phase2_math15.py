"""
Evaluate Qwen2.5-Math-1.5B Phase 2 checkpoints on MATH500.

MATH500 metrics:
  - accuracy
  - reflection_trigger_rate
  - reflection_correct_rate
  - direct_answer_correct_rate
  - avg_reflections

Compliance metrics:
  - compliance_complete_rate on 100 held-out reflection-trigger prompts
  - compliance_truncated_rate

The evaluator uses the same reflective loop as the existing vLLM evaluator:
when a complete <reflection>...</reflection> is generated, the previous bad
CoT is discarded and the next round context becomes header + reflection tag.

Default smoke test:
    CUDA_VISIBLE_DEVICES=0 python -u eval_math500_phase2_math15.py --test-n 5

Full scan after training:
    CUDA_VISIBLE_DEVICES=0 python -u eval_math500_phase2_math15.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "/ssd/data/wangruxin/Qwen2.5-Math-1.5B")
DATA_PATH = os.environ.get("MATH500_PATH", "/ssd/data/wangruxin/R_grpo_sft/data/math500_rgrpo_fixed.jsonl")
COMPLIANCE_DATA_PATH = os.environ.get(
    "COMPLIANCE_DATA_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reasoning_outputs.jsonl",
)
RGRPO_ROOT = os.environ.get("RGRPO_ROOT", "/ssd/data/wangruxin/Relf_grpo")
DEFAULT_OUTPUT_DIR = "logs/math500_phase2_math15_eval"
DEFAULT_NEW_ROOT = "outputs/phase2_math15_extend_from_ckpt1200"

DEFAULT_EXISTING_CANDIDATES = [
    ("phase2_ckpt1000", "outputs/phase2/checkpoint-1000"),
    ("phase2_ckpt1200", "outputs/phase2/checkpoint-1200"),
    ("phase2_ckpt1344", "outputs/phase2/checkpoint-1344"),
    ("phase2_final", "outputs/phase2/final"),
    ("phase2_v2_ckpt1200", "outputs/phase2_v2/checkpoint-1200"),
    ("phase2_v2_ckpt1400", "outputs/phase2_v2/checkpoint-1400"),
    ("phase2_v2_ckpt1516", "outputs/phase2_v2/checkpoint-1516"),
    ("phase2_v2_final", "outputs/phase2_v2/final"),
]

REFL_RE = re.compile(r"<reflection>[\s\S]+?</reflection>")
SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
    "Always present your final answer in \\boxed{}."
)


def import_reward_helpers():
    if RGRPO_ROOT not in sys.path:
        sys.path.insert(0, RGRPO_ROOT)
    from rgrpo.core_hybrid_grpo_v2 import compute_math_score, extract_answer

    return compute_math_score, extract_answer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint-root", default=DEFAULT_NEW_ROOT)
    parser.add_argument(
        "--checkpoints",
        default="",
        help="Comma-separated checkpoints. Each item can be path or tag=path. If set, default candidates are ignored.",
    )
    parser.add_argument("--no-existing", action="store_true", help="Do not include existing phase2/phase2_v2 candidates.")
    parser.add_argument("--test-n", type=int, default=0, help="Evaluate first N records only.")
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "1536")))
    parser.add_argument("--max-reflections", type=int, default=int(os.environ.get("MAX_REFLECTIONS", "3")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("EVAL_BATCH_SIZE", "128")))
    parser.add_argument("--compliance-data-path", default=COMPLIANCE_DATA_PATH)
    parser.add_argument("--compliance-n", type=int, default=int(os.environ.get("COMPLIANCE_N", "100")))
    parser.add_argument("--compliance-seed", type=int, default=int(os.environ.get("COMPLIANCE_SEED", "42")))
    parser.add_argument("--compliance-max-new-tokens", type=int, default=int(os.environ.get("COMPLIANCE_MAX_NEW_TOKENS", "300")))
    parser.add_argument("--compliance-batch-size", type=int, default=int(os.environ.get("COMPLIANCE_BATCH_SIZE", "128")))
    parser.add_argument(
        "--compliance-min",
        type=float,
        default=float(os.environ.get("COMPLIANCE_MIN", "0")),
        help="Minimum compliance_complete_rate required for best selection (0 = disable).",
    )
    parser.add_argument(
        "--w-acc", type=float, default=float(os.environ.get("SELECT_W_ACC", "1.0")),
        help="Weight on final accuracy in best-checkpoint selection.",
    )
    parser.add_argument(
        "--w-direct", type=float, default=float(os.environ.get("SELECT_W_DIRECT", "0.0")),
        help="Weight on direct_answer_correct_rate (>0 switches to weighted-sum selection).",
    )
    parser.add_argument(
        "--w-refl", type=float, default=float(os.environ.get("SELECT_W_REFL", "0.0")),
        help="Weight on reflection_correct_rate (>0 switches to weighted-sum selection).",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.35")))
    parser.add_argument("--max-model-len", type=int, default=int(os.environ.get("MAX_MODEL_LEN", "4096")))
    parser.add_argument("--max-cpu-loras", type=int, default=int(os.environ.get("MAX_CPU_LORAS", "64")))
    parser.add_argument("--list-checkpoints", action="store_true", help="Print resolved candidates and exit.")
    return parser.parse_args()


def checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.split("-")[-1])
    except Exception:
        return -1


def parse_checkpoint_arg(raw: str) -> list[tuple[str, str]]:
    candidates = []
    for item in [part.strip() for part in raw.split(",") if part.strip()]:
        if "=" in item:
            tag, path = item.split("=", 1)
            candidates.append((tag.strip(), path.strip()))
        else:
            path = Path(item)
            candidates.append((path.name.replace("-", "_"), item))
    return candidates


def collect_candidates(args) -> list[tuple[str, str]]:
    if args.checkpoints.strip():
        raw_candidates = parse_checkpoint_arg(args.checkpoints)
    else:
        raw_candidates = [] if args.no_existing else list(DEFAULT_EXISTING_CANDIDATES)
        root = Path(args.checkpoint_root)
        if root.exists():
            for ckpt in sorted(root.glob("checkpoint-*"), key=checkpoint_step):
                raw_candidates.append((f"{root.name}_{ckpt.name.replace('-', '_')}", str(ckpt)))
            final = root / "final"
            if final.exists():
                raw_candidates.append((f"{root.name}_final", str(final)))

    seen: set[str] = set()
    candidates: list[tuple[str, str]] = []
    for tag, path in raw_candidates:
        p = Path(path)
        if not p.exists():
            print(f"[skip] missing checkpoint: {tag} -> {path}")
            continue
        if not (p / "adapter_config.json").exists():
            print(f"[skip] not a LoRA adapter dir: {tag} -> {path}")
            continue
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        candidates.append((tag, str(p)))
    return candidates


def load_math500(path: str, test_n: int = 0) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            messages = rec.get("question")
            if not isinstance(messages, list):
                problem = rec.get("problem", rec.get("prompt", ""))
                messages = [{"role": "user", "content": problem}]
            reward_model = rec.get("reward_model") if isinstance(rec.get("reward_model"), dict) else {}
            answer = reward_model.get("ground_truth", rec.get("answer", rec.get("ground_truth", "")))
            records.append(
                {
                    "messages": messages,
                    "answer": answer,
                    "unique_id": rec.get("unique_id", rec.get("id", len(records))),
                    "subject": rec.get("subject", ""),
                    "level": rec.get("level", ""),
                    "data_source": rec.get("data_source", "math500"),
                }
            )
    if test_n > 0:
        records = records[:test_n]
    return records


def load_compliance_records(path: str, n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0:
        return []

    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("cut_point", "").strip():
                continue
            if not rec.get("reflection_text", "").strip():
                continue
            if not rec.get("reasoning", "").strip():
                continue
            records.append(rec)

    rng = random.Random(seed)
    rng.shuffle(records)
    eval_records = records[int(len(records) * 0.9) :]
    return rng.sample(eval_records, min(n, len(eval_records)))


def build_engine(args):
    from vllm import LLM

    kwargs = dict(
        model=args.base_model,
        enable_lora=True,
        max_lora_rank=int(os.environ.get("VLLM_MAX_LORA_RANK", "16")),  # bumped 8->16: our LoRA adapters are r=16; vLLM V1 strictly validates this
        max_cpu_loras=args.max_cpu_loras,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )
    num_blocks = os.environ.get("VLLM_NUM_GPU_BLOCKS_OVERRIDE", "")
    if num_blocks:
        kwargs["num_gpu_blocks_override"] = int(num_blocks)

    print("[vLLM] Loading engine...")
    engine = LLM(**kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    print("[vLLM] Engine ready.")
    return engine, tokenizer


def generate_batched(engine, prompts, params, lora_request, batch_size: int) -> list[str]:
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        batch_outputs = engine.generate(batch, params, lora_request=lora_request)
        outputs.extend([out.outputs[0].text for out in batch_outputs])
    return outputs


def evaluate_checkpoint(
    engine,
    tokenizer,
    records: list[dict[str, Any]],
    tag: str,
    ckpt_path: str,
    lora_id: int,
    args,
    compute_math_score,
    extract_answer,
):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        max_tokens=args.max_new_tokens,
    )
    lora_request = LoRARequest(tag, lora_id, ckpt_path)

    headers = [
        tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        for rec in records
    ]
    contexts = list(headers)
    active = list(range(len(records)))
    final_outputs = [""] * len(records)
    accumulated_outputs = [""] * len(records)
    num_reflections = [0] * len(records)
    truncated_reflections = [0] * len(records)
    rounds: list[list[dict[str, Any]]] = [[] for _ in records]

    for round_idx in range(args.max_reflections + 1):
        if not active:
            break
        prompts = [contexts[i] for i in active]
        outputs = generate_batched(engine, prompts, params, lora_request, args.batch_size)
        next_active: list[int] = []

        for local_idx, rec_idx in enumerate(active):
            output = outputs[local_idx]
            refl_match = REFL_RE.search(output)
            has_complete = refl_match is not None
            has_truncated = ("<reflection>" in output) and not has_complete
            if has_truncated:
                truncated_reflections[rec_idx] += 1

            rounds[rec_idx].append(
                {
                    "round": round_idx,
                    "context_type": "initial" if round_idx == 0 else "post_reflection",
                    "has_reflection": has_complete,
                    "has_truncated_reflection": has_truncated,
                    "output": output,
                    "accumulated_output_before": accumulated_outputs[rec_idx],
                }
            )

            if has_complete and num_reflections[rec_idx] < args.max_reflections:
                # Match Relf_grpo's validation rollout: keep the current stage only
                # through the complete reflection tag, then generate continuation
                # from the original header plus that reflection tag.
                accumulated_outputs[rec_idx] += output[: refl_match.end()]
                reflection_tag = refl_match.group(0).rstrip() + "\n"
                num_reflections[rec_idx] += 1
                contexts[rec_idx] = headers[rec_idx] + reflection_tag
                next_active.append(rec_idx)
            else:
                accumulated_outputs[rec_idx] += output
                final_outputs[rec_idx] = accumulated_outputs[rec_idx]

        active = next_active
        print(
            f"  [{tag}] round {round_idx} done | remaining={len(active)} "
            f"| total_continuations={sum(num_reflections)}",
            flush=True,
        )

    results = []
    for idx, rec in enumerate(records):
        score = float(compute_math_score(solution_str=final_outputs[idx], ground_truth=rec["answer"]))
        correct = score > 0.5
        n_reflections = len(REFL_RE.findall(final_outputs[idx]))
        results.append(
            {
                "checkpoint_tag": tag,
                "checkpoint_path": ckpt_path,
                "unique_id": rec["unique_id"],
                "subject": rec["subject"],
                "level": rec["level"],
                "ground_truth": rec["answer"],
                "predicted": extract_answer(final_outputs[idx]),
                "correct": correct,
                "score": score,
                "num_reflections": n_reflections,
                "num_continuations": num_reflections[idx],
                "num_truncated_reflections": truncated_reflections[idx],
                "final_output": final_outputs[idx],
                "rounds": rounds[idx],
            }
        )
    return results


def evaluate_compliance(
    engine,
    tokenizer,
    records: list[dict[str, Any]],
    tag: str,
    ckpt_path: str,
    lora_id: int,
    args,
) -> list[dict[str, Any]]:
    if not records:
        return []

    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        max_tokens=args.compliance_max_new_tokens,
    )
    lora_request = LoRARequest(tag, lora_id, ckpt_path)

    prompts = []
    for rec in records:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["problem"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt + rec["cut_point"].rstrip() + "\n")

    outputs = generate_batched(
        engine,
        prompts,
        params,
        lora_request,
        args.compliance_batch_size,
    )

    results = []
    for rec, output in zip(records, outputs):
        complete = REFL_RE.search(output) is not None
        truncated = ("<reflection>" in output) and not complete
        results.append(
            {
                "checkpoint_tag": tag,
                "checkpoint_path": ckpt_path,
                "index": rec.get("index"),
                "ground_truth": rec.get("ground_truth", ""),
                "complete_reflection": complete,
                "truncated_reflection": truncated,
                "triggered_reflection": complete or truncated,
                "generated": output,
            }
        )
    return results


def summarize_compliance(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)

    def safe_rate(num: int, den: int) -> float:
        return float(num / den) if den else 0.0

    complete = sum(1 for r in results if r["complete_reflection"])
    truncated = sum(1 for r in results if r["truncated_reflection"])
    triggered = sum(1 for r in results if r["triggered_reflection"])
    return {
        "compliance_n": n,
        "compliance_complete": complete,
        "compliance_complete_rate": safe_rate(complete, n),
        "compliance_truncated": truncated,
        "compliance_truncated_rate": safe_rate(truncated, n),
        "compliance_triggered": triggered,
        "compliance_trigger_rate": safe_rate(triggered, n),
    }


def summarize(tag: str, ckpt_path: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    correct = sum(1 for r in results if r["correct"])
    refl = [r for r in results if r["num_reflections"] > 0]
    direct = [r for r in results if r["num_reflections"] == 0]
    truncated = [r for r in results if r["num_truncated_reflections"] > 0]

    def safe_rate(num: int, den: int) -> float:
        return float(num / den) if den else 0.0

    row = {
        "checkpoint_tag": tag,
        "checkpoint_path": ckpt_path,
        "n": n,
        "n_correct": correct,
        "accuracy": safe_rate(correct, n),
        "n_reflection": len(refl),
        "reflection_trigger_rate": safe_rate(len(refl), n),
        "reflection_correct": sum(1 for r in refl if r["correct"]),
        "reflection_correct_rate": safe_rate(sum(1 for r in refl if r["correct"]), len(refl)),
        "n_direct": len(direct),
        "direct_answer_correct": sum(1 for r in direct if r["correct"]),
        "direct_answer_correct_rate": safe_rate(sum(1 for r in direct if r["correct"]), len(direct)),
        "avg_reflections": safe_rate(sum(r["num_reflections"] for r in results), n),
        "n_truncated_reflection": len(truncated),
        "truncated_reflection_rate": safe_rate(len(truncated), n),
    }
    return row


def select_score(r: dict[str, Any], w_acc: float, w_direct: float, w_refl: float) -> float:
    """Joint score: final accuracy + direct-answer accuracy + reflection accuracy."""
    return (
        w_acc * r["accuracy"]
        + w_direct * r["direct_answer_correct_rate"]
        + w_refl * r["reflection_correct_rate"]
    )


def best_row(
    rows: list[dict[str, Any]],
    w_acc: float = 1.0,
    w_direct: float = 0.0,
    w_refl: float = 0.0,
) -> dict[str, Any]:
    if w_direct == 0.0 and w_refl == 0.0:
        # backward-compatible: accuracy-primary lexicographic order
        return max(
            rows,
            key=lambda r: (
                r["accuracy"],
                r["reflection_correct_rate"],
                r["direct_answer_correct_rate"],
                -r["reflection_trigger_rate"],
            ),
        )
    # weighted-sum: jointly weigh direct acc + reflection acc + final acc
    return max(
        rows,
        key=lambda r: (
            select_score(r, w_acc, w_direct, w_refl),
            r["accuracy"],
            -r["reflection_trigger_rate"],
        ),
    )

def select_best(
    rows: list[dict[str, Any]],
    compliance_min: float,
    w_acc: float = 1.0,
    w_direct: float = 0.0,
    w_refl: float = 0.0,
) -> dict[str, Any]:
    pool = rows
    if compliance_min > 0:
        eligible = [r for r in rows if r.get("compliance_complete_rate", 0.0) >= compliance_min]
        if eligible:
            pool = eligible
        else:
            print(
                f"[WARN] No checkpoints meet compliance_complete_rate >= {compliance_min:.2%}; "
                "falling back to all candidates."
            )
    return best_row(pool, w_acc, w_direct, w_refl)


def write_outputs(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    compliance_min: float,
    w_acc: float = 1.0,
    w_direct: float = 0.0,
    w_refl: float = 0.0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if not summaries:
        return
    fields = list(summaries[0].keys())
    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    json_path = out_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    best = select_best(summaries, compliance_min, w_acc, w_direct, w_refl)
    with open(out_dir / "best_checkpoint.json", "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)

    weighted = (w_direct != 0.0 or w_refl != 0.0)
    if weighted:
        print(f"\n[Select] weighted-sum score = "
              f"{w_acc}*accuracy + {w_direct}*direct_acc + {w_refl}*refl_acc")
    print("\n=== Summary ===")
    for row in summaries:
        mark = " <- best" if row["checkpoint_tag"] == best["checkpoint_tag"] else ""
        extra = (f" score={select_score(row, w_acc, w_direct, w_refl):.4f}"
                 if weighted else "")
        print(
            f"{row['checkpoint_tag']:<42} acc={row['accuracy']:.2%} "
            f"refl_rate={row['reflection_trigger_rate']:.2%} "
            f"refl_acc={row['reflection_correct_rate']:.2%} "
            f"direct_acc={row['direct_answer_correct_rate']:.2%} "
            f"comp={row.get('compliance_complete_rate', 0.0):.2%}{extra}{mark}"
        )
    print(f"\n[Summary] {csv_path}")
    print(f"[Best]    {out_dir / 'best_checkpoint.json'}")


def main():
    args = parse_args()
    candidates = collect_candidates(args)
    if args.list_checkpoints:
        for tag, path in candidates:
            print(f"{tag}\t{path}")
        return
    if not candidates:
        raise RuntimeError("No checkpoints found to evaluate.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Data] {args.data_path}")
    records = load_math500(args.data_path, args.test_n)
    print(f"[Data] loaded {len(records)} records")
    compliance_records = load_compliance_records(
        args.compliance_data_path,
        args.compliance_n,
        args.compliance_seed,
    )
    print(
        f"[Compliance] loaded {len(compliance_records)} records "
        f"from {args.compliance_data_path}"
    )
    print(f"[Model] base={args.base_model}")
    print(f"[Candidates] {len(candidates)}")
    for tag, path in candidates:
        print(f"  - {tag}: {path}")

    compute_math_score, extract_answer = import_reward_helpers()
    engine, tokenizer = build_engine(args)

    summaries = []
    for lora_id, (tag, ckpt_path) in enumerate(candidates, start=1):
        print("=" * 80)
        print(f"[Eval] {tag}: {ckpt_path}")
        results = evaluate_checkpoint(
            engine,
            tokenizer,
            records,
            tag,
            ckpt_path,
            lora_id,
            args,
            compute_math_score,
            extract_answer,
        )
        result_path = out_dir / f"results_{tag}.jsonl"
        with open(result_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = summarize(tag, ckpt_path, results)
        if compliance_records:
            print(
                f"[Compliance] {tag}: generating {len(compliance_records)} prompts "
                f"with vLLM batch_size={args.compliance_batch_size}"
            )
            compliance_results = evaluate_compliance(
                engine,
                tokenizer,
                compliance_records,
                tag,
                ckpt_path,
                lora_id,
                args,
            )
            compliance_path = out_dir / f"compliance_{tag}.jsonl"
            with open(compliance_path, "w", encoding="utf-8") as f:
                for row in compliance_results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary.update(summarize_compliance(compliance_results))
        else:
            summary.update(summarize_compliance([]))
        summaries.append(summary)
        write_outputs(out_dir, summaries, args.compliance_min,
                      args.w_acc, args.w_direct, args.w_refl)


if __name__ == "__main__":
    main()
