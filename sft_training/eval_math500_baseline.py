"""
Plain (non-reflection) math500 baseline eval for a HF model via vLLM.

Mirrors the prompt + judging used by the baseline GRPO val (math500_grpo_fixed.jsonl
+ compute_math_score) so the resulting accuracy is directly comparable to
baseline-grpo-qwen2.5-3b-instruct's 66.8% val_before_train number.

Single-turn, greedy (temp=0), no LoRA, no reflection scaffolding. Just CoT to
\\boxed{} answer.

Run:
    BASE_MODEL=/ssd/data/wangruxin/hf_cache/Qwen2.5-1.5B-Instruct \
    python -u eval_math500_baseline.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


BASE_MODEL = os.environ.get(
    "BASE_MODEL",
    "/ssd/data/wangruxin/hf_cache/Qwen2.5-1.5B-Instruct",
)
DATA_PATH = os.environ.get(
    "DATA_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/data/math500_grpo_fixed.jsonl",
)
RGRPO_ROOT = os.environ.get("RGRPO_ROOT", "/ssd/data/wangruxin/Relf_grpo")
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR", "logs/math500_baseline_plain"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--data-path", default=DATA_PATH)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--tag", default=None, help="Optional tag to embed in filenames.")
    p.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "3072")))
    p.add_argument("--max-model-len", type=int, default=int(os.environ.get("MAX_MODEL_LEN", "4096")))
    p.add_argument("--gpu-memory-utilization", type=float, default=float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.85")))
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("EVAL_BATCH_SIZE", "128")))
    p.add_argument("--test-n", type=int, default=0, help="Evaluate first N records only (0 = all).")
    return p.parse_args()


def import_judge():
    if RGRPO_ROOT not in sys.path:
        sys.path.insert(0, RGRPO_ROOT)
    from rgrpo.core_hybrid_grpo_v2 import compute_math_score, extract_answer  # noqa: F401
    return compute_math_score


def main():
    args = parse_args()

    print(f"[Base] {args.base_model}")
    print(f"[Data] {args.data_path}")

    records = []
    with open(args.data_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not isinstance(rec.get("question"), list):
                continue
            rm = rec.get("reward_model") or {}
            ans = rm.get("ground_truth", rec.get("answer"))
            if ans is None:
                continue
            records.append({"messages": rec["question"], "answer": ans, "unique_id": rec.get("unique_id") or rec.get("id")})
    if args.test_n > 0:
        records = records[: args.test_n]
    print(f"[Data] loaded {len(records)} records")

    compute_math_score = import_judge()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    engine = LLM(
        model=args.base_model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    print("[vLLM] engine ready")

    prompts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        for r in records
    ]
    params = SamplingParams(
        n=1,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        max_tokens=args.max_new_tokens,
    )

    bsz = args.batch_size
    out_texts: list[str] = []
    for start in range(0, len(prompts), bsz):
        batch = prompts[start : start + bsz]
        outs = engine.generate(batch, params)
        out_texts.extend(o.outputs[0].text for o in outs)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.base_model.rstrip("/")).name
    res_path = out_dir / f"results_{tag}.jsonl"
    sum_path = out_dir / f"summary_{tag}.json"

    n_correct = 0
    with open(res_path, "w", encoding="utf-8") as f:
        for r, text in zip(records, out_texts):
            score = float(compute_math_score(solution_str=text, ground_truth=r["answer"]))
            correct = score > 0.5
            n_correct += int(correct)
            f.write(json.dumps({
                "unique_id": r["unique_id"],
                "ground_truth": r["answer"],
                "correct": correct,
                "score": score,
                "output": text,
            }, ensure_ascii=False) + "\n")
    acc = n_correct / len(records) if records else 0.0

    summary = {
        "base_model": args.base_model,
        "data_path": args.data_path,
        "n": len(records),
        "n_correct": n_correct,
        "accuracy": acc,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "harness": "plain_single_turn_no_reflection",
    }
    json.dump(summary, open(sum_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[Done] {tag} | n={summary['n']} acc={acc:.4f} ({n_correct}/{summary['n']})")
    print(f"  results -> {res_path}")
    print(f"  summary -> {sum_path}")


if __name__ == "__main__":
    main()
