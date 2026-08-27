from __future__ import annotations

import argparse
from pathlib import Path

from R_grpo_sft.data_pipeline.common import (
    append_jsonl,
    apply_student_chat_template,
    iter_jsonl,
    load_latest_by_id,
    model_family,
    score_math,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample and score student reasoning trajectories with vLLM.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--student-name", required=True)
    parser.add_argument("--model-family", choices=("auto", "qwen2", "qwen3", "generic"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def main() -> None:
    args = parse_args()
    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise SystemExit("Student rollout generation requires transformers and vllm.") from exc

    completed = load_latest_by_id(args.output)
    source = [row for row in iter_jsonl(args.input) if row["id"] not in completed]
    if args.limit > 0:
        source = source[: args.limit]
    family = model_family(args.student_model, args.model_family)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    llm = LLM(
        model=args.student_model,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        for batch_index, batch in enumerate(chunks(source, args.batch_size), 1):
            prompts = [apply_student_chat_template(tokenizer, row["problem"], family) for row in batch]
            generated = llm.generate(prompts, sampling, use_tqdm=False)
            if len(generated) != len(batch):
                raise RuntimeError(f"vLLM returned {len(generated)} outputs for {len(batch)} prompts")
            for row, request_output in zip(batch, generated):
                trajectory = request_output.outputs[0].text.strip()
                finish_reason = request_output.outputs[0].finish_reason
                score = score_math(trajectory, row["answer"])
                append_jsonl(
                    stream,
                    {
                        **row,
                        "trajectory": trajectory,
                        "score": score,
                        "is_correct": score > 0.5,
                        "finish_reason": finish_reason,
                        "is_perfect_candidate": score > 0.5 and finish_reason != "length",
                        "student_model": args.student_model,
                        "student_name": args.student_name,
                        "model_family": family,
                        "sampling": {
                            "temperature": args.temperature,
                            "top_p": args.top_p,
                            "max_tokens": args.max_tokens,
                            "seed": args.seed,
                        },
                    },
                )
            print(f"[rollout] batch {batch_index}: completed {min(batch_index * args.batch_size, len(source))}/{len(source)}")
    print(f"[rollout] output: {destination}")


if __name__ == "__main__":
    main()
