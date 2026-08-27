"""
从指定 checkpoint 抽样生成，保存完整 response 到 JSONL 文件供人工检查。
用法:
    python inspect_generations.py --ckpt outputs/phase1/final --n 20
"""

import argparse
import json
import random
import re
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_ID   = "/hd1/models/Qwen2.5-Math-1.5B"
DATA_PATH  = "../embedding_sem/data/train_data/reasoning_outputs.jsonl"
PERFECT_PATH = "../embedding_sem/data/train_data/reflection_data_prepared_perfect.jsonl"
SEED       = 42

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


def load_eval_data():
    reflection = []
    with open(DATA_PATH) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("cut_point", "").strip(): continue
            if not d.get("reflection_text", "").strip(): continue
            if not d.get("reasoning", "").strip(): continue
            d["type"] = "reflection"
            reflection.append(d)

    perfect = []
    with open(PERFECT_PATH) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("full_reasoning", "").strip(): continue
            d["type"] = "perfect"
            perfect.append(d)

    random.seed(SEED)
    random.shuffle(reflection)
    random.shuffle(perfect)
    r_split = int(len(reflection) * 0.9)
    p_split = int(len(perfect) * 0.9)
    eval_reflection = reflection[r_split:]
    eval_perfect    = perfect[p_split:]
    print(f"Eval reflection: {len(eval_reflection)}  |  Eval perfect: {len(eval_perfect)}")
    return eval_reflection, eval_perfect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="checkpoint path")
    parser.add_argument("--n", type=int, default=20, help="number of samples")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--out", type=str, default=None, help="output jsonl path")
    args = parser.parse_args()

    ckpt_name = Path(args.ckpt).name
    out_path = args.out or f"logs/phase1/generations_{ckpt_name}.jsonl"

    # 加载数据
    eval_reflection, eval_perfect = load_eval_data()
    random.seed(SEED)
    refl_samples    = random.sample(eval_reflection, min(args.n, len(eval_reflection)))
    perfect_samples = random.sample(eval_perfect,    min(args.n, len(eval_perfect)))

    # 加载模型
    print(f"\nLoading {args.ckpt} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, args.ckpt, is_trainable=False)
    model.eval()
    print("Model loaded.\n")

    def generate_one(input_str):
        inputs = tokenizer(
            input_str,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=1800,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_ids, skip_special_tokens=True)

    def classify(generated):
        has_open  = "<reflection>" in generated
        has_close = "</reflection>" in generated
        compliant = bool(re.search(r"<reflection>[\s\S]+?</reflection>", generated))
        if compliant:           status = "✓ full"
        elif has_open:          status = "~ truncated"
        else:                   status = "✗ missing"
        return has_open, has_close, compliant, status

    # ── Part 1: reflection 样本（应该输出 <reflection>）─────────────
    print(f"{'='*60}")
    print(f"PART 1: Reflection samples (should generate <reflection>)")
    print(f"{'='*60}\n")
    refl_results = []
    for i, d in enumerate(refl_samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        input_str  = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_str += d["cut_point"].rstrip() + "\n"
        generated  = generate_one(input_str)
        has_open, has_close, compliant, status = classify(generated)

        refl_results.append({
            "part": "reflection", "idx": i,
            "problem": d["problem"], "cut_point": d["cut_point"],
            "ground_truth_reflection": d["reflection_text"],
            "generated": generated,
            "compliant": compliant, "has_open_tag": has_open, "has_close_tag": has_close,
        })
        print(f"[{i+1}/{len(refl_samples)}] {status}")
        print(f"  problem:   {d['problem'][:80].strip()}")
        print(f"  generated: {generated[:200].strip()}")
        print()

    # ── Part 2: perfect 样本（不应该输出 <reflection>）──────────────
    print(f"{'='*60}")
    print(f"PART 2: Perfect samples (should NOT generate <reflection>)")
    print(f"{'='*60}\n")
    perf_results = []
    for i, d in enumerate(perfect_samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        input_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # 注意：perfect 样本不加 cut_point，直接让模型从头生成
        generated = generate_one(input_str)
        has_open, has_close, compliant, _ = classify(generated)

        over_reflected = has_open  # 不该生成却生成了 = 过度反思
        status = "✗ over-reflected" if over_reflected else "✓ clean"

        perf_results.append({
            "part": "perfect", "idx": i,
            "problem": d["problem"],
            "ground_truth_reasoning": d["full_reasoning"],
            "generated": generated,
            "over_reflected": over_reflected,
        })
        print(f"[{i+1}/{len(perfect_samples)}] {status}")
        print(f"  problem:   {d['problem'][:80].strip()}")
        print(f"  generated: {generated[:200].strip()}")
        print()

    # ── 保存 & 汇总 ───────────────────────────────────────────────
    all_results = refl_results + perf_results
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_r = len(refl_results)
    compliant_count = sum(r["compliant"] for r in refl_results)
    truncated_count = sum(1 for r in refl_results if r["has_open_tag"] and not r["has_close_tag"])
    missing_count   = sum(1 for r in refl_results if not r["has_open_tag"])

    n_p = len(perf_results)
    over_count  = sum(r["over_reflected"] for r in perf_results)
    clean_count = n_p - over_count

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"\nReflection samples ({n_r} total) — should generate <reflection>:")
    print(f"  ✓ full compliant : {compliant_count}/{n_r} = {compliant_count/n_r:.2%}")
    print(f"  ~ truncated      : {truncated_count}/{n_r} = {truncated_count/n_r:.2%}")
    print(f"  ✗ missing        : {missing_count}/{n_r} = {missing_count/n_r:.2%}")
    print(f"\nPerfect samples ({n_p} total) — should NOT generate <reflection>:")
    print(f"  ✓ clean          : {clean_count}/{n_p} = {clean_count/n_p:.2%}")
    print(f"  ✗ over-reflected : {over_count}/{n_p} = {over_count/n_p:.2%}")
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
