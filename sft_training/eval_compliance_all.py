"""
对所有 Phase 1 checkpoint 跑 eval_format_compliance，
并将最优 checkpoint 复制到 outputs/phase1/final。
"""

import json
import random
import re
import shutil
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_ID   = "/hd1/models/Qwen2.5-Math-1.5B"
DATA_PATH  = "../embedding_sem/data/train_data/reasoning_outputs.jsonl"
PERFECT_PATH = "../embedding_sem/data/train_data/reflection_data_prepared_perfect.jsonl"
CKPT_DIR   = "outputs/phase1"
OUTPUT_DIR = "outputs/phase1/final"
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
    eval_ = reflection[r_split:] + perfect[p_split:]
    random.shuffle(eval_)
    return eval_


def eval_format_compliance(model, tokenizer, eval_records, n=100, max_new_tokens=300):
    model.eval()
    random.seed(SEED)
    samples = random.sample(eval_records, min(n, len(eval_records)))

    # 只对 reflection 样本评测
    reflection_samples = [d for d in samples if d.get("type") == "reflection"]
    print(f"  Evaluating on {len(reflection_samples)} reflection samples (from {len(samples)} total)")

    compliant = 0
    truncated = 0
    missing   = 0
    for i, d in enumerate(reflection_samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        input_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        input_str += d["cut_point"].rstrip() + "\n"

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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=True)

        has_open  = "<reflection>" in generated
        has_close = "</reflection>" in generated
        if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
            compliant += 1
        elif has_open and not has_close:
            truncated += 1
        else:
            missing += 1

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(reflection_samples)}] compliant: {compliant}  truncated: {truncated}  missing: {missing}")

    n = len(reflection_samples)
    rate = compliant / n
    print(f"  ✓ full compliant : {compliant}/{n} = {rate:.2%}")
    print(f"  ~ truncated      : {truncated}/{n} = {truncated/n:.2%}")
    print(f"  ✗ missing        : {missing}/{n} = {missing/n:.2%}")
    model.train()
    return rate


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    eval_raw = load_eval_data()
    print(f"Eval set: {len(eval_raw)} samples "
          f"({sum(1 for d in eval_raw if d['type']=='reflection')} reflection, "
          f"{sum(1 for d in eval_raw if d['type']=='perfect')} perfect)\n")

    # 找所有 checkpoint
    ckpts = sorted(
        [p for p in Path(CKPT_DIR).iterdir() if p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[1])
    )
    print(f"Found checkpoints: {[c.name for c in ckpts]}\n")

    results = {}
    for ckpt in ckpts:
        print(f"=== Evaluating {ckpt.name} ===")
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )
        base_model.config.use_cache = False
        model = PeftModel.from_pretrained(base_model, str(ckpt), is_trainable=False)
        model.eval()

        rate = eval_format_compliance(model, tokenizer, eval_raw, n=100)
        results[ckpt.name] = rate
        print()

        del model, base_model
        torch.cuda.empty_cache()

    # 汇总
    print("=== Summary ===")
    best_ckpt = max(results, key=results.get)
    for name, rate in results.items():
        marker = " ← best" if name == best_ckpt else ""
        print(f"  {name}: {rate:.2%}{marker}")

    # 保存最优到 final
    best_path = Path(CKPT_DIR) / best_ckpt
    final_path = Path(OUTPUT_DIR)
    if final_path.exists():
        shutil.rmtree(final_path)
    shutil.copytree(best_path, final_path)
    tokenizer.save_pretrained(str(final_path))
    print(f"\n[Done] Best checkpoint ({best_ckpt}) saved → {final_path}")


if __name__ == "__main__":
    main()
