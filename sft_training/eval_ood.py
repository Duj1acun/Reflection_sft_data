"""
OOD 数据集评测：检测模型在分布外数据上的 <reflection> 触发情况。

读取 prepare_ood_data.py 生成的 JSONL 文件，统计：
  - complete  : 完整 <reflection>...</reflection>
  - truncated : 触发了 <reflection> 但未闭合（被截断）
  - none      : 完全没有 <reflection>

用法：
    CUDA_VISIBLE_DEVICES=2 python -u eval_ood.py [checkpoint_path] [jsonl_path]

默认：outputs/phase1/final, data/data/ood_eval/ood_hard.jsonl
"""

import json
import random
import re
import sys
import torch
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ── 配置 ──────────────────────────────────────────────────────────
MODEL_ID  = "/hd1/models/Qwen2.5-Math-1.5B"
SEED      = 42
MAX_NEW   = 2048

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


def eval_dataset(name, records, model, tokenizer, collected):
    complete  = 0
    truncated = 0
    none_     = 0

    for i, rec in enumerate(records):
        problem = rec["problem"]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": problem},
        ]
        input_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(input_str, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=MAX_NEW,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
            complete += 1
            # 提取反思文本
            refl_match = re.search(r"<reflection>([\s\S]+?)</reflection>", generated)
            collected.append({
                "dataset":          rec["dataset"],
                "subject":          rec.get("subject", ""),
                "problem":          problem,
                "answer":           rec.get("answer", ""),
                "generated":        generated,
                "reflection_text":  refl_match.group(1).strip() if refl_match else "",
            })
        elif "<reflection>" in generated:
            truncated += 1
        else:
            none_ += 1

        if (i + 1) % 20 == 0:
            print(f"  [{name}] {i+1}/{len(records)} | complete={complete}, truncated={truncated}, none={none_}")

    n = len(records)
    print(f"\n[{name}] Result ({n} samples):")
    print(f"  complete  (full reflection): {complete:3d}/{n} = {complete/n:.2%}")
    print(f"  truncated (open tag only):   {truncated:3d}/{n} = {truncated/n:.2%}")
    print(f"  none      (no reflection):   {none_:3d}/{n} = {none_/n:.2%}")
    return complete, truncated, none_


def main():
    ckpt_path  = sys.argv[1] if len(sys.argv) > 1 else "outputs/phase1/final"
    jsonl_path = sys.argv[2] if len(sys.argv) > 2 else "data/data/ood_eval/ood_hard.jsonl"
    print(f"[Eval OOD] Checkpoint : {ckpt_path}")
    print(f"[Eval OOD] Data       : {jsonl_path}\n")

    # 加载数据，按 dataset 分组
    groups = defaultdict(list)
    with open(jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            groups[d["dataset"]].append(d)

    for name, items in groups.items():
        print(f"  {name}: {len(items)} samples")
    print()

    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("[Model] Loading...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    base.config.use_cache = True
    model = PeftModel.from_pretrained(base, ckpt_path, is_trainable=False)
    model.eval()
    print("[Model] Ready.\n")

    # 逐数据集评测
    results   = {}
    collected = []   # 触发完整反思的样本
    for name, records in groups.items():
        print("=" * 60)
        c, t, no = eval_dataset(name, records, model, tokenizer, collected)
        results[name] = (c, t, no)
        print()

    # 汇总
    print("=" * 60)
    print(f"{'Dataset':<20} {'Complete':>10} {'Truncated':>10} {'None':>10}")
    print("-" * 52)
    for name, (c, t, no) in results.items():
        n = c + t + no
        print(f"{name:<20} {c:3d}({c/n:.0%})  {t:3d}({t/n:.0%})   {no:3d}({no/n:.0%})")
    total_c = sum(c for c,_,_ in results.values())
    total_t = sum(t for _,t,_ in results.values())
    total_n = sum(no for _,_,no in results.values())
    total   = total_c + total_t + total_n
    print("-" * 52)
    print(f"{'TOTAL':<20} {total_c:3d}({total_c/total:.0%})  {total_t:3d}({total_t/total:.0%})   {total_n:3d}({total_n/total:.0%})")

    # 保存触发反思的样本，文件名包含 checkpoint 名避免覆盖
    ckpt_name = Path(ckpt_path).name
    out_path  = jsonl_path.replace(".jsonl", f"_with_reflection_{ckpt_name}.jsonl")
    with open(out_path, "w") as f:
        for d in collected:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\n[Reflection samples] {len(collected)}/{total} saved → {out_path}")


if __name__ == "__main__":
    main()
