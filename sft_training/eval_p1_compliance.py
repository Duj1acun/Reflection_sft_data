"""
评测指定 checkpoint 的 Phase 1 合规率。
用法：
    CUDA_VISIBLE_DEVICES=1 python eval_p1_compliance.py [checkpoint_path]

默认评测 Phase 1 final checkpoint。
也可传入 Phase 2 的 checkpoint 对比。
"""

import json
import random
import re
import sys
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ── 配置 ──────────────────────────────────────────────────────────
MODEL_ID   = "/hd1/models/Qwen2.5-Math-1.5B"
DATA_PATH  = "data/data/train_data/reasoning_outputs.jsonl"
SEED       = 42
N_SAMPLES  = 200   # 抽样数量，越多越准确
MAX_INPUT  = None  # 不截断，与原脚本一致
MAX_NEW    = 300   # 与原脚本一致

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


def load_eval_data(data_path, seed=SEED):
    records = []
    with open(data_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("cut_point", "").strip():       continue
            if not d.get("reflection_text", "").strip(): continue
            records.append(d)

    random.seed(seed)
    random.shuffle(records)
    # 取 10% 作为 eval split（与训练脚本一致）
    split = int(len(records) * 0.9)
    eval_records = records[split:]
    print(f"[Data] Total reflection records: {len(records)}, eval split: {len(eval_records)}")
    return eval_records


def eval_compliance(model, tokenizer, eval_records, n=N_SAMPLES, seed=SEED):
    random.seed(seed)
    samples = random.sample(eval_records, min(n, len(eval_records)))

    compliant  = 0   # 完整 <reflection>...</reflection>
    triggered  = 0   # 有 <reflection> 开头但未闭合（被截断）
    no_trigger = 0   # 完全没有 <reflection>

    for i, d in enumerate(samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        input_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        input_str += d["cut_point"].rstrip() + "\n"

        inputs = tokenizer(
            input_str, return_tensors="pt",
            add_special_tokens=False,
        )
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
            compliant += 1
        elif "<reflection>" in generated:
            triggered += 1   # 触发了但 </reflection> 被截断
        else:
            no_trigger += 1

        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(samples)}, complete={compliant}, truncated={triggered}, none={no_trigger}")

    n = len(samples)
    rate = compliant / n
    print(f"\n[Result] p1_compliance (complete): {compliant}/{n} = {rate:.2%}")
    print(f"         triggered but truncated:   {triggered}/{n} = {triggered/n:.2%}")
    print(f"         no <reflection> at all:    {no_trigger}/{n} = {no_trigger/n:.2%}")
    return rate


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/phase1/final"
    print(f"[Eval] Checkpoint: {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("[Model] Loading base model...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    base.config.use_cache = True

    print(f"[Model] Loading LoRA from {ckpt_path}...")
    model = PeftModel.from_pretrained(base, ckpt_path, is_trainable=False)
    model.eval()

    eval_records = load_eval_data(DATA_PATH)
    eval_compliance(model, tokenizer, eval_records)


if __name__ == "__main__":
    main()
