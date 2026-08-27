"""
Phase 1 SFT (sweep-friendly variant of train_phase1.py).

IDENTICAL phase-1 recipe to train_phase1.py (same SYSTEM_PROMPT, Phase1Dataset,
load_data 9:1 split, eval_format_compliance, LoRA r16/a32, lr 2e-4 cosine,
3 epochs by default) EXCEPT:
  - save_total_limit=None  -> keep EVERY step checkpoint (nothing pruned)
  - load_best_model_at_end=False -> `final` is the last step, not eval_loss-best
  - dense SAVE_STEPS/EVAL_STEPS default 100 -> a real curve to screen on
  - all paths/hyperparams env-parameterised
Defaults write to a FRESH dir (outputs/qwen25_3b_instruct/phase1_sweep) and never
touch the canonical outputs/qwen25_3b_instruct/phase1.

Run:
    python -u train_phase1_extend.py
Smoke check:
    python -u train_phase1_extend.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

# ── 配置（env 可覆盖；默认 = train_phase1.py 的 phase1 配方）────────────
MODEL_ID = os.environ.get(
    "MODEL_ID",
    "/ssd/data/wangruxin/hf_cache/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1",
)
DATA_PATH = os.environ.get(
    "DATA_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reasoning_outputs.jsonl",
)
PERFECT_PATH = os.environ.get(
    "PERFECT_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reflection_data_prepared_perfect.jsonl",
)
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/qwen25_3b_instruct/phase1_sweep")
LOG_DIR = os.environ.get("LOG_DIR", "logs/qwen25_3b_phase1_sweep")
MAX_LEN = int(os.environ.get("MAX_LEN", "2048"))
SEED = int(os.environ.get("SEED", "42"))
NUM_TRAIN_EPOCHS = float(os.environ.get("NUM_TRAIN_EPOCHS", "3"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "100"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", str(SAVE_STEPS)))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
WARMUP_RATIO = float(os.environ.get("WARMUP_RATIO", "0.05"))
PER_DEVICE_TRAIN_BATCH_SIZE = int(os.environ.get("PER_DEVICE_TRAIN_BATCH_SIZE", "4"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.environ.get("PER_DEVICE_EVAL_BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("GRADIENT_ACCUMULATION_STEPS", "4"))
ATTN_IMPLEMENTATION = os.environ.get("ATTN_IMPLEMENTATION", "flash_attention_2")
# LoRA / data-mix knobs (env-overridable; defaults reproduce the original run)
LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
LORA_TARGETS = os.environ.get("LORA_TARGETS", "all")  # "all" | "attn"
PERFECT_OVERSAMPLE = int(os.environ.get("PERFECT_OVERSAMPLE", "1"))

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


# ── Dataset（与 train_phase1.py 完全一致）──────────────────────────
class Phase1Dataset(Dataset):
    def __init__(self, records, tokenizer, max_len=MAX_LEN):
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        d = self.records[idx]
        tok = self.tokenizer

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": d["problem"]},
        ]
        header_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if d["type"] == "reflection":
            prefix_str = header_str + d["cut_point"].rstrip() + "\n"
            full_str = prefix_str + d["reflection_text"] + tok.eos_token
        else:
            prefix_str = header_str
            full_str = prefix_str + d["full_reasoning"] + tok.eos_token

        prefix_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
        full_enc = tok(
            full_str,
            add_special_tokens=False,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = full_enc["input_ids"][0]
        attention_mask = full_enc["attention_mask"][0]

        labels = input_ids.clone()
        prefix_len = min(len(prefix_ids), self.max_len)
        labels[:prefix_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ── 格式合规率评测（与 train_phase1.py 完全一致）──────────────────
def eval_format_compliance(model, tokenizer, eval_records, n=100, max_new_tokens=300):
    model.eval()
    random.seed(SEED)
    samples = random.sample(eval_records, min(n, len(eval_records)))

    reflection_samples = [d for d in samples if d.get("type") == "reflection"]
    if not reflection_samples:
        print("\n[Eval] No reflection samples in eval set, skipping compliance check.")
        model.train()
        return 0.0

    compliant = 0
    for d in reflection_samples:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": d["problem"]},
        ]
        input_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        input_str += d["cut_point"].rstrip() + "\n"

        inputs = tokenizer(input_str, return_tensors="pt", add_special_tokens=False)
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

        if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
            compliant += 1

    rate = compliant / len(reflection_samples)
    print(f"\n[Eval] Format compliance: {compliant}/{len(reflection_samples)} = {rate:.2%}")
    model.train()
    return rate


# ── 数据加载（与 train_phase1.py 完全一致）────────────────────────
def load_data(reflection_path, perfect_path, seed=SEED):
    reflection = []
    with open(reflection_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("cut_point", "").strip(): continue
            if not d.get("reflection_text", "").strip(): continue
            if not d.get("reasoning", "").strip(): continue
            d["type"] = "reflection"
            reflection.append(d)

    perfect = []
    with open(perfect_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("full_reasoning", "").strip(): continue
            d["type"] = "perfect"
            perfect.append(d)

    random.seed(seed)
    random.shuffle(reflection)
    random.shuffle(perfect)

    r_split = int(len(reflection) * 0.9)
    p_split = int(len(perfect) * 0.9)

    train_perf = perfect[:p_split] * PERFECT_OVERSAMPLE
    train = reflection[:r_split] + train_perf
    eval_ = reflection[r_split:] + perfect[p_split:]

    random.shuffle(train)
    random.shuffle(eval_)

    print(f"[Data] Reflection: {len(reflection)} | Perfect: {len(perfect)} "
          f"(oversample x{PERFECT_OVERSAMPLE})")
    print(f"[Data] Train: {len(train)} (refl {r_split} : perf {len(train_perf)}) "
          f"| Eval: {len(eval_)}")
    return train, eval_


def load_base_model():
    kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if ATTN_IMPLEMENTATION:
        kwargs["attn_implementation"] = ATTN_IMPLEMENTATION
    try:
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    except Exception:
        if "attn_implementation" not in kwargs:
            raise
        print(f"[Model] Failed with attn_implementation={ATTN_IMPLEMENTATION}; retrying without it.")
        kwargs.pop("attn_implementation", None)
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Load data/tokenizer and build one sample only.")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Trainer checkpoint to resume from.")
    return parser.parse_args()


# ── 主流程 ────────────────────────────────────────────────────────
def main():
    cli_args = parse_args()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    print(f"[Config] MODEL_ID={MODEL_ID}")
    print(f"[Config] OUTPUT_DIR={OUTPUT_DIR}  LOG_DIR={LOG_DIR}")
    print(f"[Config] EPOCHS={NUM_TRAIN_EPOCHS} SAVE_STEPS={SAVE_STEPS} "
          f"EVAL_STEPS={EVAL_STEPS} LR={LEARNING_RATE} (save_total_limit=None, load_best=False)")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_raw, eval_raw = load_data(DATA_PATH, PERFECT_PATH)
    train_ds = Phase1Dataset(train_raw, tokenizer)
    eval_ds = Phase1Dataset(eval_raw, tokenizer)

    if cli_args.dry_run:
        item = train_ds[0]
        valid_labels = int((item["labels"] != -100).sum().item())
        print(
            f"[DryRun] first sample input_len={int(item['attention_mask'].sum().item())} "
            f"valid_label_tokens={valid_labels}"
        )
        if valid_labels <= 0:
            raise RuntimeError("Dry run found zero label tokens.")
        return

    model = load_base_model()
    model.config.use_cache = False
    model.enable_input_require_grads()

    attn_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    mlp_targets = ["gate_proj", "up_proj", "down_proj"]
    lora_targets = attn_targets if LORA_TARGETS == "attn" else attn_targets + mlp_targets
    print(f"[LoRA] r={LORA_R} alpha={LORA_ALPHA} targets={LORA_TARGETS} ({lora_targets})")
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=lora_targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=None,        # keep EVERY checkpoint for the screen
        load_best_model_at_end=False,  # `final` = last step, not eval_loss-best
        report_to="none",
        logging_dir=LOG_DIR,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=SEED,
    )

    def preprocess_logits_for_metrics(logits, labels):
        return logits.argmax(dim=-1)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        mask = labels != -100
        correct = (preds == labels) & mask
        accuracy = correct.sum() / mask.sum()
        return {"token_accuracy": float(accuracy)}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    trainer.train(resume_from_checkpoint=cli_args.resume_from_checkpoint)

    eval_format_compliance(model, tokenizer, eval_raw, n=100)

    save_path = Path(OUTPUT_DIR) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"[Done] Phase 1 (sweep) saved → {save_path}  "
          f"(all checkpoint-* kept under {OUTPUT_DIR})")


if __name__ == "__main__":
    main()
