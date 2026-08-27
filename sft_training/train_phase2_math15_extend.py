"""
Continue Qwen2.5-Math-1.5B Phase 2 SFT from an existing Phase 2 checkpoint.

This is intentionally separate from train_phase2.py, which currently targets
Qwen2.5-3B-Instruct. The old 1.5B Phase 1 checkpoint is not present on this
machine, so this script warm-starts from the existing 1.5B Phase 2 checkpoint
selected in the plan.

Default run:
    CUDA_VISIBLE_DEVICES=0 python -u train_phase2_math15_extend.py

Useful smoke check:
    python -u train_phase2_math15_extend.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


MODEL_ID = os.environ.get("MODEL_ID", "/ssd/data/wangruxin/Qwen2.5-Math-1.5B")
START_ADAPTER = os.environ.get(
    "START_ADAPTER",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/outputs/phase2/checkpoint-1200",
)
DATA_PATH = os.environ.get(
    "DATA_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reasoning_outputs.jsonl",
)
PERFECT_PATH = os.environ.get(
    "PERFECT_PATH",
    "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reflection_data_prepared_perfect.jsonl",
)
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/phase2_math15_extend_from_ckpt1200")
LOG_DIR = os.environ.get("LOG_DIR", "logs/phase2_math15_extend_from_ckpt1200")

MAX_LEN = int(os.environ.get("MAX_LEN", "2048"))
SEED = int(os.environ.get("SEED", "42"))
REPLAY_RATIO = float(os.environ.get("REPLAY_RATIO", "0.3"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "2400"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "200"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", str(SAVE_STEPS)))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-5"))
WARMUP_RATIO = float(os.environ.get("WARMUP_RATIO", "0.03"))
PER_DEVICE_TRAIN_BATCH_SIZE = int(os.environ.get("PER_DEVICE_TRAIN_BATCH_SIZE", "4"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.environ.get("PER_DEVICE_EVAL_BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("GRADIENT_ACCUMULATION_STEPS", "4"))
COMPLIANCE_N = int(os.environ.get("COMPLIANCE_N", "0"))
COMPLIANCE_BATCH_SIZE = int(os.environ.get("COMPLIANCE_BATCH_SIZE", "8"))
COMPLIANCE_MAX_NEW_TOKENS = int(os.environ.get("COMPLIANCE_MAX_NEW_TOKENS", "300"))
ATTN_IMPLEMENTATION = os.environ.get("ATTN_IMPLEMENTATION", "flash_attention_2")

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
    "Always present your final answer in \\boxed{}."
)


class Phase2Math15Dataset(Dataset):
    """Phase 2 continuation + Phase 1 replay + direct-answer perfect samples."""

    def __init__(self, records: list[dict[str, Any]], tokenizer, max_len: int = MAX_LEN):
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        tok = self.tokenizer

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["problem"]},
        ]
        header_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if rec["type"] == "reflection":
            prefix_str = header_str + rec["reflection_text"].rstrip() + "\n"
            full_str = prefix_str + rec["reasoning"] + tok.eos_token
        elif rec["type"] == "phase1_replay":
            prefix_str = header_str + rec["cut_point"].rstrip() + "\n"
            full_str = prefix_str + rec["reflection_text"] + tok.eos_token
        else:
            prefix_str = header_str
            full_str = prefix_str + rec["full_reasoning"] + tok.eos_token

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


def load_data(reflection_path: str, perfect_path: str, seed: int = SEED):
    reflection: list[dict[str, Any]] = []
    with open(reflection_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("cut_point", "").strip():
                continue
            if not rec.get("reflection_text", "").strip():
                continue
            if not rec.get("reasoning", "").strip():
                continue
            rec["type"] = "reflection"
            reflection.append(rec)

    perfect: list[dict[str, Any]] = []
    with open(perfect_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("full_reasoning", "").strip():
                continue
            rec["type"] = "perfect"
            perfect.append(rec)

    rng = random.Random(seed)
    rng.shuffle(reflection)
    rng.shuffle(perfect)

    r_split = int(len(reflection) * 0.9)
    p_split = int(len(perfect) * 0.9)

    train_refl = reflection[:r_split]
    eval_refl = reflection[r_split:]
    train_perf = perfect[:p_split]
    eval_perf = perfect[p_split:]

    n_replay_train = int(len(train_refl) * REPLAY_RATIO)
    n_replay_eval = int(len(eval_refl) * REPLAY_RATIO)
    train_replay_pool = [dict(rec, type="phase1_replay") for rec in train_refl]
    eval_replay_pool = [dict(rec, type="phase1_replay") for rec in eval_refl]
    rng.shuffle(train_replay_pool)
    rng.shuffle(eval_replay_pool)

    train = train_refl + train_perf + train_replay_pool[:n_replay_train]
    eval_records = eval_refl + eval_perf + eval_replay_pool[:n_replay_eval]
    rng.shuffle(train)
    rng.shuffle(eval_records)

    print(f"[Data] Reflection: {len(reflection)} | Perfect: {len(perfect)}")
    print(
        f"[Data] Train: {len(train)} "
        f"(p2_refl={len(train_refl)}, perfect={len(train_perf)}, "
        f"p1_replay={n_replay_train})"
    )
    print(
        f"[Data] Eval:  {len(eval_records)} "
        f"(p2_refl={len(eval_refl)}, perfect={len(eval_perf)}, "
        f"p1_replay={n_replay_eval})"
    )
    return train, eval_records


class ComplianceCallback(TrainerCallback):
    """Check whether Phase 1 reflection triggering survives continued Phase 2 SFT."""

    def __init__(
        self,
        eval_refl,
        tokenizer,
        log_path: Path,
        n: int,
        every_steps: int,
        batch_size: int,
        max_new_tokens: int,
    ):
        self.eval_refl = eval_refl
        self.tokenizer = tokenizer
        self.log_path = log_path
        self.n = n
        self.every_steps = every_steps
        self.batch_size = max(1, batch_size)
        self.max_new_tokens = max_new_tokens

    def on_evaluate(self, args, state, control, model, **kwargs):
        if self.n <= 0 or state.global_step % self.every_steps != 0:
            return

        model.eval()
        rng = random.Random(SEED)
        samples = rng.sample(self.eval_refl, min(self.n, len(self.eval_refl)))
        if not samples:
            return

        complete = 0
        truncated = 0
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            for start in range(0, len(samples), self.batch_size):
                batch = samples[start : start + self.batch_size]
                prompts = []
                for rec in batch:
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": rec["problem"]},
                    ]
                    input_str = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    prompts.append(input_str + rec["cut_point"].rstrip() + "\n")

                inputs = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=1800,
                    padding=True,
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                prompt_len = inputs["input_ids"].shape[1]
                generated_texts = self.tokenizer.batch_decode(
                    out[:, prompt_len:],
                    skip_special_tokens=True,
                )
                for generated in generated_texts:
                    if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
                        complete += 1
                    elif "<reflection>" in generated:
                        truncated += 1
        finally:
            self.tokenizer.padding_side = old_padding_side

        rate = complete / len(samples)
        msg = (
            f"[Step {state.global_step}] p1_compliance_complete: "
            f"{complete}/{len(samples)} = {rate:.2%}; "
            f"truncated={truncated}/{len(samples)}; "
            f"batch_size={self.batch_size}; max_new_tokens={self.max_new_tokens}"
        )
        print("\n" + msg)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        state.log_history.append(
            {
                "step": state.global_step,
                "p1_compliance_complete": rate,
                "p1_compliance_truncated": truncated / len(samples),
            }
        )
        model.train()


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


def main():
    cli_args = parse_args()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    print(f"[Config] MODEL_ID={MODEL_ID}")
    print(f"[Config] START_ADAPTER={START_ADAPTER}")
    print(f"[Config] OUTPUT_DIR={OUTPUT_DIR}")
    print(f"[Config] MAX_STEPS={MAX_STEPS} SAVE_STEPS={SAVE_STEPS} LR={LEARNING_RATE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_raw, eval_raw = load_data(DATA_PATH, PERFECT_PATH)
    train_ds = Phase2Math15Dataset(train_raw, tokenizer)
    eval_ds = Phase2Math15Dataset(eval_raw, tokenizer)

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

    base_model = load_base_model()
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, START_ADAPTER, is_trainable=True)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_STEPS,
        num_train_epochs=100000,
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
        save_total_limit=None,
        load_best_model_at_end=False,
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
        return {"token_accuracy": float(correct.sum() / mask.sum())}

    callbacks = []
    if COMPLIANCE_N > 0:
        eval_refl = [rec for rec in eval_raw if rec["type"] == "reflection"]
        compliance_cb = ComplianceCallback(
            eval_refl=eval_refl,
            tokenizer=tokenizer,
            log_path=Path(LOG_DIR) / "compliance.log",
            n=COMPLIANCE_N,
            every_steps=EVAL_STEPS,
            batch_size=COMPLIANCE_BATCH_SIZE,
            max_new_tokens=COMPLIANCE_MAX_NEW_TOKENS,
        )
        callbacks.append(compliance_cb)
        print(
            f"[Compliance] enabled: n={COMPLIANCE_N}, "
            f"batch_size={COMPLIANCE_BATCH_SIZE}, "
            f"max_new_tokens={COMPLIANCE_MAX_NEW_TOKENS}"
        )
    else:
        print("[Compliance] disabled. Set COMPLIANCE_N>0 to enable the reflection-tag sanity check.")

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
    )

    trainer.train(resume_from_checkpoint=cli_args.resume_from_checkpoint)

    save_path = Path(OUTPUT_DIR) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"[Done] Phase2 Math1.5 extended adapter saved to {save_path}")


if __name__ == "__main__":
    main()
