"""
Phase 1 SFT: 训练模型在给定问题后，基于错误推理上下文生成 <reflection> 反思文本。

Assistant 输出格式:
    {cut_point}        <- prefix，不计 loss
    {reflection_text}  <- 计 loss

运行:
    python train_phase1.py
"""

import json
import random
import re
import torch
from pathlib import Path
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

# ── 配置 ──────────────────────────────────────────────────────────
MODEL_ID      = "/ssd/data/wangruxin/hf_cache/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
DATA_PATH     = "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reasoning_outputs.jsonl"
PERFECT_PATH  = "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reflection_data_prepared_perfect.jsonl"
OUTPUT_DIR    = "outputs/qwen25_3b_instruct/phase1"
LOG_DIR       = "logs/qwen25_3b_instruct/phase1"
MAX_LEN       = 2048
SEED          = 42

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


# ── Dataset ───────────────────────────────────────────────────────
class Phase1Dataset(Dataset):
    """
    两类样本混合训练：

    1. reflection 样本（reasoning_outputs.jsonl）：
       Assistant = cut_point（prefix，mask） + reflection_text（计 loss）
       → 让模型学会在错误推理后生成反思

    2. perfect 样本（reflection_data_prepared_perfect.jsonl）：
       Assistant = full_reasoning（全部计 loss，无 prefix mask）
       → 让模型学会正确推理时直接输出答案，不触发 reflection
    """

    def __init__(self, records, tokenizer, max_len=MAX_LEN):
        self.records   = records
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        d   = self.records[idx]
        tok = self.tokenizer

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        # system + user + <|im_start|>assistant\n
        header_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if d["type"] == "reflection":
            # \n 放入 prefix_str（被 mask），确保 loss 从 <reflection> 的 < 开始
            prefix_str = header_str + d["cut_point"].rstrip() + "\n"
            full_str   = prefix_str + d["reflection_text"] + tok.eos_token
        else:
            # perfect 样本：无 prefix mask，全部 assistant 内容计 loss
            prefix_str = header_str
            full_str   = prefix_str + d["full_reasoning"] + tok.eos_token

        # ── Tokenize ──────────────────────────────────────────────
        prefix_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
        full_enc   = tok(
            full_str,
            add_special_tokens=False,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids      = full_enc["input_ids"][0]
        attention_mask = full_enc["attention_mask"][0]

        # ── 构造 labels ───────────────────────────────────────────
        labels     = input_ids.clone()
        prefix_len = min(len(prefix_ids), self.max_len)
        labels[:prefix_len]         = -100   # mask prefix
        labels[attention_mask == 0] = -100   # mask padding

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


# ── 格式合规率评测 ────────────────────────────────────────────────
def eval_format_compliance(model, tokenizer, eval_records, n=100, max_new_tokens=300):
    """
    从 eval 集随机抽 n 条，构造与训练完全一致的推理输入：
        system + user(problem) + assistant前缀(cut_point)
    让模型续写，检查生成内容是否包含完整的 <reflection>...</reflection>。
    """
    model.eval()
    random.seed(SEED)
    samples = random.sample(eval_records, min(n, len(eval_records)))

    # 只对 reflection 样本做合规率评测（perfect 样本没有 cut_point）
    reflection_samples = [d for d in samples if d.get("type") == "reflection"]
    if not reflection_samples:
        print("\n[Eval] No reflection samples in eval set, skipping compliance check.")
        model.train()
        return 0.0

    compliant = 0
    for d in reflection_samples:
        # 构造输入：与训练 prefix_str 完全一致
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": d["problem"]},
        ]
        input_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,   # 末尾加 <|im_start|>assistant\n
        )
        input_str += d["cut_point"].rstrip() + "\n"   # 与训练格式保持一致

        inputs = tokenizer(input_str, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,           # 贪心解码，结果稳定可复现
                pad_token_id=tokenizer.eos_token_id,
            )

        # 只取模型新生成的部分（去掉输入 token）
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=True)

        # 检查是否包含完整的 <reflection>...</reflection>
        if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
            compliant += 1

    rate = compliant / len(reflection_samples)
    print(f"\n[Eval] Format compliance: {compliant}/{len(reflection_samples)} = {rate:.2%}")
    model.train()
    return rate


# ── 数据加载 ──────────────────────────────────────────────────────
def load_data(reflection_path, perfect_path, seed=SEED):
    # reflection 样本
    reflection = []
    with open(reflection_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("cut_point", "").strip(): continue
            if not d.get("reflection_text", "").strip(): continue
            if not d.get("reasoning", "").strip(): continue
            d["type"] = "reflection"
            reflection.append(d)

    # perfect 样本
    perfect = []
    with open(perfect_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("full_reasoning", "").strip(): continue
            d["type"] = "perfect"
            perfect.append(d)

    # 各自按 9:1 划分，保持比例一致
    random.seed(seed)
    random.shuffle(reflection)
    random.shuffle(perfect)

    r_split = int(len(reflection) * 0.9)
    p_split = int(len(perfect) * 0.9)

    train = reflection[:r_split] + perfect[:p_split]
    eval_ = reflection[r_split:] + perfect[p_split:]

    random.shuffle(train)
    random.shuffle(eval_)

    print(f"[Data] Reflection: {len(reflection)} | Perfect: {len(perfect)}")
    print(f"[Data] Train: {len(train)} | Eval: {len(eval_)}")
    return train, eval_


# ── 主流程 ────────────────────────────────────────────────────────
def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 数据
    train_raw, eval_raw = load_data(DATA_PATH, PERFECT_PATH)
    train_ds = Phase1Dataset(train_raw, tokenizer)
    eval_ds  = Phase1Dataset(eval_raw,  tokenizer)

    # 3. 模型 + LoRA
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False   # 防止 flash_attn + right padding 触发 eval 检查
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 4. 训练参数
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,   # 等效 batch_size=16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        logging_dir=LOG_DIR,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=SEED,
    )

    # 5. Trainer（附带 token-level accuracy）
    import numpy as np

    def preprocess_logits_for_metrics(logits, labels):
        # 只保留预测的 token id，避免存储完整 logits 占用大量显存
        return logits.argmax(dim=-1)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # labels 中 -100 是 mask 掉的部分（prefix + padding），不参与统计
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

    trainer.train()

    # 6. 格式合规率评测（训练结束后跑一次）
    eval_format_compliance(model, tokenizer, eval_raw, n=100)

    # 7. 保存
    save_path = Path(OUTPUT_DIR) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"[Done] Phase 1 saved → {save_path}")


if __name__ == "__main__":
    main()
