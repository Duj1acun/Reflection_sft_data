"""
Phase 2 SFT: 在 Phase 1 基础上，训练模型基于反思文本续推得出正确答案。

混合三类样本防止灾难性遗忘：
  1. phase2_reflection : reflection_text（prefix）→ reasoning（loss）  ← 主目标
  2. phase1_replay     : cut_point（prefix）→ reflection_text（loss）  ← 回放 Phase 1
  3. perfect           : 无 prefix → full_reasoning（loss）            ← 保持正常推理

Assistant 输出格式:
    {reflection_text}  <- prefix，不计 loss
    {reasoning}        <- 计 loss

运行:
    python train_phase2.py
"""

import json
import random
import re
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import PeftModel, LoraConfig, get_peft_model, TaskType

# ── 配置 ──────────────────────────────────────────────────────────
MODEL_ID      = "/ssd/data/wangruxin/hf_cache/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
PHASE1_CKPT   = "outputs/qwen25_3b_instruct/phase1/final"
DATA_PATH     = "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reasoning_outputs.jsonl"
PERFECT_PATH  = "/ssd/data/wangruxin/R_grpo_sft/sft_training/data/data/train_data/reflection_data_prepared_perfect.jsonl"
OUTPUT_DIR    = "outputs/qwen25_3b_instruct/phase2"
LOG_DIR       = "logs/qwen25_3b_instruct/phase2"
MAX_LEN       = 2048
SEED          = 42
REPLAY_RATIO  = 0.3   # Phase 1 回放样本占 phase2_reflection 训练集的比例

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


# ── Dataset ───────────────────────────────────────────────────────
class Phase2Dataset(Dataset):
    """
    三类样本：
      reflection      : prefix = header + reflection_text，target = reasoning
      phase1_replay   : prefix = header + cut_point，      target = reflection_text
      perfect         : prefix = header，                  target = full_reasoning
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
        header_str = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if d["type"] == "reflection":
            # Phase 2 主目标：给定反思文本，续写正确推理
            prefix_str = header_str + d["reflection_text"].rstrip() + "\n"
            full_str   = prefix_str + d["reasoning"] + tok.eos_token
        elif d["type"] == "phase1_replay":
            # Phase 1 回放：给定错误推理前缀，生成反思文本（防灾难性遗忘）
            prefix_str = header_str + d["cut_point"].rstrip() + "\n"
            full_str   = prefix_str + d["reflection_text"] + tok.eos_token
        else:
            # perfect 样本：无 prefix mask，全部计 loss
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

        # ── 构造 labels：prefix 部分置 -100 ──────────────────────
        labels     = input_ids.clone()
        prefix_len = min(len(prefix_ids), self.max_len)
        labels[:prefix_len]          = -100   # mask reflection prefix
        labels[attention_mask == 0]  = -100   # mask padding

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


# ── 数据加载（与 Phase 1 相同 seed，保证 train/eval 划分一致）───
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

    train_refl = reflection[:r_split]
    eval_refl  = reflection[r_split:]
    train_perf = perfect[:p_split]
    eval_perf  = perfect[p_split:]

    # Phase 1 回放样本：复用同一批 records，仅改 type，从 train/eval 各自采样
    n_replay_train = int(len(train_refl) * REPLAY_RATIO)
    n_replay_eval  = int(len(eval_refl)  * REPLAY_RATIO)

    train_replay_pool = [dict(d, type="phase1_replay") for d in train_refl]
    eval_replay_pool  = [dict(d, type="phase1_replay") for d in eval_refl]
    random.shuffle(train_replay_pool)
    random.shuffle(eval_replay_pool)
    train_replay = train_replay_pool[:n_replay_train]
    eval_replay  = eval_replay_pool[:n_replay_eval]

    train = train_refl + train_perf + train_replay
    eval_ = eval_refl  + eval_perf  + eval_replay

    random.shuffle(train)
    random.shuffle(eval_)

    print(f"[Data] Reflection: {len(reflection)} | Perfect: {len(perfect)}")
    print(f"[Data] Train: {len(train)} "
          f"(p2_refl={len(train_refl)}, perfect={len(train_perf)}, p1_replay={len(train_replay)})")
    print(f"[Data] Eval:  {len(eval_)} "
          f"(p2_refl={len(eval_refl)}, perfect={len(eval_perf)}, p1_replay={len(eval_replay)})")
    return train, eval_


# ── Phase 1 合规率回调 ────────────────────────────────────────────
class ComplianceCallback(TrainerCallback):
    """
    每隔 EVAL_STEPS 步在 eval_refl 上抽样检查 Phase 1 合规率：
    给定 cut_point 前缀，模型能否仍然生成完整 <reflection>...</reflection>。
    结果写入 tensorboard（log_history）和日志文件。
    """

    def __init__(self, eval_refl, tokenizer, log_path, n=50, every_steps=200):
        self.eval_refl  = eval_refl
        self.tokenizer  = tokenizer
        self.log_path   = log_path
        self.n          = n
        self.every_steps = every_steps

    def on_evaluate(self, args, state, control, model, **kwargs):
        if state.global_step % self.every_steps != 0:
            return

        model.eval()
        random.seed(SEED)
        samples = random.sample(self.eval_refl, min(self.n, len(self.eval_refl)))

        compliant = 0
        for d in samples:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": d["problem"]},
            ]
            input_str = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            input_str += d["cut_point"].rstrip() + "\n"

            inputs = self.tokenizer(
                input_str, return_tensors="pt",
                add_special_tokens=False, truncation=True, max_length=1800,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=200,
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            generated = self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            if re.search(r"<reflection>[\s\S]+?</reflection>", generated):
                compliant += 1

        rate = compliant / len(samples)
        msg = f"[Step {state.global_step}] p1_compliance: {compliant}/{len(samples)} = {rate:.2%}"
        print(f"\n{msg}")
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

        # 写入 trainer log_history 供 tensorboard 读取
        state.log_history.append({
            "step": state.global_step,
            "p1_compliance": rate,
        })
        model.train()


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
    train_ds = Phase2Dataset(train_raw, tokenizer)
    eval_ds  = Phase2Dataset(eval_raw,  tokenizer)

    # 3. 加载 Phase 1 的 LoRA 权重继续训练
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(
        base_model,
        PHASE1_CKPT,
        is_trainable=True,   # 继续训练，不 freeze
    )
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # 4. 训练参数（lr 比 Phase 1 更小，防止覆盖已学到的反思格式）
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,   # 等效 batch_size=16
        learning_rate=5e-5,              # Phase 1 的 1/4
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

    # 5. Trainer（含 token accuracy + Phase 1 合规率回调）
    def preprocess_logits_for_metrics(logits, labels):
        return logits.argmax(dim=-1)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        mask    = labels != -100
        correct = (preds == labels) & mask
        return {"token_accuracy": float(correct.sum() / mask.sum())}

    eval_refl = [d for d in eval_raw if d["type"] == "reflection"]
    compliance_cb = ComplianceCallback(
        eval_refl   = eval_refl,
        tokenizer   = tokenizer,
        log_path    = Path(LOG_DIR) / "compliance.log",
        n           = 100,
        every_steps = 200,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[compliance_cb],
    )

    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    trainer.train(resume_from_checkpoint=ckpt)

    # 6. 保存
    save_path = Path(OUTPUT_DIR) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"[Done] Phase 2 saved → {save_path}")


if __name__ == "__main__":
    main()
