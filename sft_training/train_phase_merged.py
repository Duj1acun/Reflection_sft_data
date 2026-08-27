"""
Merged SFT: 三类样本在同一训练 run 里同时优化，消除灾难性遗忘。

样本类型：
  1. reflection_trigger : cut_point（prefix mask）→ reflection_text（loss）
     → Phase 1 目标：看到错误推理，触发反思

  2. post_reflection     : reflection_text（prefix mask）→ reasoning（loss）
     → Phase 2 目标：只凭反思文本，续写正确推理（不含错误上下文）

  3. perfect             : 无 prefix → full_reasoning（loss）
     → 正确推理时不触发反思，保持基础推理能力

相比分阶段训练的优势：
  - 三个目标的梯度在同一个 batch 内共存，天然无灾难性遗忘
  - 合规率预期更稳定，为 RL 提供更好的初始化

运行：
    CUDA_VISIBLE_DEVICES=1 python train_phase_merged.py
    CUDA_VISIBLE_DEVICES=1 python train_phase_merged.py outputs/phase_merged/checkpoint-xxx
"""

import json
import random
import re
import sys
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
from peft import LoraConfig, get_peft_model, TaskType

# ── 配置 ──────────────────────────────────────────────────────────
MODEL_ID     = "/hd1/models/Qwen2.5-Math-1.5B"
DATA_PATH    = "data/data/train_data/reasoning_outputs.jsonl"
PERFECT_PATH = "data/data/train_data/reflection_data_prepared_perfect.jsonl"
OUTPUT_DIR   = "outputs/phase_merged"
LOG_DIR      = "logs/phase_merged"
MAX_LEN      = 2048
SEED         = 42

SYSTEM_PROMPT = (
    "You are a math reasoning assistant. "
    "When you make an error during reasoning, "
    "use <reflection>...</reflection> to reflect on the mistake, "
    "then continue reasoning based on the reflection."
)


# ── Dataset ───────────────────────────────────────────────────────
class MergedDataset(Dataset):
    """
    三类样本：

    reflection_trigger:
        prefix（masked）= header + cut_point
        target（loss）  = reflection_text

    post_reflection:
        prefix（masked）= header + reflection_text
        target（loss）  = reasoning
        注：cut_point 不出现在上下文中，与推理时行为一致

    perfect:
        prefix（masked）= header
        target（loss）  = full_reasoning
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
            messages, tokenize=False, add_generation_prompt=True,
        )

        if d["type"] == "reflection_trigger":
            # Phase 1 目标：给定错误推理前缀，生成反思文本
            prefix_str = header_str + d["cut_point"].rstrip() + "\n"
            full_str   = prefix_str + d["reflection_text"] + tok.eos_token

        elif d["type"] == "post_reflection":
            # Phase 2 目标：只给反思文本，续写正确推理（无错误上下文）
            prefix_str = header_str + d["reflection_text"].rstrip() + "\n"
            full_str   = prefix_str + d["reasoning"] + tok.eos_token

        else:
            # perfect 样本：正常推理全部计 loss
            prefix_str = header_str
            full_str   = prefix_str + d["full_reasoning"] + tok.eos_token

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

        labels = input_ids.clone()
        prefix_len = min(len(prefix_ids), self.max_len)
        labels[:prefix_len]         = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


# ── 数据加载 ──────────────────────────────────────────────────────
def load_data(reflection_path, perfect_path, seed=SEED):
    """
    每条 reflection 记录同时生成两类样本：
      - reflection_trigger（Phase 1 目标）
      - post_reflection   （Phase 2 目标）
    两类样本共享同一条原始记录，保证数据量一致。
    """
    reflection = []
    with open(reflection_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("cut_point", "").strip():       continue
            if not d.get("reflection_text", "").strip(): continue
            if not d.get("reasoning", "").strip():       continue
            reflection.append(d)

    perfect = []
    with open(perfect_path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("full_reasoning", "").strip(): continue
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

    # 每条 reflection 记录扩展为两类样本
    def expand(records):
        out = []
        for d in records:
            out.append({**d, "type": "reflection_trigger"})
            out.append({**d, "type": "post_reflection"})
        return out

    train = expand(train_refl) + [{**d, "type": "perfect"} for d in train_perf]
    eval_ = expand(eval_refl)  + [{**d, "type": "perfect"} for d in eval_perf]

    random.shuffle(train)
    random.shuffle(eval_)

    n_trigger = sum(1 for d in train if d["type"] == "reflection_trigger")
    n_post    = sum(1 for d in train if d["type"] == "post_reflection")
    n_perfect = sum(1 for d in train if d["type"] == "perfect")

    print(f"[Data] reflection: {len(reflection)} | perfect: {len(perfect)}")
    print(f"[Data] Train: {len(train)} "
          f"(trigger={n_trigger}, post_refl={n_post}, perfect={n_perfect})")
    print(f"[Data] Eval:  {len(eval_)}")
    return train, eval_


# ── 合规率回调 ────────────────────────────────────────────────────
class ComplianceCallback(TrainerCallback):
    """
    每 every_steps 步评测两个指标：
      - reflection_trigger_rate : 给定 cut_point，能否触发 <reflection>
      - post_reflection_rate    : 给定 reflection_text，能否续写实质性推理
    """

    def __init__(self, eval_refl, tokenizer, log_path, n=100, every_steps=200):
        self.eval_refl   = eval_refl
        self.tokenizer   = tokenizer
        self.log_path    = log_path
        self.n           = n
        self.every_steps = every_steps

    def on_evaluate(self, args, state, control, model, **kwargs):
        if state.global_step % self.every_steps != 0:
            return

        model.eval()
        random.seed(SEED)
        samples = random.sample(self.eval_refl, min(self.n, len(self.eval_refl)))

        trigger_ok   = 0
        post_refl_ok = 0

        for d in samples:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": d["problem"]},
            ]
            header = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

            # ── 测试 1：reflection trigger ──────────────────────
            inp1 = self.tokenizer(
                header + d["cut_point"].rstrip() + "\n",
                return_tensors="pt", add_special_tokens=False,
                truncation=True, max_length=1600,
            )
            inp1 = {k: v.to(model.device) for k, v in inp1.items()}
            with torch.no_grad():
                out1 = model.generate(
                    **inp1, max_new_tokens=300,
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            gen1 = self.tokenizer.decode(
                out1[0][inp1["input_ids"].shape[1]:], skip_special_tokens=True,
            )
            if re.search(r"<reflection>[\s\S]+?</reflection>", gen1):
                trigger_ok += 1

            # ── 测试 2：post reflection 续写 ────────────────────
            inp2 = self.tokenizer(
                header + d["reflection_text"].rstrip() + "\n",
                return_tensors="pt", add_special_tokens=False,
                truncation=True, max_length=1600,
            )
            inp2 = {k: v.to(model.device) for k, v in inp2.items()}
            with torch.no_grad():
                out2 = model.generate(
                    **inp2, max_new_tokens=300,
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id,
                )
            gen2 = self.tokenizer.decode(
                out2[0][inp2["input_ids"].shape[1]:], skip_special_tokens=True,
            )
            # 续写内容有实质性长度即认为合规
            if len(gen2.strip()) > 30:
                post_refl_ok += 1

        n = len(samples)
        t_rate = trigger_ok / n
        p_rate = post_refl_ok / n
        msg = (
            f"[Step {state.global_step}] "
            f"trigger: {trigger_ok}/{n}={t_rate:.2%} | "
            f"post_refl: {post_refl_ok}/{n}={p_rate:.2%}"
        )
        print(f"\n{msg}")
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")
        state.log_history.append({
            "step":              state.global_step,
            "trigger_rate":      t_rate,
            "post_refl_rate":    p_rate,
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
    train_ds = MergedDataset(train_raw, tokenizer)
    eval_ds  = MergedDataset(eval_raw,  tokenizer)

    # 3. 模型 + LoRA（从基座重新训练）
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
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
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,   # 等效 batch_size=16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="tensorboard",
        logging_dir=LOG_DIR,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=SEED,
    )

    # 5. Trainer
    def preprocess_logits_for_metrics(logits, labels):
        return logits.argmax(dim=-1)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        mask    = labels != -100
        correct = (preds == labels) & mask
        return {"token_accuracy": float(correct.sum() / mask.sum())}

    eval_refl = [d for d in eval_raw if d["type"] == "reflection_trigger"]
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

    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    trainer.train(resume_from_checkpoint=ckpt)

    save_path = Path(OUTPUT_DIR) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"[Done] Merged phase saved → {save_path}")


if __name__ == "__main__":
    main()
