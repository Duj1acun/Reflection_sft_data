"""
Phase-1 screen for the Qwen2.5-3B sweep (3B variant of eval_compliance_all.py).

For every checkpoint under CKPT_DIR (default outputs/qwen25_3b_instruct/phase1_sweep)
run the SAME eval_format_compliance as train_phase1.py, then pick the best phase-1
checkpoint by the approved PROXY rule:

  best = argmax(format_compliance)  RESTRICTED to checkpoints whose eval_loss is
         within EVAL_LOSS_REL_TOL of the minimum eval_loss (the pre-overfit basin)

i.e. drop the over-fit tail by eval_loss, then among the well-generalising
checkpoints take the one that best preserves the <reflection> format. The chosen
adapter is copied to BEST_DIR (default .../phase1_sweep/best). The canonical
outputs/qwen25_3b_instruct/phase1/final is NEVER touched.

eval_loss per step is read from the largest checkpoint's trainer_state.json
log_history (written by train_phase1_extend.py). If no eval_loss info is found,
falls back to pure max-compliance with a warning.

Run:
    python -u eval_compliance_all_qwen3b.py
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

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
CKPT_DIR = os.environ.get("CKPT_DIR", "outputs/qwen25_3b_instruct/phase1_sweep")
BEST_DIR = os.environ.get("BEST_DIR", "outputs/qwen25_3b_instruct/phase1_sweep/best")
SUMMARY_PATH = os.environ.get(
    "SUMMARY_PATH", "logs/qwen25_3b_phase1_sweep/phase1_screen_summary.json"
)
SEED = int(os.environ.get("SEED", "42"))
COMPLIANCE_N = int(os.environ.get("COMPLIANCE_N", "100"))
EVAL_LOSS_REL_TOL = float(os.environ.get("EVAL_LOSS_REL_TOL", "0.02"))
ATTN_IMPLEMENTATION = os.environ.get("ATTN_IMPLEMENTATION", "flash_attention_2")


def load_base():
    """Load the base model, gracefully falling back if flash-attn is unavailable."""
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
        print(f"[Model] attn_implementation={ATTN_IMPLEMENTATION} failed; retrying without it.")
        kwargs.pop("attn_implementation", None)
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)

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

    reflection_samples = [d for d in samples if d.get("type") == "reflection"]
    print(f"  Evaluating on {len(reflection_samples)} reflection samples (from {len(samples)} total)")

    compliant = 0
    truncated = 0
    missing = 0
    for i, d in enumerate(reflection_samples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": d["problem"]},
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

        has_open = "<reflection>" in generated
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
    rate = compliant / n if n else 0.0
    print(f"  ✓ full compliant : {compliant}/{n} = {rate:.2%}")
    print(f"  ~ truncated      : {truncated}/{n}")
    print(f"  ✗ missing        : {missing}/{n}")
    model.train()
    return rate


def checkpoint_step(p: Path) -> int:
    try:
        return int(p.name.split("-")[1])
    except (IndexError, ValueError):
        return -1


def load_eval_loss_by_step(ckpts: list[Path]) -> dict[int, float]:
    """Read step -> eval_loss from the largest checkpoint's trainer_state.json."""
    for ckpt in sorted(ckpts, key=checkpoint_step, reverse=True):
        ts = ckpt / "trainer_state.json"
        if not ts.is_file():
            continue
        try:
            hist = json.load(open(ts, encoding="utf-8")).get("log_history", [])
        except (json.JSONDecodeError, OSError):
            continue
        by_step = {}
        for e in hist:
            if "eval_loss" in e and "step" in e:
                by_step[int(e["step"])] = float(e["eval_loss"])
        if by_step:
            return by_step
    return {}


def main():
    Path(SUMMARY_PATH).parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    eval_raw = load_eval_data()
    print(f"Eval set: {len(eval_raw)} samples "
          f"({sum(1 for d in eval_raw if d['type']=='reflection')} reflection, "
          f"{sum(1 for d in eval_raw if d['type']=='perfect')} perfect)\n")

    ckpts = sorted(
        [p for p in Path(CKPT_DIR).iterdir() if p.name.startswith("checkpoint-")],
        key=checkpoint_step,
    )
    if not ckpts:
        raise SystemExit(f"[ERROR] No checkpoint-* under {CKPT_DIR}")
    print(f"Found checkpoints: {[c.name for c in ckpts]}\n")

    eval_loss_by_step = load_eval_loss_by_step(ckpts)
    if eval_loss_by_step:
        min_loss = min(eval_loss_by_step.values())
        loss_cap = min_loss * (1.0 + EVAL_LOSS_REL_TOL)
        print(f"[eval_loss] min={min_loss:.4f} cap(+{EVAL_LOSS_REL_TOL:.0%})={loss_cap:.4f} "
              f"from {len(eval_loss_by_step)} eval points\n")
    else:
        min_loss = loss_cap = None
        print("[WARN] No eval_loss found in trainer_state.json; "
              "falling back to pure max-compliance over ALL checkpoints.\n")

    rows = []
    for ckpt in ckpts:
        step = checkpoint_step(ckpt)
        print(f"=== Evaluating {ckpt.name} ===")
        base_model = load_base()
        base_model.config.use_cache = False
        model = PeftModel.from_pretrained(base_model, str(ckpt), is_trainable=False)
        model.eval()

        rate = eval_format_compliance(model, tokenizer, eval_raw, n=COMPLIANCE_N)

        el = eval_loss_by_step.get(step)
        in_window = (loss_cap is None) or (el is not None and el <= loss_cap)
        rows.append({
            "checkpoint": ckpt.name,
            "step": step,
            "path": str(ckpt),
            "eval_loss": el,
            "compliance": rate,
            "in_preoverfit_window": bool(in_window),
        })
        print()

        del model, base_model
        torch.cuda.empty_cache()

    # ── 选点：pre-overfit 窗口内 compliance 最高；窗口空则全局兜底 ──
    in_win = [r for r in rows if r["in_preoverfit_window"]]
    pool = in_win if in_win else rows
    if not in_win and loss_cap is not None:
        print("[WARN] eval_loss window empty; falling back to global max-compliance.")
    best = max(pool, key=lambda r: (r["compliance"], -(r["step"])))
    for r in rows:
        r["chosen"] = (r["checkpoint"] == best["checkpoint"])

    print("=== Summary (step | eval_loss | compliance | in_window) ===")
    for r in rows:
        el = f"{r['eval_loss']:.4f}" if r["eval_loss"] is not None else "  n/a "
        mark = " ← BEST" if r["chosen"] else ("  (window)" if r["in_preoverfit_window"] else "")
        print(f"  {r['checkpoint']:>16} | {el} | {r['compliance']:.2%} | "
              f"{'Y' if r['in_preoverfit_window'] else 'n'}{mark}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "model_id": MODEL_ID,
            "ckpt_dir": CKPT_DIR,
            "eval_loss_rel_tol": EVAL_LOSS_REL_TOL,
            "min_eval_loss": min_loss,
            "eval_loss_cap": loss_cap,
            "best": best,
            "rows": rows,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[Summary] → {SUMMARY_PATH}")

    best_src = Path(best["path"])
    best_dst = Path(BEST_DIR)
    if best_dst.exists():
        shutil.rmtree(best_dst)
    shutil.copytree(best_src, best_dst)
    tokenizer.save_pretrained(str(best_dst))
    print(f"[Done] Best phase1 = {best['checkpoint']} "
          f"(compliance={best['compliance']:.2%}, eval_loss={best['eval_loss']}) "
          f"→ {best_dst}")


if __name__ == "__main__":
    main()
