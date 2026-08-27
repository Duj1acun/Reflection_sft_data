"""
从四个 OOD 数据集抽样，统一格式保存为 JSONL。

数据集：
  1. GPQA Diamond    — 博士级科学题（物理/化学/生物），198条全量
  2. MedQA (USMLE)   — 医学执照考试，抽200条
  3. BBH（逻辑推理）  — BIG-Bench Hard 多子集混合，抽200条
  4. OlympiadBench   — 竞赛理科（纯文本），抽200条

字段：
  dataset  : 数据集名称
  subject  : 子类/科目
  problem  : 题目文本（含选项）
  answer   : 正确答案

输出：data/data/ood_eval/ood_hard.jsonl
"""

import json
import random
from pathlib import Path
from datasets import load_dataset

SEED = 42
N    = 200
OUT  = "data/data/ood_eval/ood_hard.jsonl"

ABCD = ["A", "B", "C", "D"]

BBH_SUBSETS = [
    "causal_judgement", "date_understanding", "formal_fallacies",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "navigate", "web_of_lies", "sports_understanding",
    "reasoning_about_colored_objects", "penguins_in_a_table",
]


def load_gpqa(seed):
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    out = []
    for d in ds:
        q    = d["Question"]
        opts = [
            d["Correct Answer"],
            d["Incorrect Answer 1"],
            d["Incorrect Answer 2"],
            d["Incorrect Answer 3"],
        ]
        # 固定随机打乱选项顺序，记录正确答案位置
        rng = random.Random(seed + hash(q) % 10000)
        indices = list(range(4))
        rng.shuffle(indices)
        shuffled = [opts[i] for i in indices]
        correct_label = ABCD[indices.index(0)]  # opts[0] 是正确答案
        choices_str = "\n".join(f"{ABCD[i]}. {opt}" for i, opt in enumerate(shuffled))
        out.append({
            "dataset": "GPQA_Diamond",
            "subject": d.get("High-level domain", ""),
            "problem": f"{q}\n{choices_str}",
            "answer":  correct_label,
        })
    print(f"[GPQA Diamond] {len(out)} samples (full dataset)")
    return out


def load_medqa(n, seed):
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    random.seed(seed)
    idxs = random.sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idxs:
        d = ds[i]
        opts = d["options"]
        choices_str = "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))
        out.append({
            "dataset": "MedQA_USMLE",
            "subject": d.get("meta_info", ""),
            "problem": f"{d['question']}\n{choices_str}",
            "answer":  d["answer_idx"],
        })
    print(f"[MedQA USMLE] {len(out)} samples")
    return out


def load_bbh(n, seed):
    all_samples = []
    for sub in BBH_SUBSETS:
        try:
            ds = load_dataset("lukaemon/bbh", sub, split="test")
            for d in ds:
                all_samples.append({
                    "dataset": "BBH",
                    "subject": sub,
                    "problem": d["input"],
                    "answer":  d["target"],
                })
        except Exception as e:
            print(f"  BBH/{sub} skip: {e}")
    random.seed(seed)
    samples = random.sample(all_samples, min(n, len(all_samples)))
    print(f"[BBH] {len(samples)} samples from {len(all_samples)} total ({len(BBH_SUBSETS)} subsets)")
    return samples


def load_olympiad(n, seed):
    ds = load_dataset("lmms-lab/OlympiadBench", split="test_en")
    text_only = [d for d in ds if not d.get("images")]
    random.seed(seed)
    samples = random.sample(text_only, min(n, len(text_only)))
    out = []
    for d in samples:
        q = d["question"]
        if d.get("context"):
            q = d["context"] + "\n\n" + q
        ans = d.get("final_answer")
        if isinstance(ans, list):
            ans = "; ".join(str(a) for a in ans)
        out.append({
            "dataset": "OlympiadBench",
            "subject": d.get("subfield", ""),
            "problem": q,
            "answer":  str(ans) if ans is not None else "",
        })
    print(f"[OlympiadBench] {len(out)} text-only samples")
    return out


def main():
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)

    gpqa     = load_gpqa(SEED)
    medqa    = load_medqa(N, SEED)
    bbh      = load_bbh(N, SEED)
    olympiad = load_olympiad(N, SEED)

    all_data = gpqa + medqa + bbh + olympiad
    with open(OUT, "w") as f:
        for d in all_data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"\n[Done] {len(all_data)} samples → {OUT}")
    print(f"  GPQA Diamond  : {len(gpqa)}")
    print(f"  MedQA USMLE   : {len(medqa)}")
    print(f"  BBH           : {len(bbh)}")
    print(f"  OlympiadBench : {len(olympiad)}")


if __name__ == "__main__":
    main()
