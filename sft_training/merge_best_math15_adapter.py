"""
Copy the best MATH500-selected adapter and merge it into a full HF model.

Default input:
    logs/math500_phase2_math15_eval/best_checkpoint.json

Default outputs:
    outputs/phase2_math15_extend_from_ckpt1200/best
    outputs/phase2_math15_extend_from_ckpt1200/best_merged_hf
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "/ssd/data/wangruxin/Qwen2.5-Math-1.5B")
DEFAULT_BEST_JSON = "logs/math500_phase2_math15_eval/best_checkpoint.json"
DEFAULT_OUTPUT_ROOT = "outputs/phase2_math15_extend_from_ckpt1200"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-json", default=DEFAULT_BEST_JSON)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--best-dir", default="")
    parser.add_argument("--merged-dir", default="")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--merge-dtype", choices=["float32", "bfloat16"], default=os.environ.get("MERGE_DTYPE", "float32"))
    return parser.parse_args()


def patch_adapter_config(adapter_dir: Path, base_model: str):
    config_path = adapter_dir / "adapter_config.json"
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    config["base_model_name_or_path"] = base_model
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")


def copy_best_adapter(src: Path, dst: Path, base_model: str, overwrite: bool):
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} already exists; pass --overwrite to replace it.")
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.save_pretrained(str(dst))
    patch_adapter_config(dst, base_model)


def merge_adapter(base_model: str, adapter_dir: Path, merged_dir: Path, overwrite: bool, dtype_name: str):
    if merged_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{merged_dir} already exists; pass --overwrite to replace it.")
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    model.save_pretrained(str(merged_dir), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
    tokenizer.save_pretrained(str(merged_dir))


def main():
    args = parse_args()
    best_json = Path(args.best_json)
    if not best_json.exists():
        raise FileNotFoundError(best_json)

    with open(best_json, encoding="utf-8") as f:
        best = json.load(f)
    src = Path(best["checkpoint_path"])
    if not src.exists():
        raise FileNotFoundError(src)

    output_root = Path(args.output_root)
    best_dir = Path(args.best_dir) if args.best_dir else output_root / "best"
    merged_dir = Path(args.merged_dir) if args.merged_dir else output_root / "best_merged_hf"

    print(f"[Best] tag={best['checkpoint_tag']} acc={best['accuracy']:.2%}")
    print(f"[Best] source={src}")
    print(f"[Copy] {best_dir}")
    copy_best_adapter(src, best_dir, args.base_model, args.overwrite)

    meta_path = output_root / "best_checkpoint.json"
    output_root.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[Meta] {meta_path}")

    if args.skip_merge:
        print("[Merge] skipped")
        return

    print(f"[Merge] {merged_dir}")
    merge_adapter(args.base_model, best_dir, merged_dir, args.overwrite, args.merge_dtype)
    print(f"[Done] merged model saved to {merged_dir}")


if __name__ == "__main__":
    main()
