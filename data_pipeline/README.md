# REFLECT+ cold-start data pipeline

This directory reconstructs the missing Phase 1/2 data transformation described
in REFLECT+ Section 3.2 and Appendix C. It produces the exact JSONL filenames
consumed by the existing SFT scripts:

- `reasoning_outputs.jsonl`: `problem`, `cut_point`, `reflection_text`, `reasoning`.
- `reflection_data_prepared_perfect.jsonl`: `problem`, `full_reasoning`.

Extra provenance fields are retained for audit and ignored by the current SFT
Dataset classes.

## Paper-aligned stages

1. Select a deterministic hard source pool from
   `SynthLabsAI/Big-Math-RL-Verified`.
2. Sample one student trajectory per problem at temperature 0.5.
3. Score it with the repository's training-time math verifier.
4. Keep verified correct trajectories as perfect direct-solving examples.
5. Send incorrect trajectories to MiniMax-M3. The first API call identifies the
   faulty step and returns `cut_point`, `verified_states`, `error_reason`, and
   `new_direction`. A second, independent API call receives only the problem,
   reference answer, and rendered reflection and produces the clean-slate
   corrected continuation. The faulty trajectory is absent from this call.
6. Render the fixed paper template:

   ```text
   <reflection>
   So far I have: {verified_states}.
   However, {error_reason}. {new_direction}.
   </reflection>
   ```

7. Reject records whose cut point is not an exact student-prefix, whose
   reflection is malformed, or whose corrected continuation fails the math
   verifier.
8. Select up to 7,632 reflective and 2,057 perfect instances and write a
   checksum manifest.

The paper does not publish the numerical definition of its Big-Math "hard
split". The configs expose `HARD_MAX_SOLVE_RATE` and default it to 0.5 as an
operational choice. Record the chosen value in the experiment report. It must
not be described as the unpublished original threshold.

Within the configured hard pool, rows are shuffled with seed 42 before applying
`SOURCE_LIMIT`; this avoids silently selecting only the extreme lowest
solve-rate tail. Correct rollouts terminated by the length cap are excluded from
the perfect subset.

## MiniMax-M3 setup

The official endpoint and model name are used by default:

```bash
export MINIMAX_API_KEY="..."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
pip install -e '.[math,vllm]'
```

The default parser requests JSON in the prompt and validates it locally.
`MINIMAX_USE_JSON_SCHEMA=1` adds `response_format`; leave it disabled until the
specific M3 account/endpoint is confirmed to support structured output.

## Smoke test

Use an offline source JSONL or let `datasets` download Big-Math. Set a small
limit before spending API credits:

```bash
export MINIMAX_API_KEY="..."
export PIPELINE_LIMIT=20
export STRICT_QUOTAS=0
bash R_grpo_sft/data_pipeline/run_pipeline.sh \
  R_grpo_sft/data_pipeline/configs/qwen25_math_1_5b.env
```

Inspect:

```text
00_source/big_math_hard.jsonl
01_student/<student>.jsonl
02_teacher/<student>__minimax_m3.jsonl
03_sft/reasoning_outputs.jsonl
03_sft/reflection_data_prepared_perfect.jsonl
03_sft/manifest.json
03_sft/validation_report.json
```

The first three files are append-only/resumable. Accepted teacher rows are not
called again. Set `RETRY_REJECTED=1` to retry rejected rows; the latest record
for each ID wins during finalization.

## Full runs

```bash
unset PIPELINE_LIMIT
export STRICT_QUOTAS=1

bash R_grpo_sft/data_pipeline/run_pipeline.sh \
  R_grpo_sft/data_pipeline/configs/qwen25_math_1_5b.env

bash R_grpo_sft/data_pipeline/run_pipeline.sh \
  R_grpo_sft/data_pipeline/configs/qwen25_math_7b.env

bash R_grpo_sft/data_pipeline/run_pipeline.sh \
  R_grpo_sft/data_pipeline/configs/qwen3_4b.env
```

The 7B and 4B students are expected to have different correct/error rates. Scan
enough source rows to satisfy both quotas; increase `SOURCE_LIMIT` when strict
quota construction reports a shortage and set `REBUILD_SOURCE=1` to regenerate
the normalized source pool. The final count is held constant across students
even though their underlying errors differ.

For evaluation decontamination, provide comma-separated local JSONL files:

```bash
export HELDOUT_JSONL="/data/math500.jsonl,/data/gsm8k_test.jsonl,/data/amc23.jsonl"
```

## Training integration

Point both existing SFT scripts at the generated files:

```bash
DATA_PATH=".../03_sft/reasoning_outputs.jsonl" \
PERFECT_PATH=".../03_sft/reflection_data_prepared_perfect.jsonl" \
MODEL_ID="Qwen/Qwen2.5-Math-7B" \
python R_grpo_sft/sft_training/train_phase1_extend.py
```

Phase 2 uses the same two files plus the model-specific Phase 1 adapter.
