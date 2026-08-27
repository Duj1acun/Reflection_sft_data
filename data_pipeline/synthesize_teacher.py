from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from R_grpo_sft.data_pipeline.common import (
    THINK_RE,
    append_jsonl,
    extract_json_object,
    iter_jsonl,
    load_latest_by_id,
    render_reflection,
    resolve_cut_point,
    score_math,
)


TEACHER_SCHEMA = {
    "type": "object",
    "properties": {
        "cut_point": {"type": "string"},
        "first_error_span": {"type": "string"},
        "verified_states": {"type": "string"},
        "error_reason": {"type": "string"},
        "new_direction": {"type": "string"},
    },
    "required": [
        "cut_point",
        "first_error_span",
        "verified_states",
        "error_reason",
        "new_direction",
    ],
}


SYSTEM_PROMPT = """You are the expert teacher that constructs REFLECT+ Clean-Slate Reflection data.
Locate the first mathematically faulty step in a student's trajectory. Preserve only conclusions that are verified before that error. Return JSON only.

Rules:
1. cut_point must be an exact character-for-character prefix of STUDENT_TRAJECTORY and end immediately before the first faulty step.
2. first_error_span must be an exact contiguous quote from STUDENT_TRAJECTORY beginning at the first faulty step.
3. verified_states must contain only correct intermediate conclusions established before the error.
4. error_reason is one sentence diagnosing the first error.
5. new_direction is one sentence giving the corrected direction without revealing the reference answer unless it was already established before the error.
6. Do not solve the full problem and do not wrap the JSON in Markdown.
"""

CONTINUATION_SYSTEM_PROMPT = """You construct the Phase 2 continuation for REFLECT+.
Solve the problem using only the problem statement and the supplied structured reflection as reasoning state. The faulty student trajectory is intentionally unavailable.
Do not discuss the data construction task. Do not repeat or emit <reflection> tags. Continue the mathematical reasoning and finish with the final answer in \\boxed{}.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transform wrong student trajectories with the MiniMax-M3 API.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="MiniMax-M3")
    parser.add_argument("--endpoint", default="https://api.minimax.io/v1/text/chatcompletion_v2")
    parser.add_argument("--api-key-env", default="MINIMAX_API_KEY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retry-rejected", action="store_true")
    parser.add_argument("--use-json-schema", action="store_true")
    return parser.parse_args()


def user_prompt(row: dict[str, Any]) -> str:
    return (
        "PROBLEM:\n" + row["problem"] + "\n\n"
        "REFERENCE_ANSWER:\n" + row["answer"] + "\n\n"
        "STUDENT_TRAJECTORY:\n" + row["trajectory"]
    )


def post_api(args: argparse.Namespace, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        args.endpoint,
        data=encoded,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(args.retries):
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 >= args.retries:
                break
            time.sleep(min(30.0, (2**attempt) + random.random()))
    raise RuntimeError(f"MiniMax request failed after {args.retries} attempts: {last_error}")


def call_analysis(args: argparse.Namespace, api_key: str, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(row)},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.use_json_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reflect_plus_teacher", "schema": TEACHER_SCHEMA},
        }
    body = post_api(args, api_key, payload)
    message = body["choices"][0]["message"]
    return extract_json_object(message.get("content", "")), body.get("usage", {})


def call_clean_slate_continuation(
    args: argparse.Namespace,
    api_key: str,
    row: dict[str, Any],
    reflection: str,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": CONTINUATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "PROBLEM:\n" + row["problem"] + "\n\n"
                    "REFERENCE_ANSWER (for final-answer verification):\n" + row["answer"] + "\n\n"
                    "STRUCTURED_REFLECTION:\n" + reflection
                ),
            },
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    body = post_api(args, api_key, payload)
    message = body["choices"][0]["message"]
    continuation = THINK_RE.sub("", str(message.get("content", ""))).strip()
    return continuation, body.get("usage", {})


def transform(args: argparse.Namespace, api_key: str, row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": row["id"],
        "problem": row["problem"],
        "answer": row["answer"],
        "source": row.get("source", "unknown"),
        "domain": row.get("domain", []),
        "student_model": row.get("student_model", ""),
        "student_name": row.get("student_name", ""),
        "student_trajectory": row["trajectory"],
        "teacher_model": args.model,
        "status": "rejected",
        "rejection_reasons": [],
    }
    try:
        teacher, analysis_usage = call_analysis(args, api_key, row)
        result["teacher_fields"] = teacher
        cut_point, cut_point_source = resolve_cut_point(row["trajectory"], teacher)
        verified = str(teacher.get("verified_states", "")).strip()
        error = str(teacher.get("error_reason", "")).strip()
        direction = str(teacher.get("new_direction", "")).strip()
        reasons = result["rejection_reasons"]
        if not cut_point:
            reasons.append("cut_point_is_not_an_exact_student_prefix")
        if not verified:
            reasons.append("missing_verified_states")
        if not error:
            reasons.append("missing_error_reason")
        if not direction:
            reasons.append("missing_new_direction")
        reflection = render_reflection(verified, error, direction) if verified and error and direction else ""
        continuation = ""
        continuation_usage: dict[str, Any] = {}
        if cut_point and reflection:
            continuation, continuation_usage = call_clean_slate_continuation(
                args, api_key, row, reflection
            )
        result["teacher_usage"] = {
            "analysis": analysis_usage,
            "clean_slate_continuation": continuation_usage,
        }
        if not continuation:
            reasons.append("missing_clean_slate_continuation")
        if "<reflection" in continuation.lower():
            reasons.append("continuation_contains_reflection_markup")
        corrected_score = score_math(continuation, row["answer"]) if continuation else 0.0
        if corrected_score <= 0.5:
            reasons.append("corrected_continuation_failed_math_verifier")
        result.update(
            {
                "cut_point": cut_point,
                "cut_point_source": cut_point_source,
                "verified_states": verified,
                "error_reason": error,
                "new_direction": direction,
                "reflection_text": reflection,
                "reasoning": continuation,
                "corrected_score": corrected_score,
            }
        )
        if not reasons:
            result["status"] = "accepted"
    except Exception as exc:  # preserve failures for audit and resumable retries
        result["rejection_reasons"].append(f"teacher_api_or_parse_error:{type(exc).__name__}:{exc}")
    return result


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key in environment variable {args.api_key_env}.")

    previous = load_latest_by_id(args.output)
    if args.retry_rejected:
        done = {row_id for row_id, row in previous.items() if row.get("status") == "accepted"}
    else:
        done = set(previous)
    rows = [row for row in iter_jsonl(args.input) if not row.get("is_correct") and row["id"] not in done]
    if args.limit > 0:
        rows = rows[: args.limit]

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    accepted = 0
    rejected = 0
    with destination.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(transform, args, api_key, row): row["id"] for row in rows}
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            with lock:
                append_jsonl(stream, result)
            if result["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1
            if completed % 20 == 0 or completed == len(rows):
                print(f"[teacher] {completed}/{len(rows)} accepted={accepted} rejected={rejected}")
    print(f"[teacher] output: {destination}")


if __name__ == "__main__":
    main()
