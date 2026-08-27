from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator


REFLECTION_RE = re.compile(
    r"<reflection>\s*So far I have:\s*(.*?)\s*However,\s*(.*?)\s*</reflection>",
    re.IGNORECASE | re.DOTALL,
)
THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_MATH_SCORE_FUNCTION = None


def stable_id(problem: str, answer: str) -> str:
    payload = (problem.strip() + "\n\0\n" + answer.strip()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def problem_id(problem: str) -> str:
    normalized = re.sub(r"\s+", " ", problem).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            yield value


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_latest_by_id(path: str | Path) -> dict[str, dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(source):
        row_id = str(row.get("id", ""))
        if row_id:
            latest[row_id] = row
    return latest


def append_jsonl(stream, row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_field(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def render_reflection(verified_states: str, error_reason: str, new_direction: str) -> str:
    verified = clean_field(verified_states).rstrip(". ")
    error = clean_field(error_reason).rstrip(". ")
    direction = clean_field(new_direction).rstrip(". ")
    return (
        "<reflection>\n"
        f"So far I have: {verified}.\n"
        f"However, {error}. {direction}.\n"
        "</reflection>"
    )


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = THINK_RE.sub("", text or "").strip()
    cleaned = FENCE_RE.sub("", cleaned).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("teacher response contains no JSON object")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                value = json.loads(cleaned[start : index + 1])
                if not isinstance(value, dict):
                    raise ValueError("teacher JSON is not an object")
                return value
    raise ValueError("teacher response contains an incomplete JSON object")


def resolve_cut_point(trajectory: str, teacher: dict[str, Any]) -> tuple[str, str]:
    proposed = str(teacher.get("cut_point", "")).rstrip()
    if proposed and trajectory.startswith(proposed):
        return proposed, "teacher_cut_point"

    error_span = str(teacher.get("first_error_span", "")).strip()
    if error_span:
        position = trajectory.find(error_span)
        if position >= 0:
            cut_point = trajectory[:position].rstrip()
            if cut_point:
                return cut_point, "derived_from_first_error_span"
    return "", "unresolved"


def score_math(generated: str, ground_truth: str) -> float:
    global _MATH_SCORE_FUNCTION
    if _MATH_SCORE_FUNCTION is None:
        score_path = Path(__file__).resolve().parents[2] / "rgrpo" / "math_score_light.py"
        spec = importlib.util.spec_from_file_location("_reflect_plus_math_score_light", score_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load math scorer from {score_path}")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Math verification dependencies are missing. Install the repository math extra "
                "with `pip install -e '.[math]'` (and ensure sympy is available)."
            ) from exc
        _MATH_SCORE_FUNCTION = module.compute_math_score
    return float(_MATH_SCORE_FUNCTION(generated=generated, ground_truth=ground_truth))


def model_family(model_name: str, requested: str) -> str:
    if requested != "auto":
        return requested
    lowered = model_name.lower()
    if "qwen3" in lowered:
        return "qwen3"
    if "qwen" in lowered:
        return "qwen2"
    return "generic"


def apply_student_chat_template(tokenizer, problem: str, family: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a mathematical reasoning expert. Solve the problem step by step "
                "and put the final answer in \\boxed{}."
            ),
        },
        {"role": "user", "content": problem},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if family == "qwen3":
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)
