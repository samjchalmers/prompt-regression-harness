from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore


POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "love", "best", "wonderful",
    "fantastic", "awesome", "delight", "happy", "enjoy", "perfect", "brilliant",
    "beautiful", "winning", "success", "gain", "boost", "exciting",
}
NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "hate", "worst", "horrible", "poor", "sad",
    "angry", "fail", "failure", "broken", "disappoint", "ugly", "loss",
    "boring", "annoying", "problem", "wrong", "sucks",
}


@dataclass
class AssertionOutcome:
    type: str
    config: dict[str, Any]
    passed: bool
    detail: str


def evaluate(response: str, assertions: list[dict[str, Any]]) -> list[AssertionOutcome]:
    results: list[AssertionOutcome] = []
    for raw in assertions:
        if not raw:
            continue
        a_type, value = next(iter(raw.items()))
        cfg = {a_type: value}
        try:
            passed, detail = _dispatch(a_type, value, response)
        except Exception as e:
            passed, detail = False, f"assertion error: {e}"
        results.append(AssertionOutcome(type=a_type, config=cfg, passed=passed, detail=detail))
    return results


def _dispatch(a_type: str, value: Any, response: str) -> tuple[bool, str]:
    text = response or ""
    lower = text.lower()

    if a_type == "max_length":
        limit = int(value)
        ok = len(text) <= limit
        return ok, f"length {len(text)} <= {limit}" if ok else f"length {len(text)} > {limit}"

    if a_type == "min_length":
        limit = int(value)
        ok = len(text) >= limit
        return ok, f"length {len(text)} >= {limit}" if ok else f"length {len(text)} < {limit}"

    if a_type == "contains_any":
        needles = [str(n).lower() for n in value]
        found = [n for n in needles if n in lower]
        ok = bool(found)
        return ok, f"matched: {found}" if ok else f"none of {needles} found"

    if a_type == "contains_all":
        needles = [str(n).lower() for n in value]
        missing = [n for n in needles if n not in lower]
        ok = not missing
        return ok, "all found" if ok else f"missing: {missing}"

    if a_type == "not_contains":
        needles = [str(n).lower() for n in value]
        hit = [n for n in needles if n in lower]
        ok = not hit
        return ok, "clean" if ok else f"forbidden present: {hit}"

    if a_type == "matches_regex":
        pattern = re.compile(str(value), re.MULTILINE | re.DOTALL)
        ok = bool(pattern.search(text))
        return ok, "regex matched" if ok else f"regex {value!r} did not match"

    if a_type == "json_valid":
        expected = bool(value) if value is not None else True
        try:
            json.loads(text)
            valid = True
        except Exception as e:
            valid = False
            reason = str(e)
        else:
            reason = "parsed"
        ok = valid is expected
        return ok, f"json_valid={valid} ({reason})"

    if a_type == "json_schema":
        if Draft202012Validator is None:
            return False, "jsonschema not installed"
        schema_path = Path(str(value))
        if not schema_path.exists():
            return False, f"schema file not found: {schema_path}"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        try:
            instance = json.loads(text)
        except Exception as e:
            return False, f"response not JSON: {e}"
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(instance), key=lambda e: e.path)
        if not errors:
            return True, "schema ok"
        return False, "; ".join(e.message for e in errors[:3])

    if a_type == "sentiment":
        expected = str(value).lower()
        tokens = re.findall(r"[a-zA-Z']+", lower)
        pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
        neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
        if pos > neg:
            detected = "positive"
        elif neg > pos:
            detected = "negative"
        else:
            detected = "neutral"
        ok = detected == expected
        return ok, f"detected={detected} (pos={pos}, neg={neg}) expected={expected}"

    return False, f"unknown assertion type: {a_type}"
