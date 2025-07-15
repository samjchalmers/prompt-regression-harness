from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher, unified_diff


@dataclass
class PromptDiff:
    prompt_id: str
    similarity: float
    baseline: str | None
    current: str | None
    regression: bool
    unified: str


def similarity(a: str | None, b: str | None) -> float:
    if a is None or b is None:
        return 0.0
    return SequenceMatcher(a=a, b=b).ratio()


def build_unified(prompt_id: str, baseline: str | None, current: str | None) -> str:
    a_lines = (baseline or "").splitlines(keepends=True)
    b_lines = (current or "").splitlines(keepends=True)
    diff = unified_diff(
        a_lines,
        b_lines,
        fromfile=f"baseline:{prompt_id}",
        tofile=f"current:{prompt_id}",
        lineterm="",
    )
    return "".join(diff)


def diff_runs(
    baseline_outputs: dict[str, str | None],
    current_outputs: dict[str, str | None],
    threshold: float,
) -> list[PromptDiff]:
    diffs: list[PromptDiff] = []
    ids = sorted(set(baseline_outputs) | set(current_outputs))
    for pid in ids:
        base = baseline_outputs.get(pid)
        cur = current_outputs.get(pid)
        ratio = similarity(base, cur)
        regression = ratio < threshold
        diffs.append(
            PromptDiff(
                prompt_id=pid,
                similarity=ratio,
                baseline=base,
                current=cur,
                regression=regression,
                unified=build_unified(pid, base, cur),
            )
        )
    return diffs
