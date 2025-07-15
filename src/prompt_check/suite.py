from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class SuiteError(ValueError):
    pass


@dataclass
class PromptCase:
    id: str
    prompt: str
    assertions: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    system: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None


@dataclass
class Suite:
    name: str
    model: str | None
    prompts: list[PromptCase]
    source_path: Path

    def filter_by_tag(self, tag: str | None) -> list[PromptCase]:
        if not tag:
            return list(self.prompts)
        return [p for p in self.prompts if tag in p.tags]

    def config_hash(self, model: str) -> str:
        payload = {
            "suite": self.name,
            "model": model,
            "prompts": [
                {
                    "id": p.id,
                    "prompt": p.prompt,
                    "system": p.system,
                    "assertions": p.assertions,
                    "max_tokens": p.max_tokens,
                    "temperature": p.temperature,
                }
                for p in self.prompts
            ],
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def load_suite(path: Path | str) -> Suite:
    p = Path(path)
    if not p.exists():
        raise SuiteError(f"Suite file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise SuiteError(f"Invalid YAML in {p}: {e}") from e
    if not isinstance(data, dict):
        raise SuiteError(f"Suite {p} must be a mapping at the top level")

    name = data.get("suite")
    if not name or not isinstance(name, str):
        raise SuiteError(f"Suite {p} missing required field 'suite'")

    model = data.get("model")
    if model is not None and not isinstance(model, str):
        raise SuiteError(f"Suite {p}: 'model' must be a string")

    raw_prompts = data.get("prompts")
    if not isinstance(raw_prompts, list) or not raw_prompts:
        raise SuiteError(f"Suite {p} must contain a non-empty 'prompts' list")

    seen_ids: set[str] = set()
    prompts: list[PromptCase] = []
    for i, raw in enumerate(raw_prompts):
        if not isinstance(raw, dict):
            raise SuiteError(f"prompts[{i}] must be a mapping")
        pid = raw.get("id")
        if not pid or not isinstance(pid, str):
            raise SuiteError(f"prompts[{i}] missing 'id'")
        if pid in seen_ids:
            raise SuiteError(f"Duplicate prompt id: {pid}")
        seen_ids.add(pid)
        prompt_text = raw.get("prompt")
        if not prompt_text or not isinstance(prompt_text, str):
            raise SuiteError(f"prompt '{pid}' missing 'prompt' text")
        assertions = raw.get("assertions") or []
        if not isinstance(assertions, list):
            raise SuiteError(f"prompt '{pid}': assertions must be a list")
        for j, a in enumerate(assertions):
            if not isinstance(a, dict) or len(a) < 1:
                raise SuiteError(
                    f"prompt '{pid}' assertion[{j}] must be a mapping with one key"
                )
        tags = raw.get("tags") or []
        if not isinstance(tags, list):
            raise SuiteError(f"prompt '{pid}': tags must be a list")
        prompts.append(
            PromptCase(
                id=pid,
                prompt=prompt_text,
                assertions=assertions,
                tags=[str(t) for t in tags],
                system=raw.get("system"),
                max_tokens=raw.get("max_tokens"),
                temperature=raw.get("temperature"),
            )
        )

    return Suite(name=name, model=model, prompts=prompts, source_path=p)
