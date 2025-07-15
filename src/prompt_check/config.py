from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    api_base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    default_model: str = "gpt-4o-mini"
    concurrency: int = 3
    similarity_threshold: float = 0.7
    database_path: str = ".prompt-check/runs.db"
    price_per_1k_input: float = 0.00015
    price_per_1k_output: float = 0.0006
    request_timeout: float = 60.0

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)

    @property
    def db_path(self) -> Path:
        return Path(self.database_path)


DEFAULT_PATHS = [Path("config.toml"), Path("prompt-check.toml")]


def load_config(path: Path | str | None = None) -> Config:
    if path is None:
        for candidate in DEFAULT_PATHS:
            if candidate.exists():
                path = candidate
                break
    if path is None:
        return Config()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("rb") as f:
        data = tomllib.load(f)
    section = data.get("prompt_check", data)
    cfg = Config()
    for key, value in section.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg
