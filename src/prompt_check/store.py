from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite TEXT NOT NULL,
    model TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    total_prompts INTEGER NOT NULL DEFAULT 0,
    total_input_tokens INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost REAL NOT NULL DEFAULT 0.0,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    prompt_id TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    response TEXT,
    status TEXT NOT NULL,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    tags TEXT,
    UNIQUE(run_id, prompt_id)
);

CREATE TABLE IF NOT EXISTS assertion_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    output_id INTEGER NOT NULL REFERENCES outputs(id) ON DELETE CASCADE,
    assertion_type TEXT NOT NULL,
    assertion_config TEXT NOT NULL,
    passed INTEGER NOT NULL,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS baselines (
    suite TEXT PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    set_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs(suite);
CREATE INDEX IF NOT EXISTS idx_outputs_run ON outputs(run_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunRecord:
    id: int
    suite: str
    model: str
    config_hash: str
    started_at: str
    finished_at: str | None
    status: str
    total_prompts: int
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost: float


class Store:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def create_run(self, suite: str, model: str, config_hash: str) -> int:
        cur = self._conn.execute(
            "INSERT INTO runs (suite, model, config_hash, started_at, status) "
            "VALUES (?, ?, ?, ?, 'running')",
            (suite, model, config_hash, _now()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def finalize_run(
        self,
        run_id: int,
        status: str,
        total_prompts: int,
        total_input_tokens: int,
        total_output_tokens: int,
        estimated_cost: float,
    ) -> None:
        self._conn.execute(
            "UPDATE runs SET finished_at=?, status=?, total_prompts=?, "
            "total_input_tokens=?, total_output_tokens=?, estimated_cost=? WHERE id=?",
            (
                _now(),
                status,
                total_prompts,
                total_input_tokens,
                total_output_tokens,
                estimated_cost,
                run_id,
            ),
        )
        self._conn.commit()

    def record_output(
        self,
        run_id: int,
        prompt_id: str,
        prompt_text: str,
        response: str | None,
        status: str,
        error: str | None,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        tags: list[str],
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO outputs (run_id, prompt_id, prompt_text, response, status, "
            "error, input_tokens, output_tokens, latency_ms, tags) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                prompt_id,
                prompt_text,
                response,
                status,
                error,
                input_tokens,
                output_tokens,
                latency_ms,
                json.dumps(tags),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def record_assertion(
        self,
        output_id: int,
        assertion_type: str,
        assertion_config: dict[str, Any],
        passed: bool,
        detail: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO assertion_results (output_id, assertion_type, "
            "assertion_config, passed, detail) VALUES (?, ?, ?, ?, ?)",
            (
                output_id,
                assertion_type,
                json.dumps(assertion_config),
                1 if passed else 0,
                detail,
            ),
        )
        self._conn.commit()

    def get_run(self, run_id: int) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM runs WHERE id=?", (run_id,)
        ).fetchone()

    def get_outputs(self, run_id: int) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM outputs WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        )

    def get_assertions(self, output_id: int) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT * FROM assertion_results WHERE output_id=? ORDER BY id",
                (output_id,),
            ).fetchall()
        )

    def list_runs(self, suite: str | None = None, limit: int = 50) -> list[sqlite3.Row]:
        if suite:
            return list(
                self._conn.execute(
                    "SELECT * FROM runs WHERE suite=? ORDER BY id DESC LIMIT ?",
                    (suite, limit),
                ).fetchall()
            )
        return list(
            self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        )

    def set_baseline(self, suite: str, run_id: int) -> None:
        self._conn.execute(
            "INSERT INTO baselines (suite, run_id, set_at) VALUES (?, ?, ?) "
            "ON CONFLICT(suite) DO UPDATE SET run_id=excluded.run_id, set_at=excluded.set_at",
            (suite, run_id, _now()),
        )
        self._conn.commit()

    def get_baseline(self, suite: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM baselines WHERE suite=?", (suite,)
        ).fetchone()
