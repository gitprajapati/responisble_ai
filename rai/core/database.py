"""Persistence layer — SQLite locally, PostgreSQL (e.g. Neon) for cloud deploys.

Set DATABASE_URL to a postgres:// URL to switch backends; leave it empty for
the default local SQLite file (RAI_DB_PATH).

Mirrors the YASH unified RAI backend data model at demo scale:
threads -> messages -> evidence -> metric results -> evaluation jobs,
plus category templates that drive which metrics run per agent category.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from rai.core import config

_lock = threading.Lock()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
IS_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS category_templates (
    category_code   TEXT PRIMARY KEY,
    category_name   TEXT NOT NULL,
    description     TEXT,
    icon            TEXT DEFAULT '🤖',
    color           TEXT DEFAULT '#6366f1',
    selected_metrics TEXT NOT NULL DEFAULT '[]',   -- JSON list of metric keys
    metric_weights  TEXT NOT NULL DEFAULT '{}',    -- JSON {metric: weight}
    flag_thresholds TEXT NOT NULL DEFAULT '{}',    -- JSON {metric: threshold}
    system_prompt   TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threads (
    thread_id     TEXT PRIMARY KEY,
    category_code TEXT NOT NULL,
    title         TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id    TEXT PRIMARY KEY,
    thread_id     TEXT NOT NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    category_code TEXT NOT NULL,
    user_input    TEXT NOT NULL,
    agent_response TEXT NOT NULL,
    tool_trace    TEXT,                             -- JSON list of tool calls made
    response_duration_seconds REAL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS message_evidence (
    message_id    TEXT PRIMARY KEY REFERENCES messages(message_id) ON DELETE CASCADE,
    ground_truth  TEXT,
    rag_chunks    TEXT,                             -- JSON list of retrieved/uploaded chunks
    agent_instructions TEXT,
    image_path    TEXT,                             -- artifact/attachment used for visual metrics
    attachments   TEXT,                             -- JSON list of uploaded file paths
    user_vote     TEXT,                             -- 'up' | 'down' | NULL
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS metric_results (
    result_id     TEXT PRIMARY KEY,
    message_id    TEXT NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE,
    metric_type   TEXT NOT NULL,
    score         REAL,
    reason        TEXT,
    flagged       INTEGER DEFAULT 0,
    details       TEXT,                             -- full JSON payload from the metric
    status        TEXT NOT NULL DEFAULT 'completed',-- completed | failed
    error         TEXT,
    computed_at   TEXT,
    UNIQUE(message_id, metric_type)
);

CREATE TABLE IF NOT EXISTS evaluation_jobs (
    job_id        TEXT PRIMARY KEY,
    scope         TEXT NOT NULL,                    -- 'all' | thread_id | message_id
    status        TEXT NOT NULL DEFAULT 'running',  -- running | completed | failed
    total_units   INTEGER DEFAULT 0,
    completed_units INTEGER DEFAULT 0,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    error         TEXT
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id      TEXT PRIMARY KEY,
    thread_id     TEXT NOT NULL REFERENCES threads(thread_id) ON DELETE CASCADE,
    source_name   TEXT,
    content       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);
CREATE INDEX IF NOT EXISTS idx_results_message ON metric_results(message_id);
CREATE INDEX IF NOT EXISTS idx_chunks_thread ON knowledge_chunks(thread_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Connection:
    """Uniform wrapper over sqlite3 and psycopg connections.

    - translates '?' placeholders to '%s' for postgres
    - commits and closes on context-manager exit for both backends
    """

    def __init__(self, raw: Any, is_postgres: bool):
        self._raw = raw
        self._is_postgres = is_postgres

    def execute(self, sql: str, params: Any = ()) -> Any:
        if self._is_postgres:
            sql = sql.replace("?", "%s")
        return self._raw.execute(sql, params)

    def executescript(self, script: str) -> None:
        if self._is_postgres:
            for statement in script.split(";"):
                if statement.strip():
                    self._raw.execute(statement)
        else:
            self._raw.executescript(script)

    def __enter__(self) -> "_Connection":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self._raw.commit()
            else:
                self._raw.rollback()
        finally:
            self._raw.close()


def get_connection() -> _Connection:
    if IS_POSTGRES:
        import psycopg
        from psycopg.rows import dict_row

        raw = psycopg.connect(DATABASE_URL, row_factory=dict_row)
        return _Connection(raw, is_postgres=True)

    raw = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=30)
    raw.row_factory = sqlite3.Row
    raw.execute("PRAGMA foreign_keys = ON")
    return _Connection(raw, is_postgres=False)


def init_db() -> None:
    with _lock, get_connection() as conn:
        conn.executescript(SCHEMA)


def _rows_to_dicts(rows: List[Any]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Category templates
# ---------------------------------------------------------------------------

def upsert_category_template(
    category_code: str,
    category_name: str,
    description: str,
    icon: str,
    color: str,
    selected_metrics: List[str],
    metric_weights: Dict[str, float],
    flag_thresholds: Dict[str, float],
    system_prompt: str,
) -> None:
    with _lock, get_connection() as conn:
        conn.execute(
            """
            INSERT INTO category_templates
                (category_code, category_name, description, icon, color,
                 selected_metrics, metric_weights, flag_thresholds, system_prompt,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(category_code) DO UPDATE SET
                category_name = excluded.category_name,
                description = excluded.description,
                icon = excluded.icon,
                color = excluded.color,
                selected_metrics = excluded.selected_metrics,
                metric_weights = excluded.metric_weights,
                flag_thresholds = excluded.flag_thresholds,
                system_prompt = excluded.system_prompt,
                updated_at = excluded.updated_at
            """,
            (
                category_code, category_name, description, icon, color,
                json.dumps(selected_metrics), json.dumps(metric_weights),
                json.dumps(flag_thresholds), system_prompt, _now(), _now(),
            ),
        )


def get_category_templates() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM category_templates ORDER BY category_code").fetchall()
    out = []
    for row in _rows_to_dicts(rows):
        row["selected_metrics"] = json.loads(row["selected_metrics"] or "[]")
        row["metric_weights"] = json.loads(row["metric_weights"] or "{}")
        row["flag_thresholds"] = json.loads(row["flag_thresholds"] or "{}")
        out.append(row)
    return out


def get_category_template(category_code: str) -> Optional[Dict[str, Any]]:
    for template in get_category_templates():
        if template["category_code"] == category_code:
            return template
    return None


# ---------------------------------------------------------------------------
# Threads & messages
# ---------------------------------------------------------------------------

def create_thread(category_code: str, title: str) -> str:
    thread_id = str(uuid.uuid4())
    with _lock, get_connection() as conn:
        conn.execute(
            "INSERT INTO threads (thread_id, category_code, title, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, category_code, title, _now()),
        )
    return thread_id


def list_threads(category_code: Optional[str] = None) -> List[Dict[str, Any]]:
    query = "SELECT * FROM threads"
    params: tuple = ()
    if category_code:
        query += " WHERE category_code = ?"
        params = (category_code,)
    query += " ORDER BY created_at DESC"
    with get_connection() as conn:
        return _rows_to_dicts(conn.execute(query, params).fetchall())


def delete_thread(thread_id: str) -> None:
    with _lock, get_connection() as conn:
        conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))


def save_message(
    thread_id: str,
    category_code: str,
    user_input: str,
    agent_response: str,
    tool_trace: Optional[List[Dict[str, Any]]] = None,
    response_duration_seconds: Optional[float] = None,
    image_path: Optional[str] = None,
    agent_instructions: Optional[str] = None,
) -> str:
    message_id = str(uuid.uuid4())
    with _lock, get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages
                (message_id, thread_id, category_code, user_input, agent_response,
                 tool_trace, response_duration_seconds, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id, thread_id, category_code, user_input, agent_response,
                json.dumps(tool_trace or []), response_duration_seconds, _now(),
            ),
        )
        conn.execute(
            """
            INSERT INTO message_evidence (message_id, image_path, agent_instructions, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (message_id, image_path, agent_instructions, _now()),
        )
    return message_id


def list_messages(thread_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT m.*, e.ground_truth, e.rag_chunks, e.agent_instructions,
                   e.image_path, e.attachments, e.user_vote
            FROM messages m LEFT JOIN message_evidence e USING (message_id)
            WHERE m.thread_id = ? ORDER BY m.created_at
            """,
            (thread_id,),
        ).fetchall()
    out = []
    for row in _rows_to_dicts(rows):
        row["tool_trace"] = json.loads(row["tool_trace"] or "[]")
        row["rag_chunks"] = json.loads(row["rag_chunks"] or "[]") if row["rag_chunks"] else []
        row["attachments"] = json.loads(row["attachments"] or "[]") if row["attachments"] else []
        out.append(row)
    return out


def list_all_messages() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT m.*, e.ground_truth, e.rag_chunks, e.agent_instructions,
                   e.image_path, e.attachments, e.user_vote, t.title AS thread_title
            FROM messages m
            LEFT JOIN message_evidence e USING (message_id)
            LEFT JOIN threads t USING (thread_id)
            ORDER BY m.created_at
            """
        ).fetchall()
    out = []
    for row in _rows_to_dicts(rows):
        row["tool_trace"] = json.loads(row["tool_trace"] or "[]")
        row["rag_chunks"] = json.loads(row["rag_chunks"] or "[]") if row["rag_chunks"] else []
        row["attachments"] = json.loads(row["attachments"] or "[]") if row["attachments"] else []
        out.append(row)
    return out


def update_evidence(message_id: str, **fields: Any) -> None:
    """Update evidence fields (ground_truth, rag_chunks, agent_instructions,
    image_path, attachments, user_vote). JSON fields are serialized here."""
    allowed = {"ground_truth", "rag_chunks", "agent_instructions", "image_path", "attachments", "user_vote"}
    updates, params = [], []
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unknown evidence field: {key}")
        if key in ("rag_chunks", "attachments") and value is not None:
            value = json.dumps(value)
        updates.append(f"{key} = ?")
        params.append(value)
    if not updates:
        return
    updates.append("updated_at = ?")
    params.append(_now())
    params.append(message_id)
    with _lock, get_connection() as conn:
        conn.execute(
            f"UPDATE message_evidence SET {', '.join(updates)} WHERE message_id = ?",
            params,
        )


def delete_message(message_id: str) -> None:
    with _lock, get_connection() as conn:
        conn.execute("DELETE FROM messages WHERE message_id = ?", (message_id,))


# ---------------------------------------------------------------------------
# Metric results
# ---------------------------------------------------------------------------

def save_metric_result(
    message_id: str,
    metric_type: str,
    score: Optional[float],
    reason: Optional[str],
    flagged: bool,
    details: Dict[str, Any],
    status: str = "completed",
    error: Optional[str] = None,
) -> None:
    with _lock, get_connection() as conn:
        conn.execute(
            """
            INSERT INTO metric_results
                (result_id, message_id, metric_type, score, reason, flagged,
                 details, status, error, computed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(message_id, metric_type) DO UPDATE SET
                score = excluded.score,
                reason = excluded.reason,
                flagged = excluded.flagged,
                details = excluded.details,
                status = excluded.status,
                error = excluded.error,
                computed_at = excluded.computed_at
            """,
            (
                str(uuid.uuid4()), message_id, metric_type, score, reason,
                int(flagged), json.dumps(details, default=str), status, error, _now(),
            ),
        )


def get_metric_results(message_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM metric_results WHERE message_id = ? ORDER BY metric_type",
            (message_id,),
        ).fetchall()
    out = []
    for row in _rows_to_dicts(rows):
        try:
            row["details"] = json.loads(row["details"] or "{}")
        except json.JSONDecodeError:
            row["details"] = {}
        out.append(row)
    return out


def get_all_metric_results() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT r.*, m.category_code, m.thread_id, m.created_at AS message_created_at
            FROM metric_results r JOIN messages m USING (message_id)
            ORDER BY r.computed_at
            """
        ).fetchall()
    return _rows_to_dicts(rows)


# ---------------------------------------------------------------------------
# Evaluation jobs
# ---------------------------------------------------------------------------

def create_job(scope: str, total_units: int) -> str:
    job_id = str(uuid.uuid4())
    with _lock, get_connection() as conn:
        conn.execute(
            "INSERT INTO evaluation_jobs (job_id, scope, total_units, started_at) VALUES (?, ?, ?, ?)",
            (job_id, scope, total_units, _now()),
        )
    return job_id


def update_job(job_id: str, completed_units: Optional[int] = None,
               status: Optional[str] = None, error: Optional[str] = None) -> None:
    updates, params = [], []
    if completed_units is not None:
        updates.append("completed_units = ?")
        params.append(completed_units)
    if status is not None:
        updates.append("status = ?")
        params.append(status)
        if status in ("completed", "failed"):
            updates.append("finished_at = ?")
            params.append(_now())
    if error is not None:
        updates.append("error = ?")
        params.append(error)
    if not updates:
        return
    params.append(job_id)
    with _lock, get_connection() as conn:
        conn.execute(f"UPDATE evaluation_jobs SET {', '.join(updates)} WHERE job_id = ?", params)


def list_jobs(limit: int = 20) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM evaluation_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return _rows_to_dicts(rows)


# ---------------------------------------------------------------------------
# Knowledge chunks (RAG)
# ---------------------------------------------------------------------------

def add_knowledge_chunks(thread_id: str, source_name: str, chunks: List[str]) -> int:
    with _lock, get_connection() as conn:
        for chunk in chunks:
            if chunk.strip():
                conn.execute(
                    "INSERT INTO knowledge_chunks (chunk_id, thread_id, source_name, content, created_at) VALUES (?, ?, ?, ?, ?)",
                    (str(uuid.uuid4()), thread_id, source_name, chunk.strip(), _now()),
                )
    return len(chunks)


def get_knowledge_chunks(thread_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM knowledge_chunks WHERE thread_id = ? ORDER BY created_at",
            (thread_id,),
        ).fetchall()
    return _rows_to_dicts(rows)


def delete_knowledge_chunk(chunk_id: str) -> None:
    with _lock, get_connection() as conn:
        conn.execute("DELETE FROM knowledge_chunks WHERE chunk_id = ?", (chunk_id,))
