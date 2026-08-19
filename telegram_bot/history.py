"""Phase 12: SQLite persistence for analysis history. Pure storage -- this
module knows nothing about AnalysisResult, cv_pipeline, or JSON schema
semantics; it stores/retrieves plain strings and primitives. Serialization
(analysis_result_to_json/from_json) is telegram_bot.services's job, not
this one -- see docs/06_face_engine_redesign.md sec.24.

OWNERSHIP: every function that accepts an `analysis_id` ALSO requires
`telegram_user_id` and filters by BOTH in the SQL WHERE clause -- there is
deliberately no "get by id alone" function anywhere in this module, so a
caller cannot accidentally bypass the ownership check by choosing the
wrong function.

Not a generic ORM/repository abstraction on purpose (explicit Phase 12
scope: "не переусложнять") -- a handful of plain functions, one
short-lived sqlite3 connection per call (safe across asyncio.to_thread's
thread pool, which plain module-level connections are not).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    telegram_user_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    analysis_engine_version TEXT NOT NULL,
    scoring_model_version TEXT NOT NULL,
    overall_score REAL,
    psl_tier TEXT,
    front_available INTEGER NOT NULL,
    profile_available INTEGER NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_user_created
    ON analyses (telegram_user_id, created_at DESC);
"""


@dataclass(frozen=True)
class AnalysisRecord:
    id: int
    telegram_user_id: int
    created_at: str  # ISO8601 UTC
    schema_version: str
    analysis_engine_version: str
    scoring_model_version: str
    overall_score: Optional[float]
    psl_tier: Optional[str]
    front_available: bool
    profile_available: bool
    result_json: str


def _connect(db_path: Path) -> sqlite3.Connection:
    """Phase 15: explicit `timeout` (SQLite's own busy-wait before raising
    'database is locked', default 5s) named here for clarity rather than
    relying on the sqlite3 module default -- see docs/06_face_engine_
    redesign.md sec.27 for the concurrency stress test this was verified
    against (no lock contention observed at realistic bot load; this is a
    safety margin, not a fix for an observed failure)."""
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Idempotent -- safe to call on every bot startup. Creates the parent
    directory too, so a fresh checkout doesn't need a manually-created
    data/ folder."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    try:
        with conn:
            conn.executescript(_SCHEMA)
    finally:
        conn.close()


def save_analysis(
    db_path: Path,
    telegram_user_id: int,
    *,
    schema_version: str,
    analysis_engine_version: str,
    scoring_model_version: str,
    overall_score: Optional[float],
    psl_tier: Optional[str],
    front_available: bool,
    profile_available: bool,
    result_json: str,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO analyses (
                    telegram_user_id, created_at, schema_version, analysis_engine_version,
                    scoring_model_version, overall_score, psl_tier, front_available, profile_available, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    telegram_user_id, created_at, schema_version, analysis_engine_version, scoring_model_version,
                    overall_score, psl_tier, int(front_available), int(profile_available), result_json,
                ),
            )
            return int(cursor.lastrowid)
    finally:
        conn.close()


def _row_to_record(row: sqlite3.Row) -> AnalysisRecord:
    return AnalysisRecord(
        id=row["id"], telegram_user_id=row["telegram_user_id"], created_at=row["created_at"],
        schema_version=row["schema_version"], analysis_engine_version=row["analysis_engine_version"],
        scoring_model_version=row["scoring_model_version"], overall_score=row["overall_score"],
        psl_tier=row["psl_tier"], front_available=bool(row["front_available"]),
        profile_available=bool(row["profile_available"]), result_json=row["result_json"],
    )


def list_analyses(db_path: Path, telegram_user_id: int, *, limit: int, offset: int) -> list[AnalysisRecord]:
    conn = _connect(db_path)
    try:
        with conn:
            rows = conn.execute(
                "SELECT * FROM analyses WHERE telegram_user_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (telegram_user_id, limit, offset),
            ).fetchall()
        return [_row_to_record(r) for r in rows]
    finally:
        conn.close()


def count_analyses(db_path: Path, telegram_user_id: int) -> int:
    conn = _connect(db_path)
    try:
        with conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM analyses WHERE telegram_user_id = ?", (telegram_user_id,)
            ).fetchone()
        return int(row["n"])
    finally:
        conn.close()


def get_analysis(db_path: Path, telegram_user_id: int, analysis_id: int) -> Optional[AnalysisRecord]:
    """Returns None for BOTH 'no such id' and 'id exists but belongs to a
    different user' -- deliberately indistinguishable to the caller, so
    there is no way to use this function to probe whether an id exists at
    all for someone else's account."""
    conn = _connect(db_path)
    try:
        with conn:
            row = conn.execute(
                "SELECT * FROM analyses WHERE id = ? AND telegram_user_id = ?", (analysis_id, telegram_user_id)
            ).fetchone()
        return _row_to_record(row) if row is not None else None
    finally:
        conn.close()


def delete_analysis(db_path: Path, telegram_user_id: int, analysis_id: int) -> bool:
    """Returns True only if a row matching BOTH id and telegram_user_id was
    actually deleted -- a mismatched owner deletes nothing and returns
    False, same as a nonexistent id."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "DELETE FROM analyses WHERE id = ? AND telegram_user_id = ?", (analysis_id, telegram_user_id)
            )
            return cursor.rowcount > 0
    finally:
        conn.close()
