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
from datetime import datetime, timedelta, timezone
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
CREATE TABLE IF NOT EXISTS user_consent (
    telegram_user_id INTEGER PRIMARY KEY,
    consent_given INTEGER NOT NULL,
    consent_timestamp TEXT NOT NULL,
    policy_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS purchases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    telegram_user_id INTEGER NOT NULL,
    amount_rub INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_purchases_user
    ON purchases (telegram_user_id);
CREATE TABLE IF NOT EXISTS user_credits (
    telegram_user_id INTEGER PRIMARY KEY,
    credits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS user_sources (
    telegram_user_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_pack_payments (
    payment_id TEXT PRIMARY KEY,
    telegram_user_id INTEGER NOT NULL,
    pack_id TEXT NOT NULL,
    credits INTEGER NOT NULL,
    amount_rub INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);
"""

# Pre-launch deployment hardening: WAL mode lets readers (list/get/count)
# proceed without blocking on a concurrent writer (save_analysis) and vice
# versa -- the default rollback-journal mode takes a full-database lock for
# the duration of a write. At ~100 users/day this bot was never observed to
# hit real lock contention (see _connect's existing `timeout` docstring),
# but WAL is the standard, low-risk default for "one file, occasional
# concurrent access" SQLite use and costs nothing to enable. Set once per
# connection (PRAGMA is per-connection, but WAL itself is a persistent,
# on-disk property of the database file after the first successful set --
# subsequent connections just confirm/no-op).
_WAL_PRAGMA = "PRAGMA journal_mode=WAL;"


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
    conn.execute(_WAL_PRAGMA)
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


def delete_all_analyses(db_path: Path, telegram_user_id: int) -> int:
    """Pre-launch audit follow-up: deletes EVERY analysis row belonging to
    this user (not just one id) -- the "delete my data" guarantee promised
    by the /privacy flow needs a way to wipe the whole history, not just
    individual entries one at a time. Returns the number of rows removed.
    Does NOT touch user_consent (see consent functions below) -- consent
    is a separate fact ("did this user agree to the terms"), not analysis
    data, and clearing it would force a re-consent prompt on the next
    photo even though the user only asked to delete their analysis
    history."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM analyses WHERE telegram_user_id = ?", (telegram_user_id,))
            return cursor.rowcount
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Consent (pre-launch privacy/consent gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsentRecord:
    telegram_user_id: int
    consent_given: bool
    consent_timestamp: str  # ISO8601 UTC
    policy_version: str


def get_consent(db_path: Path, telegram_user_id: int) -> Optional[ConsentRecord]:
    conn = _connect(db_path)
    try:
        with conn:
            row = conn.execute(
                "SELECT * FROM user_consent WHERE telegram_user_id = ?", (telegram_user_id,)
            ).fetchone()
        if row is None:
            return None
        return ConsentRecord(
            telegram_user_id=row["telegram_user_id"], consent_given=bool(row["consent_given"]),
            consent_timestamp=row["consent_timestamp"], policy_version=row["policy_version"],
        )
    finally:
        conn.close()


def has_given_consent(db_path: Path, telegram_user_id: int, *, current_policy_version: str) -> bool:
    """The one check handlers.py actually needs before allowing a photo
    through: True only if this user has an on-file consent record for the
    CURRENT policy version. A record for an older policy_version is
    treated the same as no record at all -- re-consent is required if the
    policy text is ever revised (not expected to happen often for this
    MVP, but the field exists so a future revision doesn't silently reuse
    stale consent)."""
    record = get_consent(db_path, telegram_user_id)
    return record is not None and record.consent_given and record.policy_version == current_policy_version


def record_consent(db_path: Path, telegram_user_id: int, *, policy_version: str) -> None:
    """Idempotent upsert -- a user re-triggering the consent flow (e.g.
    after a policy_version bump) simply overwrites their previous record
    with a fresh timestamp, no history of past consents is kept (nothing
    in the product requirements asks for a consent audit trail, and
    keeping one would be one more place user data quietly accumulates)."""
    consent_timestamp = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO user_consent (telegram_user_id, consent_given, consent_timestamp, policy_version)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(telegram_user_id) DO UPDATE SET
                    consent_given = 1, consent_timestamp = excluded.consent_timestamp,
                    policy_version = excluded.policy_version
                """,
                (telegram_user_id, consent_timestamp, policy_version),
            )
    finally:
        conn.close()


def delete_consent(db_path: Path, telegram_user_id: int) -> bool:
    """Part of the full "delete my data" path -- see delete_all_analyses
    above. Called together with it by the /privacy delete flow, kept as a
    separate function (not merged into delete_all_analyses) because the two
    tables represent different kinds of fact and a future caller may want
    one without the other."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM user_consent WHERE telegram_user_id = ?", (telegram_user_id,))
            return cursor.rowcount > 0
    finally:
        conn.close()


def has_purchased_before(db_path: Path, telegram_user_id: int) -> bool:
    """Monetization: the first-purchase discount (see handlers.py's
    _price_for_user) needs a DURABLE record of whether this user has ever
    completed a real paid purchase -- in-memory state would reset on every
    bot restart and let a returning user re-claim the discount. Only real
    ЮKassa purchases are recorded here (see record_purchase), never the
    admin-whitelist free bypass -- that's not a purchase."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT 1 FROM purchases WHERE telegram_user_id = ? LIMIT 1", (telegram_user_id,),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def record_purchase(db_path: Path, telegram_user_id: int, *, amount_rub: int) -> None:
    """Called once a ЮKassa payment is CONFIRMED succeeded (see
    handlers.py::_poll_payment_and_deliver) -- never on payment creation,
    so a payment that's abandoned/canceled never counts against the
    first-purchase discount. Append-only (unlike user_consent's upsert):
    every purchase is its own row, not a single "have they ever bought"
    flag, so this doubles as real revenue history -- something this
    codebase had no durable record of before (only ephemeral journald
    log lines)."""
    created_at = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO purchases (telegram_user_id, amount_rub, created_at) VALUES (?, ?, ?)",
                (telegram_user_id, amount_rub, created_at),
            )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Prepaid credits ("баланс разборов") -- see keyboards.PACKS. One credit =
# one full report. Kept as a plain counter per user, mutated only through
# the three functions below so every change is a single atomic SQL statement.
# ---------------------------------------------------------------------------

def get_credits(db_path: Path, telegram_user_id: int) -> int:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT credits FROM user_credits WHERE telegram_user_id = ?", (telegram_user_id,),
        ).fetchone()
        return int(row["credits"]) if row is not None else 0
    finally:
        conn.close()


def add_credits(db_path: Path, telegram_user_id: int, amount: int) -> None:
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO user_credits (telegram_user_id, credits) VALUES (?, ?)
                ON CONFLICT(telegram_user_id) DO UPDATE SET credits = credits + excluded.credits
                """,
                (telegram_user_id, amount),
            )
    finally:
        conn.close()


def consume_credit(db_path: Path, telegram_user_id: int) -> bool:
    """Spends exactly one credit; False (and no change) if the balance is
    already 0. A single conditional UPDATE, so two concurrent taps can never
    push the balance below zero."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE user_credits SET credits = credits - 1 WHERE telegram_user_id = ? AND credits > 0",
                (telegram_user_id,),
            )
            return cursor.rowcount == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pack payments in flight. Persisted (unlike the single-report flow's
# in-memory polling) because a pack has no short-lived AnalysisResult to
# expire: a payment confirmed after a bot restart/deploy must still credit
# the buyer, so unfinished payments are re-polled on startup (see
# handlers.resume_pack_payment_polls).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PendingPackPayment:
    payment_id: str
    telegram_user_id: int
    pack_id: str
    credits: int
    amount_rub: int


def create_pending_pack_payment(
    db_path: Path, *, payment_id: str, telegram_user_id: int, pack_id: str, credits: int, amount_rub: int,
) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO pending_pack_payments (payment_id, telegram_user_id, pack_id, credits, amount_rub, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (payment_id, telegram_user_id, pack_id, credits, amount_rub, created_at),
            )
    finally:
        conn.close()


def _row_to_pending_pack_payment(row: sqlite3.Row) -> PendingPackPayment:
    return PendingPackPayment(
        payment_id=row["payment_id"], telegram_user_id=row["telegram_user_id"], pack_id=row["pack_id"],
        credits=row["credits"], amount_rub=row["amount_rub"],
    )


def claim_pending_pack_payment(db_path: Path, payment_id: str) -> Optional[PendingPackPayment]:
    """Atomically flips a still-pending payment to 'done' and returns it --
    or None if it was already claimed/canceled/unknown. This is the
    idempotency guard: however many pollers (the original task plus a
    post-restart resume) notice the same succeeded payment, only the one
    whose UPDATE actually changes a row gets to credit the buyer."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE pending_pack_payments SET status = 'done' WHERE payment_id = ? AND status = 'pending'",
                (payment_id,),
            )
            if cursor.rowcount != 1:
                return None
            row = conn.execute("SELECT * FROM pending_pack_payments WHERE payment_id = ?", (payment_id,)).fetchone()
            return _row_to_pending_pack_payment(row)
    finally:
        conn.close()


def cancel_pending_pack_payment(db_path: Path, payment_id: str) -> None:
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE pending_pack_payments SET status = 'canceled' WHERE payment_id = ? AND status = 'pending'",
                (payment_id,),
            )
    finally:
        conn.close()


def list_pending_pack_payments(db_path: Path, *, max_age_seconds: float) -> list[PendingPackPayment]:
    """Still-pending payments created within the last max_age_seconds --
    older ones are treated as abandoned (ЮKassa itself expires an unpaid
    payment, so polling them forever would only waste API calls)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)).isoformat()
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM pending_pack_payments WHERE status = 'pending' AND created_at >= ?", (cutoff,),
        ).fetchall()
        return [_row_to_pending_pack_payment(row) for row in rows]
    finally:
        conn.close()


def remove_credits(db_path: Path, telegram_user_id: int, amount: int) -> int:
    """Takes up to `amount` credits back (never below zero) and returns how
    many were actually removed -- used when a payment is refunded, so a buyer
    can't keep the unspent credits AND get the money back."""
    have = get_credits(db_path, telegram_user_id)
    take = min(have, max(amount, 0))
    if take:
        conn = _connect(db_path)
        try:
            with conn:
                conn.execute(
                    "UPDATE user_credits SET credits = MAX(credits - ?, 0) WHERE telegram_user_id = ?",
                    (take, telegram_user_id),
                )
        finally:
            conn.close()
    return take


def get_completed_pack_payment(db_path: Path, payment_id: str) -> Optional[PendingPackPayment]:
    """A payment that was credited ('done') and not yet refunded."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM pending_pack_payments WHERE payment_id = ? AND status = 'done'", (payment_id,),
        ).fetchone()
        return _row_to_pending_pack_payment(row) if row is not None else None
    finally:
        conn.close()


def mark_pack_payment_refunded(db_path: Path, payment_id: str) -> bool:
    """done -> refunded, exactly once (False if it wasn't 'done')."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE pending_pack_payments SET status = 'refunded' WHERE payment_id = ? AND status = 'done'",
                (payment_id,),
            )
            return cursor.rowcount == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Where a user came from: the payload of a t.me/<bot>?start=<source> link
# (e.g. one per TikTok account/video). First touch wins -- a user who later
# comes back through another link keeps the source that brought them in, so
# purchases are credited to the channel that actually acquired them.
# ---------------------------------------------------------------------------

def record_source(db_path: Path, telegram_user_id: int, source: str) -> bool:
    """True if this call stored the user's source, False if they already had
    one."""
    created_at = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO user_sources (telegram_user_id, source, created_at) VALUES (?, ?, ?)",
                (telegram_user_id, source, created_at),
            )
            return cursor.rowcount == 1
    finally:
        conn.close()


def get_source(db_path: Path, telegram_user_id: int) -> Optional[str]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT source FROM user_sources WHERE telegram_user_id = ?", (telegram_user_id,),
        ).fetchone()
        return row["source"] if row is not None else None
    finally:
        conn.close()
