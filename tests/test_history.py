"""Phase 12: tests for telegram_bot.history -- the SQLite persistence
layer. Pure CRUD + ownership isolation, no cv_pipeline involved (history.py
stores plain strings/primitives, never an AnalysisResult). See
docs/06_face_engine_redesign.md sec.24.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from telegram_bot.history import (
    AnalysisRecord,
    ConsentRecord,
    count_analyses,
    delete_all_analyses,
    delete_analysis,
    delete_consent,
    get_analysis,
    get_consent,
    has_given_consent,
    init_db,
    list_analyses,
    record_consent,
    save_analysis,
)


def _save(db_path: Path, user_id: int, *, score: float = 70.0, tier: str = "average", front: bool = True, profile: bool = False, payload: str = "{}") -> int:
    return save_analysis(
        db_path, user_id, schema_version="1.0", analysis_engine_version="engine-x", scoring_model_version="scoring-y",
        overall_score=score, psl_tier=tier, front_available=front, profile_available=profile, result_json=payload,
    )


# ---------------------------------------------------------------------------
# Database initialization
# ---------------------------------------------------------------------------

def test_init_db_creates_parent_directory_and_is_idempotent(tmp_path):
    db_path = tmp_path / "nested" / "dir" / "analyses.sqlite3"
    assert not db_path.parent.exists()
    init_db(db_path)
    assert db_path.exists()
    init_db(db_path)  # must not raise on a second call
    assert count_analyses(db_path, 1) == 0


def test_db_uses_wal_journal_mode(tmp_path):
    """Pre-launch deployment hardening: readers must not block on a
    concurrent writer (and vice versa) -- see telegram_bot/history.py's
    _connect docstring."""
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Save / get / list / count / delete
# ---------------------------------------------------------------------------

def test_save_and_get_analysis_round_trips(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    analysis_id = _save(db_path, 1, score=72.5, tier="above_average", payload='{"metrics": []}')

    record = get_analysis(db_path, 1, analysis_id)
    assert isinstance(record, AnalysisRecord)
    assert record.id == analysis_id
    assert record.telegram_user_id == 1
    assert record.overall_score == 72.5
    assert record.psl_tier == "above_average"
    assert record.result_json == '{"metrics": []}'
    assert record.front_available is True
    assert record.profile_available is False
    assert record.schema_version == "1.0"
    assert record.created_at  # non-empty ISO timestamp


def test_get_nonexistent_analysis_returns_none(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert get_analysis(db_path, 1, 999) is None


def test_list_analyses_empty_history(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert list_analyses(db_path, 1, limit=5, offset=0) == []
    assert count_analyses(db_path, 1) == 0


def test_list_analyses_single_entry(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    analysis_id = _save(db_path, 1)
    records = list_analyses(db_path, 1, limit=5, offset=0)
    assert len(records) == 1
    assert records[0].id == analysis_id


def test_list_analyses_multiple_entries_newest_first(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    id1 = _save(db_path, 1, score=10.0)
    id2 = _save(db_path, 1, score=20.0)
    id3 = _save(db_path, 1, score=30.0)
    records = list_analyses(db_path, 1, limit=10, offset=0)
    assert [r.id for r in records] == [id3, id2, id1]
    assert count_analyses(db_path, 1) == 3


def test_list_analyses_pagination(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    ids = [_save(db_path, 1, score=float(i)) for i in range(7)]
    page1 = list_analyses(db_path, 1, limit=5, offset=0)
    page2 = list_analyses(db_path, 1, limit=5, offset=5)
    assert len(page1) == 5
    assert len(page2) == 2
    assert {r.id for r in page1} | {r.id for r in page2} == set(ids)
    assert not ({r.id for r in page1} & {r.id for r in page2})  # no overlap


def test_delete_analysis_removes_it(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    analysis_id = _save(db_path, 1)
    assert delete_analysis(db_path, 1, analysis_id) is True
    assert get_analysis(db_path, 1, analysis_id) is None
    assert count_analyses(db_path, 1) == 0


def test_delete_nonexistent_analysis_returns_false(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert delete_analysis(db_path, 1, 12345) is False


# ---------------------------------------------------------------------------
# Ownership isolation (Phase 12 sec.8 -- critical security requirement)
# ---------------------------------------------------------------------------

def test_user_sees_only_their_own_analyses(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    _save(db_path, 1, score=10.0)
    _save(db_path, 1, score=20.0)
    _save(db_path, 2, score=30.0)

    user1_records = list_analyses(db_path, 1, limit=10, offset=0)
    user2_records = list_analyses(db_path, 2, limit=10, offset=0)
    assert len(user1_records) == 2
    assert len(user2_records) == 1
    assert count_analyses(db_path, 1) == 2
    assert count_analyses(db_path, 2) == 1


def test_user_cannot_get_another_users_analysis_by_id(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    victim_id = _save(db_path, 1, payload='{"secret": "victim data"}')

    # attacker guesses/knows the id but is a different telegram_user_id
    assert get_analysis(db_path, 999, victim_id) is None
    # the owner can still read it
    assert get_analysis(db_path, 1, victim_id) is not None


def test_user_cannot_delete_another_users_analysis(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    victim_id = _save(db_path, 1)

    assert delete_analysis(db_path, 999, victim_id) is False
    # untouched -- still readable by the real owner
    assert get_analysis(db_path, 1, victim_id) is not None


def test_get_and_delete_indistinguishable_for_wrong_owner_vs_missing_id(tmp_path):
    """Both 'id belongs to someone else' and 'id does not exist at all'
    must produce the exact same (falsy) result -- an attacker must not be
    able to use this API to enumerate which ids exist for other users."""
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    real_id = _save(db_path, 1)

    assert get_analysis(db_path, 2, real_id) == get_analysis(db_path, 2, real_id + 10_000) == None  # noqa: E711
    assert delete_analysis(db_path, 2, real_id) == delete_analysis(db_path, 2, real_id + 10_000) == False  # noqa: E712


# ---------------------------------------------------------------------------
# delete_all_analyses -- "delete my data" support
# ---------------------------------------------------------------------------


def test_delete_all_analyses_removes_only_that_users_rows(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    for _ in range(3):
        _save(db_path, 1)
    other_id = _save(db_path, 2)

    removed = delete_all_analyses(db_path, 1)

    assert removed == 3
    assert count_analyses(db_path, 1) == 0
    assert count_analyses(db_path, 2) == 1
    assert get_analysis(db_path, 2, other_id) is not None


def test_delete_all_analyses_no_rows_returns_zero(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert delete_all_analyses(db_path, 1) == 0


# ---------------------------------------------------------------------------
# Consent (pre-launch privacy/consent gate)
# ---------------------------------------------------------------------------


def test_get_consent_returns_none_when_never_recorded(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert get_consent(db_path, 1) is None


def test_record_consent_then_get_consent_round_trips(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    record_consent(db_path, 1, policy_version="1")

    record = get_consent(db_path, 1)
    assert isinstance(record, ConsentRecord)
    assert record.telegram_user_id == 1
    assert record.consent_given is True
    assert record.policy_version == "1"
    assert record.consent_timestamp  # non-empty


def test_record_consent_is_idempotent_upsert(tmp_path):
    """A second record_consent call for the same user overwrites, doesn't
    duplicate -- no consent audit trail is kept (see record_consent's own
    docstring for why)."""
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    record_consent(db_path, 1, policy_version="1")
    record_consent(db_path, 1, policy_version="2")

    record = get_consent(db_path, 1)
    assert record.policy_version == "2"


def test_has_given_consent_true_only_for_matching_policy_version(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    record_consent(db_path, 1, policy_version="1")

    assert has_given_consent(db_path, 1, current_policy_version="1") is True
    assert has_given_consent(db_path, 1, current_policy_version="2") is False


def test_has_given_consent_false_when_never_recorded(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert has_given_consent(db_path, 1, current_policy_version="1") is False


def test_delete_consent_removes_the_record(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    record_consent(db_path, 1, policy_version="1")

    assert delete_consent(db_path, 1) is True
    assert get_consent(db_path, 1) is None


def test_delete_consent_for_a_user_with_none_returns_false(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    assert delete_consent(db_path, 1) is False


def test_consent_is_isolated_per_user(tmp_path):
    db_path = tmp_path / "db.sqlite3"
    init_db(db_path)
    record_consent(db_path, 1, policy_version="1")

    assert has_given_consent(db_path, 1, current_policy_version="1") is True
    assert has_given_consent(db_path, 2, current_policy_version="1") is False
