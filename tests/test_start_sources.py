"""/start payloads (t.me/<bot>?start=<source>): where a user came from, first
touch wins, junk is ignored, and analytics can never break /start."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
from telegram_bot.session import SessionManager

# The report query given to the operator (see the reply / DEPLOY.md) --
# validated here against synthetic data so it can't be shipped broken.
FUNNEL_BY_SOURCE_SQL = """
SELECT s.source,
       COUNT(*) AS users,
       SUM(EXISTS (SELECT 1 FROM analyses a WHERE a.telegram_user_id = s.telegram_user_id)) AS analyzed,
       SUM(EXISTS (SELECT 1 FROM purchases p WHERE p.telegram_user_id = s.telegram_user_id)) AS bought,
       SUM((SELECT COALESCE(SUM(p.amount_rub), 0) FROM purchases p WHERE p.telegram_user_id = s.telegram_user_id)) AS revenue
FROM user_sources s
GROUP BY s.source
ORDER BY users DESC;
"""


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


def _start_message(user_id: int) -> MagicMock:
    message = MagicMock()
    message.from_user.id = user_id
    message.answer = AsyncMock()
    return message


def _start(user_id: int, args, db_path, sessions=None) -> MagicMock:
    message = _start_message(user_id)
    asyncio.run(handlers.cmd_start(message, sessions or SessionManager(), db_path, SimpleNamespace(args=args)))
    return message


def test_start_with_a_source_records_it(db_path):
    _start(1, "tt_acc1", db_path)

    assert history.get_source(db_path, 1) == "tt_acc1"


def test_first_source_wins(db_path):
    _start(2, "tt_acc1", db_path)
    _start(2, "tt_acc2", db_path)

    assert history.get_source(db_path, 2) == "tt_acc1"


def test_plain_start_records_nothing(db_path):
    _start(3, None, db_path)
    _start(4, "", db_path)

    assert history.get_source(db_path, 3) is None
    assert history.get_source(db_path, 4) is None


@pytest.mark.parametrize("junk", ["hello there", "a" * 41, "drop table;--", "тт_акк1", "x/y"])
def test_junk_payloads_are_ignored(db_path, junk):
    _start(5, junk, db_path)

    assert history.get_source(db_path, 5) is None


def test_start_still_greets_the_user_with_a_source(db_path):
    message = _start(6, "tt_acc1", db_path)

    assert message.answer.await_count == 2  # the greeting and the menu hint


def test_a_broken_database_never_breaks_start(monkeypatch, db_path):
    monkeypatch.setattr(history, "record_source", MagicMock(side_effect=RuntimeError("db down")))

    message = _start(7, "tt_acc1", db_path)

    assert message.answer.await_count == 2


def test_start_without_the_command_argument_still_works(db_path):
    message = _start_message(8)

    asyncio.run(handlers.cmd_start(message, SessionManager(), db_path))  # old call shape used elsewhere

    assert message.answer.await_count == 2


def test_the_funnel_report_counts_users_analyses_and_revenue_per_source(db_path):
    history.record_source(db_path, 1, "tt_a")
    history.record_source(db_path, 2, "tt_a")
    history.record_source(db_path, 3, "tt_b")
    for user in (1, 2):
        conn = history._connect(db_path)
        with conn:
            conn.execute(
                "INSERT INTO analyses (telegram_user_id, created_at, schema_version, analysis_engine_version,"
                " scoring_model_version, overall_score, psl_tier, front_available, profile_available, result_json)"
                " VALUES (?, 'x', 's', 'e', 'm', 50, 'average', 1, 0, '{}')", (user,),
            )
            conn.execute(
                "INSERT INTO analyses (telegram_user_id, created_at, schema_version, analysis_engine_version,"
                " scoring_model_version, overall_score, psl_tier, front_available, profile_available, result_json)"
                " VALUES (?, 'x', 's', 'e', 'm', 50, 'average', 1, 0, '{}')", (user,),
            )
        conn.close()
    history.record_purchase(db_path, 1, amount_rub=50)
    history.record_purchase(db_path, 1, amount_rub=150)

    conn = history._connect(db_path)
    rows = {r["source"]: (r["users"], r["analyzed"], r["bought"], r["revenue"]) for r in conn.execute(FUNNEL_BY_SOURCE_SQL)}
    conn.close()

    # two analyses per user must NOT double the revenue (no join fan-out)
    assert rows["tt_a"] == (2, 2, 1, 200)
    assert rows["tt_b"] == (1, 0, 0, 0)
