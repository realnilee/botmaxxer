"""Phase 16: offline product validation script -- NOT a pytest test, a
one-shot manual-validation runner that exercises the real handlers with
real photos and writes real, inspectable artifacts (PDFs, logs) to a
scratch directory. Deleted / not part of the committed test suite; see
docs/06_face_engine_redesign.md sec.28 for what this was run against.
"""
from __future__ import annotations

import asyncio
import io
import logging
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

import telegram_bot.handlers as handlers  # noqa: E402
import telegram_bot.history as history  # noqa: E402
import telegram_bot.services as services  # noqa: E402
from cv_pipeline.landmarks import FaceLandmarkExtractor  # noqa: E402
from telegram_bot.session import SessionManager  # noqa: E402
from telegram_bot.states import UserState  # noqa: E402

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("phase16_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = OUT_DIR / "validation.sqlite3"
LOG_PATH = OUT_DIR / "run.log"

log_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.basicConfig(level=logging.INFO, handlers=[log_handler, logging.StreamHandler(sys.stdout)])


def make_message(user_id: int, photo_bytes: bytes | None = None):
    message = MagicMock()
    message.from_user.id = user_id
    message.text = None
    if photo_bytes is not None:
        photo_size = MagicMock()
        photo_size.file_id = "fake_file_id"
        message.photo = [photo_size]
        message.bot.get_file = AsyncMock(return_value=MagicMock(file_path="photos/f.jpg"))
        message.bot.download_file = AsyncMock(return_value=io.BytesIO(photo_bytes))
    else:
        message.photo = None
    progress = MagicMock()
    progress.edit_text = AsyncMock()
    message.answer = AsyncMock(return_value=progress)
    message.answer_document = AsyncMock()
    return message


def make_callback(user_id: int, data: str):
    callback = MagicMock()
    callback.from_user.id = user_id
    callback.data = data
    callback.answer = AsyncMock()
    callback.message = make_message(user_id)
    return callback


async def main() -> None:
    history.init_db(DB_PATH)
    sessions = SessionManager()
    lock = asyncio.Lock()
    saved_docs: list[tuple[str, bytes]] = []

    def _capture_answer_document(prefix):
        async def _inner(file_input, caption=None):
            data = Path(file_input.path).read_bytes()
            saved_docs.append((f"{prefix}_{caption}", data))
        return _inner

    with FaceLandmarkExtractor() as extractor:
        print("== SCENARIO A: fresh analysis, front + profile ==")
        front_bytes = cv2.imencode(".jpg", cv2.imread(str(PROJECT_ROOT / "test_photos" / "front.jpg")))[1].tobytes()
        profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PROJECT_ROOT / "test_photos" / "profile.jpg")))[1].tobytes()

        m_start = make_message(1)
        await handlers.cmd_start(m_start, sessions)
        print("  /start ->", m_start.answer.call_args[0][0][:40], "...")

        m_front = make_message(1, photo_bytes=front_bytes)
        await handlers.handle_photo(m_front, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        progress = m_front.answer.return_value
        print("  front progress states:", [c.args[0] for c in progress.edit_text.call_args_list])
        print("  session state after front:", sessions.get(1).state)

        m_profile = make_message(1, photo_bytes=profile_bytes)
        m_profile.answer_document = AsyncMock(side_effect=_capture_answer_document("scenarioA"))
        await handlers.handle_photo(m_profile, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        progress2 = m_profile.answer.return_value
        print("  profile progress states:", [c.args[0] for c in progress2.edit_text.call_args_list])
        print("  documents sent:", [name for name, _ in saved_docs])
        print("  session cleared after success:", sessions.get(1) is None)

        # find the trailing recommendations summary text among all .answer() calls
        summary_texts = [c.args[0] for c in m_profile.answer.call_args_list if c.args and c.args[0].startswith("📊 Анализ готов")]
        print("  recommendations summary:\n", summary_texts[0] if summary_texts else "(none found)")

        print()
        print("== SCENARIO B: rejection UX (real quality gate) ==")
        tiny = cv2.imencode(".jpg", cv2.imread(str(PROJECT_ROOT / "test_photos" / "front.jpg"))[:20, :20])[1].tobytes()
        m_tiny = make_message(2, photo_bytes=tiny)
        await handlers.handle_photo(m_tiny, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        progress3 = m_tiny.answer.return_value
        rejection_text = progress3.edit_text.call_args_list[-1].args[0]
        print("  rejection message:\n ", rejection_text.replace("\n", "\n  "))
        print("  session state after rejection:", sessions.get(2).state)

        m_retry = make_message(2, photo_bytes=front_bytes)
        await handlers.handle_photo(m_retry, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        print("  after valid retry, state:", sessions.get(2).state)

        print()
        print("== SCENARIO C: /restart, /cancel weird sequence ==")
        uid = 3
        await handlers.cmd_start(make_message(uid), sessions)
        m1 = make_message(uid, photo_bytes=front_bytes)
        await handlers.handle_photo(m1, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        print("  after front:", sessions.get(uid).state)
        await handlers.cmd_restart(make_message(uid), sessions)
        print("  after /restart:", sessions.get(uid).state, "front_image is None:", sessions.get(uid).front_image is None)
        m2 = make_message(uid, photo_bytes=front_bytes)
        await handlers.handle_photo(m2, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        print("  after 2nd front:", sessions.get(uid).state)
        await handlers.cmd_cancel(make_message(uid), sessions)
        print("  after /cancel:", sessions.get(uid))
        m3 = make_message(uid, photo_bytes=front_bytes)
        await handlers.handle_photo(m3, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        print("  photo after cancel treated as fresh front, state:", sessions.get(uid).state)
        m_start2 = make_message(uid)
        await handlers.cmd_start(m_start2, sessions)
        print("  /start with in-progress session ->", m_start2.answer.call_args[0][0])

        print()
        print("== SCENARIO D: second analysis for history/comparison ==")
        m_front2 = make_message(1, photo_bytes=front_bytes)
        await handlers.handle_photo(m_front2, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        m_profile2 = make_message(1, photo_bytes=profile_bytes)
        m_profile2.answer_document = AsyncMock(side_effect=_capture_answer_document("scenarioD"))
        await handlers.handle_photo(m_profile2, sessions, extractor=extractor, extractor_lock=lock, db_path=DB_PATH)
        print("  second analysis saved, docs:", [n for n, _ in saved_docs])

    print()
    print("== SCENARIO E: /history ==")
    m_hist = make_message(1)
    await handlers.cmd_history(m_hist, DB_PATH)
    print(" ", m_hist.answer.call_args[0][0].replace("\n", "\n  "))
    records, total = await services.list_history(DB_PATH, 1, page=0)
    print("  total records for user 1:", total)
    ids = [r.id for r in records]
    print("  record ids:", ids)

    print()
    print("== SCENARIO F: open old analysis (checking NO CV rerun) ==")

    def _fail_if_called(*_a, **_kw):
        raise AssertionError("analyze_face called during history reopen!")

    real_analyze_face = services.analyze_face
    services.analyze_face = _fail_if_called
    try:
        view_cb = make_callback(1, f"history:view:{ids[0]}")
        view_cb.message.answer_document = AsyncMock(side_effect=_capture_answer_document("scenarioF_view"))
        await handlers.cb_history_view(view_cb, DB_PATH)
        print("  no CV rerun confirmed, docs:", [n for n, _ in saved_docs if n.startswith("scenarioF")])
    finally:
        services.analyze_face = real_analyze_face

    print()
    print("== SCENARIO G: comparison ==")
    services.analyze_face = _fail_if_called
    try:
        cmp_cb = make_callback(1, f"history:cmp2:{ids[0]}:{ids[1]}")
        cmp_cb.message.answer_document = AsyncMock(side_effect=_capture_answer_document("scenarioG_compare"))
        await handlers.cb_history_compare_finish(cmp_cb, DB_PATH)
        answer_texts = [c.args[0] for c in cmp_cb.message.answer.call_args_list]
        print("  comparison messages:", answer_texts)
    finally:
        services.analyze_face = real_analyze_face

    print()
    print("== SCENARIO H: delete + ownership ==")
    del_prompt_cb = make_callback(1, f"history:del:{ids[1]}")
    await handlers.cb_history_delete_prompt(del_prompt_cb)
    print("  delete prompt shown:", del_prompt_cb.message.answer.call_args[0][0])

    del_no_cb = make_callback(1, f"history:delno:{ids[1]}")
    del_no_cb.message.edit_text = AsyncMock()
    await handlers.cb_history_delete_no(del_no_cb)
    still_there = history.get_analysis(DB_PATH, 1, ids[1])
    print("  after cancel, record still present:", still_there is not None)

    attacker_cb = make_callback(999, f"history:delyes:{ids[1]}")
    attacker_cb.message.edit_text = AsyncMock()
    await handlers.cb_history_delete_yes(attacker_cb, DB_PATH)
    still_there_after_attack = history.get_analysis(DB_PATH, 1, ids[1])
    print("  after attacker (wrong user) delete attempt, record still present:", still_there_after_attack is not None)

    del_yes_cb = make_callback(1, f"history:delyes:{ids[1]}")
    del_yes_cb.message.edit_text = AsyncMock()
    await handlers.cb_history_delete_yes(del_yes_cb, DB_PATH)
    gone = history.get_analysis(DB_PATH, 1, ids[1])
    print("  after real owner delete, record present:", gone is not None, "(should be False)")

    print()
    print("== Saving PDF artifacts for visual inspection ==")
    for name, data in saved_docs:
        out_path = OUT_DIR / f"{name.replace(' ', '_').replace('/', '_')}.pdf"
        out_path.write_bytes(data)
        print(f"  wrote {out_path} ({len(data)} bytes)")


asyncio.run(main())
