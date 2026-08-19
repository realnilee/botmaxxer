"""In-memory (no DB, no Redis -- explicit Phase 10 scope) per-user session
storage. Holds exactly what's needed to get from "front photo received" to
"profile photo received, ready to analyze" -- the raw decoded front image
and the conversation state. Nothing here is retained after a report is
produced or the process restarts -- see privacy note in
docs/06_face_engine_redesign.md sec.22.

Not thread-unsafe in practice: aiogram's default polling dispatches one
update at a time on the asyncio event loop, and the only genuinely
concurrent/blocking work (MediaPipe) is offloaded via asyncio.to_thread
behind an explicit lock (see services.py) -- the plain dict here is only
ever touched between awaits, never from a second OS thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from telegram_bot.states import UserState


@dataclass
class Session:
    state: UserState = UserState.WAITING_FOR_FRONT
    front_image: Optional[np.ndarray] = None


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[int, Session] = {}

    def get_or_create(self, user_id: int) -> Session:
        session = self._sessions.get(user_id)
        if session is None:
            session = Session()
            self._sessions[user_id] = session
        return session

    def get(self, user_id: int) -> Optional[Session]:
        return self._sessions.get(user_id)

    def reset(self, user_id: int) -> Session:
        """Used by /start and after a finished report -- always begins a
        fresh WAITING_FOR_FRONT session, discarding any prior image."""
        session = Session()
        self._sessions[user_id] = session
        return session

    def clear(self, user_id: int) -> None:
        """Drops the session entirely (no lingering front_image in RAM) --
        called after a report is successfully sent, or on unrecoverable
        error, so nothing about this user's photos survives past the
        request that needed them."""
        self._sessions.pop(user_id, None)

    def is_current(self, user_id: int, session: Session) -> bool:
        """True if `session` is still the object stored for this user --
        False if a concurrent /restart, /cancel, or fresh /start replaced
        or removed it while the caller was busy with a long-running
        operation (e.g. analysis). A handler that captured `session` at the
        start of such an operation should check this before calling
        clear()/reset() BY user_id at the end -- otherwise it can silently
        wipe out a newer session the user has since started (Phase 15
        sec.4 -- confirmed reproducible: /restart during an in-flight
        analysis, followed by the stale analysis finishing, used to erase
        the user's fresh in-progress session)."""
        return self._sessions.get(user_id) is session
