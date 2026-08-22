"""Conversation states for the Phase 10 MVP flow -- a plain enum, not
aiogram's FSM machinery, since cv_pipeline.telegram_bot.session.SessionManager
already tracks per-user data in memory and a second, parallel state system
(aiogram FSM + our own session dict) would risk the two disagreeing about
what state a user is in. See session.py.
"""
from __future__ import annotations

from enum import Enum


class UserState(str, Enum):
    WAITING_FOR_CONSENT = "waiting_for_consent"
    WAITING_FOR_SEX = "waiting_for_sex"
    WAITING_FOR_FRONT = "waiting_for_front"
    WAITING_FOR_PROFILE = "waiting_for_profile"
    PROCESSING = "processing"
