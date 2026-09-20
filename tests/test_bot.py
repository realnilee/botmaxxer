"""Phase 19: tests for telegram_bot/bot.py's command-menu registration
(_BOT_COMMANDS content + _register_commands' startup behavior). main() itself
(DB init, MediaPipe load, dispatcher.start_polling) is a live-process entry
point validated via manual/live smoke tests (see Phase 18), not unit-tested
here -- these tests target the piece Phase 19 actually added.
"""
from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import telegram_bot.bot as bot_module
import telegram_bot.handlers as handlers


def test_bot_commands_only_lists_implemented_commands():
    """Phase 19 sec.1: never register a command the bot doesn't actually
    handle -- each BotCommand's name must have a matching cmd_<name>
    handler in telegram_bot.handlers."""
    for command in bot_module._BOT_COMMANDS:
        handler_name = f"cmd_{command.command}"
        assert hasattr(handlers, handler_name), command.command
        assert command.description  # never an empty menu label


def test_bot_commands_cover_the_documented_minimum_set():
    """Pre-launch privacy requirement added /privacy to the visible command
    menu (see cmd_privacy in handlers.py) -- /deletemydata deliberately
    stays OUT of this menu (same "working but not advertised" treatment as
    /skip already gets, see Phase 19 sec.1's own "don't list commands the
    bot doesn't do" -- inverted here to "don't put a destructive one-tap
    command in the main menu"). Monetization added /shop -- see
    _send_shop_screen in handlers.py, deliberately reachable without a
    prior analysis (Telegram's payment-provider verification form needs a
    screenshot of exactly this screen)."""
    names = {c.command for c in bot_module._BOT_COMMANDS}
    assert names == {"start", "history", "compare", "help", "privacy", "restart", "cancel", "shop", "terms"}


def test_register_commands_calls_set_my_commands_with_the_full_list():
    fake_bot = MagicMock()
    fake_bot.set_my_commands = AsyncMock()

    asyncio.run(bot_module._register_commands(fake_bot))

    fake_bot.set_my_commands.assert_awaited_once_with(bot_module._BOT_COMMANDS)


def test_register_commands_failure_is_swallowed_and_never_logs_token_or_raw_exception(caplog):
    """A registration failure must not crash startup, and the log line must
    never contain the exception's raw message (which, for a real Bot API
    error, could embed the request URL/token) -- only the exception type."""
    fake_bot = MagicMock()
    secret_looking_message = "boom 8269943156:AAE3SY7Q0tZ9iIqkX3ivyXBytr5qPdwJIrc leaked"
    fake_bot.set_my_commands = AsyncMock(side_effect=RuntimeError(secret_looking_message))

    with caplog.at_level(logging.WARNING, logger=bot_module.logger.name):
        asyncio.run(bot_module._register_commands(fake_bot))  # must not raise

    joined = " ".join(record.getMessage() for record in caplog.records)
    assert secret_looking_message not in joined
    assert "AAE3SY7Q0tZ9iIqkX3ivyXBytr5qPdwJIrc" not in joined
    assert "RuntimeError" in joined
