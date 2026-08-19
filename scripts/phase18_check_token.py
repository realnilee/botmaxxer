"""Phase 18: one-shot, secret-safe getMe check. Never prints the token or
any URL containing it -- only safe, non-secret fields from the Bot API
response (or the exception TYPE on failure, never its raw message, since
urllib errors can embed the request URL)."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telegram_bot.config import TELEGRAM_BOT_TOKEN

print("TELEGRAM_BOT_TOKEN:", "configured" if TELEGRAM_BOT_TOKEN else "missing")
if not TELEGRAM_BOT_TOKEN:
    sys.exit(1)

url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getMe"
try:
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode())
except Exception as exc:
    print("BOT API CALL: FAILED")
    print("error type:", type(exc).__name__)
    if hasattr(exc, "code"):
        print("http status:", exc.code)
    sys.exit(1)

if data.get("ok"):
    result = data["result"]
    print("BOT API CALL: SUCCESS")
    print("bot id:", result.get("id"))
    print("bot username:", result.get("username"))
    print("bot first_name:", result.get("first_name"))
    print("can_join_groups:", result.get("can_join_groups"))
    print("supports_inline_queries:", result.get("supports_inline_queries"))
else:
    print("BOT API CALL: NOT OK")
    print("description:", data.get("description"))
