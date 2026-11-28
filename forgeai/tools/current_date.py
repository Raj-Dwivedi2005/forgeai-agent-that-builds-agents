"""Current date and time tool."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def run_current_date() -> dict[str, Any]:
    """Return current UTC and local date/time strings."""
    now_utc = datetime.now(UTC)
    now_local = datetime.now().astimezone()
    return {
        "tool": "current_date",
        "ok": True,
        "utc_date": now_utc.strftime("%Y-%m-%d"),
        "utc_iso": now_utc.isoformat(timespec="seconds"),
        "local_date": now_local.strftime("%Y-%m-%d"),
        "local_iso": now_local.isoformat(timespec="seconds"),
    }
