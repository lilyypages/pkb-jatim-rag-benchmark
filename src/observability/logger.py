"""Structured JSON logger untuk request, latency, token usage, dan cost observability."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JSONEventLogger:
    """Menulis event terstruktur JSONL untuk audit eksperimen & backend API."""

    def __init__(self, log_path: Path | str | None = None, name: str = "pkb_jatim.events") -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(name)

    def log(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event_type": event_type,
            **payload,
        }
        line = json.dumps(entry, ensure_ascii=False)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        self.logger.debug(line)
        return entry
