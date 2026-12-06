"""Middleware pencatatan log API, header X-Request-ID/X-Process-Time-Ms, & penyimpanan trace."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware


LOGGER = logging.getLogger("pkb_jatim.api.middleware")


class TraceStore:
    """Ring-buffer trace in-memory + append JSONL untuk tab Observability Tahap 7."""

    def __init__(self, log_path: Path | str = "app/demo_artifacts/api_traces.jsonl", max_items: int = 100) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._items: deque[dict[str, Any]] = deque(maxlen=max_items)
        self._load_recent()

    def _load_recent(self) -> None:
        if not self.log_path.is_file():
            return
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()[-100:]
            for ln in lines:
                if ln.strip():
                    self._items.append(json.loads(ln))
        except Exception:
            pass

    def record(self, entry: dict[str, Any]) -> None:
        self._items.append(entry)
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as exc:
            LOGGER.warning("Gagal menulis api_traces.jsonl: %s", exc)

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        items = list(self._items)
        return list(reversed(items[-limit:]))


class RequestObservabilityMiddleware(BaseHTTPMiddleware):
    """Tambahkan X-Request-ID & X-Process-Time-Ms pada setiap respons HTTP FastAPI."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        req_id = f"req_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        LOGGER.info("%s %s -> %s (%.1f ms) [%s]", request.method, request.url.path, response.status_code, elapsed_ms, req_id)
        return response
