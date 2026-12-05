"""Pencatat jejak proses end-to-end (query -> plan -> retrieval -> tools -> generation -> verifier -> answer)."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class TraceSpan:
    step: str
    duration_ms: float
    details: dict[str, Any] = field(default_factory=dict)


class RequestTracer:
    """In-memory structured trace recorder per permintaan (siap diserialisasi ke JSON & /traces API)."""

    def __init__(self, query: str, system_id: str) -> None:
        self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.query = query
        self.system_id = system_id
        self.spans: list[TraceSpan] = []
        self._start = time.perf_counter()

    def record(self, step: str, duration_ms: float, **details: Any) -> None:
        self.spans.append(TraceSpan(step=step, duration_ms=round(duration_ms, 2), details=details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "system_id": self.system_id,
            "query": self.query,
            "total_duration_ms": round((time.perf_counter() - self._start) * 1000.0, 2),
            "spans": [asdict(s) for s in self.spans],
        }
