"""Append-only JSON Lines audit log. Holds no direct identifiers: only result
IDs, pseudonymised subject refs, priorities and model versions."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from .schemas import TriageResult


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        line = json.dumps(rec, default=str)
        with self._lock, open(self.path, "a") as fh:
            fh.write(line + "\n")

    def triage(self, r: TriageResult, channel: str) -> None:
        self.write(
            "triage", channel=channel, result_id=r.result_id, subject_ref=r.study.subject_ref,
            priority=r.priority.value, tb_score=r.tb_score, abnormality_score=r.abnormality_score,
            flags=[f.code for f in r.quality_flags], model=r.model.model_dump(),
        )
