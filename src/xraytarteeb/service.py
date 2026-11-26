"""TriageService: engine + worklist + audit log + event sinks.

This is the single entry point the rest of a hospital system talks to, whether
through the Python API, REST, DICOM, a watched folder or the UI.
"""

from __future__ import annotations

import logging

from .audit import AuditLog
from .config import Settings
from .engine import TriageEngine, TriageOutput, sort_outputs
from .integrations.sinks import ResultSink, build_sinks
from .io.loader import Source
from .schemas import Review
from .worklist import Worklist

log = logging.getLogger(__name__)


class TriageService:
    def __init__(
        self,
        settings: Settings | None = None,
        engine: TriageEngine | None = None,
        sinks: list[ResultSink] | None = None,
    ):
        self.settings = s = settings or Settings.load()
        self.engine = engine or TriageEngine(s)
        self.worklist = Worklist(s.data_dir, s.triage.routine_max_wait_minutes, s.privacy.store_previews)
        self.audit = AuditLog(s.data_dir / "audit.jsonl")
        self.sinks = sinks if sinks is not None else build_sinks(
            s.sinks, s.data_dir, s.privacy.allow_remote_sinks, s.privacy.export_source_names)

    def process(self, source: Source, filename: str | None = None, channel: str = "python") -> TriageOutput:
        out = self.engine.triage(source, filename)
        self.worklist.add(out.result, out.image, out.overlay())
        self.audit.triage(out.result, channel)
        for sink in self.sinks:
            try:
                sink.emit(out.result)
            except Exception as e:  # noqa: BLE001 - keep the result even if a sink fails
                log.error("sink %s failed: %s", type(sink).__name__, type(e).__name__)
        return out

    def process_many(self, items: list[tuple[Source, str | None]], channel: str = "python") -> list[TriageOutput]:
        return sort_outputs([self.process(src, name, channel) for src, name in items])

    def review(self, result_id: str, review: Review) -> bool:
        ok = self.worklist.review(result_id, review)
        if ok:
            r = self.worklist.get(result_id)
            self.audit.write("review", result_id=result_id, subject_ref=r.study.subject_ref if r else None,
                             ai_priority=r.priority.value if r else None, decision=review.decision.value,
                             reviewer=review.reviewer)
        return ok
