"""SQLite worklist: stores results, orders the reading queue, records reviews.

Everything stays in the local data directory. The radiologist's decision is
stored next to the AI priority, which is what post-deployment monitoring needs.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from .schemas import Priority, Review, ReviewDecision, TriageResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    result_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    priority TEXT NOT NULL,
    rank_score REAL,
    tb_score REAL,
    abnormality_score REAL,
    study_uid TEXT,
    accession TEXT,
    result_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    review_decision TEXT,
    reviewer TEXT,
    review_note TEXT,
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_status ON results(status);
CREATE INDEX IF NOT EXISTS idx_study ON results(study_uid);
"""


class WorklistItem(BaseModel):
    position: int
    result_id: str
    priority: Priority
    effective_priority: Priority
    overdue: bool
    waiting_minutes: float
    rank_score: float | None
    tb_score: float | None
    abnormality_score: float | None
    top_findings: list[str]
    flags: list[str]
    accession_number: str | None
    source_name: str | None
    created_at: datetime


class Worklist:
    def __init__(self, data_dir: Path, routine_max_wait_minutes: int | None = None, store_previews: bool = True):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.previews = self.data_dir / "previews" if store_previews else None
        if self.previews:
            self.previews.mkdir(exist_ok=True)
        self.max_wait = routine_max_wait_minutes
        self._lock = threading.Lock()
        # WAL + busy timeout: the API, UI and DICOM containers may share this file.
        self._db = sqlite3.connect(self.data_dir / "worklist.sqlite3", check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=30000")
        with self._db:
            self._db.executescript(_SCHEMA)

    def add(self, result: TriageResult, image: np.ndarray | None = None, overlay: np.ndarray | None = None) -> None:
        r = result
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO results (result_id, created_at, priority, rank_score, tb_score,"
                " abnormality_score, study_uid, accession, result_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (r.result_id, r.created_at.isoformat(), r.priority.value, r.rank_score, r.tb_score,
                 r.abnormality_score, r.study.study_instance_uid, r.study.accession_number, r.model_dump_json()),
            )
        if self.previews is not None:
            if image is not None:
                cv2.imwrite(str(self.previews / f"{r.result_id}_image.png"), (np.clip(image, 0, 1) * 255).astype(np.uint8))
            if overlay is not None:
                cv2.imwrite(str(self.previews / f"{r.result_id}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    def get(self, result_id: str) -> TriageResult | None:
        row = self._db.execute("SELECT result_json FROM results WHERE result_id=?", (result_id,)).fetchone()
        return TriageResult.model_validate_json(row["result_json"]) if row else None

    def preview_path(self, result_id: str, kind: str = "overlay") -> Path | None:
        if self.previews is None or kind not in ("overlay", "image"):
            return None
        p = self.previews / f"{result_id}_{kind}.png"
        return p if p.exists() else None

    def items(self, status: str = "pending", limit: int = 200, now: datetime | None = None) -> list[WorklistItem]:
        """The queue in reading order.

        Order: effective priority, then studies on their own merit before overdue ones, then
        score, then age. ROUTINE, ABNORMAL and NOT_ASSESSED studies waiting longer than the limit are
        read as HIGH (overdue, oldest first), so nothing waits forever and a not-assessed
        study is never overtaken by a routine one that has waited less.
        Ordering uses light columns over every pending row; full results load only for the page.
        """
        now = now or datetime.now(timezone.utc)
        rows = self._db.execute(
            "SELECT result_id, created_at, priority, rank_score FROM results WHERE status=?", (status,)
        ).fetchall()
        keyed = []
        for row in rows:
            pr, created = Priority(row["priority"]), datetime.fromisoformat(row["created_at"])
            waited = (now - created).total_seconds() / 60
            overdue = (pr in (Priority.ROUTINE, Priority.ABNORMAL, Priority.NOT_ASSESSED)
                       and self.max_wait is not None and waited > self.max_wait)
            eff = Priority.HIGH if overdue else pr
            key = (eff.rank, int(overdue), 0.0 if overdue else -(row["rank_score"] or 0.0), created)
            keyed.append((key, row["result_id"], eff, overdue, waited))
        keyed.sort(key=lambda t: t[0])
        out = []
        for i, (_, rid, eff, od, w) in enumerate(keyed[:limit], 1):
            r = self.get(rid)
            out.append(WorklistItem(
                position=i, result_id=r.result_id, priority=r.priority, effective_priority=eff, overdue=od,
                waiting_minutes=round(w, 1), rank_score=r.rank_score, tb_score=r.tb_score,
                abnormality_score=r.abnormality_score,
                top_findings=[f.label for f in r.flagged_findings[:3]],
                flags=[q.code for q in r.quality_flags], accession_number=r.study.accession_number,
                source_name=r.study.source_name, created_at=r.created_at,
            ))
        return out

    def review(self, result_id: str, review: Review) -> bool:
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE results SET status='reviewed', review_decision=?, reviewer=?, review_note=?, reviewed_at=?"
                " WHERE result_id=?",
                (review.decision.value, review.reviewer, review.note,
                 datetime.now(timezone.utc).isoformat(), result_id),
            )
        return cur.rowcount == 1

    def stats(self) -> dict:
        q = self._db.execute
        by_priority = {r["priority"]: r["n"] for r in q("SELECT priority, COUNT(*) n FROM results GROUP BY priority")}
        total = sum(by_priority.values())
        reviewed = q(
            "SELECT priority, review_decision, COUNT(*) n FROM results WHERE status='reviewed'"
            " GROUP BY priority, review_decision"
        ).fetchall()
        table: dict[str, dict[str, int]] = {}
        for r in reviewed:
            table.setdefault(r["review_decision"], {})[r["priority"]] = r["n"]

        def caught(decision: ReviewDecision) -> dict | None:
            row = table.get(decision.value, {})
            n = sum(row.values())
            if not n:
                return None
            hit = row.get("urgent", 0) + row.get("high", 0)
            return {"n": n, "prioritised": hit, "rate": round(hit / n, 3)}

        return {
            "total": total,
            "by_priority": by_priority,
            "not_assessed_rate": round(by_priority.get("not_assessed", 0) / total, 3) if total else None,
            "reviewed": sum(sum(v.values()) for v in table.values()),
            "review_by_priority": table,
            # Share of radiologist-confirmed cases the AI had put in URGENT/HIGH.
            "tb_prioritised": caught(ReviewDecision.TB_SUSPECTED),
            "other_abnormal_prioritised": caught(ReviewDecision.OTHER_ABNORMAL),
        }

    def close(self) -> None:
        self._db.close()
