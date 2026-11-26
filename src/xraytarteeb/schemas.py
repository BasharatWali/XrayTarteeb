"""Data contract shared by the engine, API, UI and integrations.

Other services in the hospital system depend on these models, so changes
that break existing fields must bump SCHEMA_VERSION.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.1"  # 1.1: Priority.ABNORMAL and TriageResult.mode (additive)

DISCLAIMER = (
    "Triage aid only. This is not a diagnosis. "
    "A qualified reader must review every image regardless of its priority."
)


class Priority(str, Enum):
    """Reading priority. Lower rank is read first."""

    URGENT = "urgent"
    HIGH = "high"
    NOT_ASSESSED = "not_assessed"  # AI could not assess; never pushed below routine
    ABNORMAL = "abnormal"  # general mode only: non-urgent findings
    ROUTINE = "routine"

    @property
    def rank(self) -> int:
        return {"urgent": 1, "high": 2, "not_assessed": 3, "abnormal": 4, "routine": 5}[self.value]


class QualityFlag(BaseModel):
    code: str
    message: str
    blocking: bool = Field(description="If true the AI scores are withheld and the study is NOT_ASSESSED")


class Finding(BaseModel):
    label: str
    score: float = Field(ge=0, le=1, description="0.5 is the model's own operating point for this finding")
    flagged: bool


class StudyRef(BaseModel):
    """Identifiers that link a result back to the image in PACS/RIS.

    The raw patient ID is never stored. subject_ref is a keyed hash that is
    stable within one site and meaningless outside it.
    """

    study_instance_uid: str | None = None
    series_instance_uid: str | None = None
    sop_instance_uid: str | None = None
    accession_number: str | None = None
    subject_ref: str | None = None
    source_name: str | None = None
    modality: str | None = None
    view_position: str | None = None
    patient_age_years: float | None = None


class ModelInfo(BaseModel):
    package_version: str
    backbone: str
    tb_head: str | None = None
    calibration: str = "uncalibrated"


class TriageResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    result_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    study: StudyRef = Field(default_factory=StudyRef)
    priority: Priority
    mode: str = Field("tb_screening", description="Triage mode that produced the priority")
    rank_score: float | None = Field(None, description="Orders studies within the same priority tier")
    tb_score: float | None = Field(None, description="TB head output; a ranking score, not a probability for your population")
    abnormality_score: float | None = None
    findings: list[Finding] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    quality_flags: list[QualityFlag] = Field(default_factory=list)
    heatmap_target: str | None = None
    model: ModelInfo
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER

    @property
    def flagged_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.flagged]


class ReviewDecision(str, Enum):
    """What the radiologist concluded, recorded for post-deployment monitoring."""

    TB_SUSPECTED = "tb_suspected"
    OTHER_ABNORMAL = "other_abnormal"
    NORMAL = "normal"
    UNREADABLE = "unreadable"


class Review(BaseModel):
    decision: ReviewDecision
    reviewer: str = Field(min_length=1, max_length=64)
    note: str | None = Field(None, max_length=1000)
