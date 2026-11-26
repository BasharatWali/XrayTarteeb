"""Priority policy: turn model scores into a reading priority with reasons.

Two modes share the same scores:

tb_screening (default; the scope of WHO's CAD recommendation)
  1. Any blocking quality flag  -> NOT_ASSESSED (read before routine).
  2. TB score >= urgent threshold, or a critical finding  -> URGENT.
  3. TB score >= TB threshold, or abnormality >= threshold -> HIGH.
  4. Otherwise -> ROUTINE.

general (hospital worklist; urgency tiers are a DRAFT needing clinical sign-off)
  1. Any blocking quality flag  -> NOT_ASSESSED.
  2. A critical-tier finding, or TB score >= urgent threshold -> URGENT.
  3. An urgent-tier finding, or TB score >= TB threshold -> HIGH.
  4. A non-urgent-tier finding -> ABNORMAL (read before ROUTINE).
  5. Otherwise -> ROUTINE.
  Within a tier, studies are ordered by the model's confidence in the findings that put
  them there. That is confidence that a finding is present, not how severe it is.

Nothing is ever labelled "normal".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import Finding, Priority, QualityFlag

TIERS = ("critical", "urgent", "non_urgent")


@dataclass
class Thresholds:
    tb_high: float | None
    tb_urgent: float | None
    abnormality: float
    finding_flag: float
    critical: float
    critical_findings: list[str] = field(default_factory=list)
    abnormality_findings: list[str] = field(default_factory=list)
    source: str = "config"
    mode: str = "tb_screening"
    urgency_tiers: dict[str, str] = field(default_factory=dict)


@dataclass
class Decision:
    priority: Priority
    rank_score: float | None
    abnormality_score: float | None
    findings: list[Finding]
    reasons: list[str]


class TriagePolicy:
    def __init__(self, th: Thresholds):
        if th.tb_high is not None and th.tb_urgent is not None and th.tb_urgent < th.tb_high:
            raise ValueError("tb_urgent threshold must be >= tb_high threshold")
        if th.mode not in ("tb_screening", "general"):
            raise ValueError(f"unknown triage mode {th.mode!r}")
        self.th = th

    def decide(
        self,
        tb_score: float | None,
        finding_scores: dict[str, float],
        flags: list[QualityFlag],
    ) -> Decision:
        th = self.th
        findings = sorted(
            (Finding(label=k, score=round(v, 4), flagged=v >= th.finding_flag) for k, v in finding_scores.items()),
            key=lambda f: f.score,
            reverse=True,
        )
        blocking = [f for f in flags if f.blocking]
        if blocking:
            return Decision(Priority.NOT_ASSESSED, None, None, [],
                            ["AI scores withheld: " + "; ".join(f.message for f in blocking)])
        if th.mode == "general":
            return self._general(tb_score, finding_scores, findings)
        return self._tb_screening(tb_score, finding_scores, findings)

    def _tb_reason(self, tb_score: float | None) -> tuple[str | None, str | None]:
        th = self.th
        if tb_score is None or th.tb_high is None:
            return None, None
        if th.tb_urgent is not None and tb_score >= th.tb_urgent:
            return "urgent", f"TB score {tb_score:.2f} at or above urgent threshold {th.tb_urgent:.2f} ({th.source})"
        if tb_score >= th.tb_high:
            return "high", f"TB score {tb_score:.2f} at or above threshold {th.tb_high:.2f} ({th.source})"
        return None, None

    def _tb_screening(self, tb_score, finding_scores, findings) -> Decision:
        th = self.th
        relevant = [finding_scores[k] for k in th.abnormality_findings if k in finding_scores]
        abn = max(relevant) if relevant else None
        reasons: list[str] = []
        tb_level, tb_text = self._tb_reason(tb_score)
        urgent, high = tb_level == "urgent", tb_level == "high"
        if tb_text:
            reasons.append(tb_text)

        for name in th.critical_findings:
            s = finding_scores.get(name)
            if s is not None and s >= th.critical:
                urgent = True
                reasons.append(f"Possible {name} (score {s:.2f}); critical finding")

        if abn is not None and abn >= th.abnormality:
            high = True
            top = [f for f in findings if f.flagged and f.label in th.abnormality_findings][:3]
            names = ", ".join(f"{f.label} {f.score:.2f}" for f in top) or "general abnormality"
            reasons.append(f"Abnormality score {abn:.2f} at or above {th.abnormality:.2f}: {names}")

        if urgent:
            priority = Priority.URGENT
        elif high:
            priority = Priority.HIGH
        else:
            priority = Priority.ROUTINE
            reasons.append("No score above triage thresholds; read in normal order (not a normal result)")

        rank = max([s for s in (tb_score, abn) if s is not None], default=None)
        return Decision(priority, None if rank is None else round(rank, 4),
                        None if abn is None else round(abn, 4), findings, reasons)

    def _general(self, tb_score, finding_scores, findings) -> Decision:
        th = self.th
        tiers = th.urgency_tiers
        hits: dict[str, list[tuple[str, float]]] = {t: [] for t in TIERS}
        for name, s in sorted(finding_scores.items(), key=lambda kv: -kv[1]):
            tier = tiers.get(name, "ignore")
            if tier == "ignore":
                continue
            if s >= (th.critical if tier == "critical" else th.finding_flag):
                hits[tier].append((name, s))
        used = [s for k, s in finding_scores.items() if tiers.get(k, "ignore") != "ignore"]
        abn = max(used) if used else None

        reasons: list[str] = []
        tb_level, tb_text = self._tb_reason(tb_score)
        if tb_text:
            reasons.append(tb_text + "; TB is treated as urgent for infection control")
        for tier in TIERS:
            if hits[tier]:
                names = ", ".join(f"{n} {s:.2f}" for n, s in hits[tier][:3])
                reasons.append(f"Possible {names}: {tier.replace('_', '-')} tier (draft mapping, needs clinical sign-off)")

        tb_vals = [tb_score] if tb_score is not None else []
        if hits["critical"] or tb_level == "urgent":
            priority = Priority.URGENT
            rank = max([s for _, s in hits["critical"]] + (tb_vals if tb_level == "urgent" else []))
        elif hits["urgent"] or tb_level == "high":
            priority = Priority.HIGH
            rank = max([s for _, s in hits["urgent"]] + (tb_vals if tb_level else []))
        elif hits["non_urgent"]:
            priority = Priority.ABNORMAL
            rank = max(s for _, s in hits["non_urgent"])
        else:
            priority = Priority.ROUTINE
            rank = max(used + tb_vals, default=None)
            reasons.append("No finding above triage thresholds; read in normal order (not a normal result)")
        return Decision(priority, None if rank is None else round(rank, 4),
                        None if abn is None else round(abn, 4), findings, reasons)
