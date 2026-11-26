"""Site calibration: set TB thresholds on the hospital's own confirmed cases.

TB models lose accuracy when the population or X-ray machines change, so the
shipped thresholds are only a starting point. Calibration runs entirely on the
local server and writes a small YAML file the engine loads on start-up.

Input: a CSV with columns `filename,label` (label 1 = bacteriologically
confirmed TB, 0 = TB ruled out) and a folder of images.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .config import Calibration
from .engine import TriageEngine
from .metrics import operating_point, summary, threshold_for_sensitivity, threshold_for_specificity
from .schemas import Priority

log = logging.getLogger(__name__)

MIN_POSITIVES = 50


def read_labels(csv_path: Path, image_root: Path, group_column: str | None = None) -> list[tuple]:
    """Rows of (path, label) or, with group_column, (path, label, group)."""
    items = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            item = (Path(image_root) / row["filename"], int(row["label"]))
            items.append(item + (row[group_column],) if group_column else item)
    return items


def score_items(engine: TriageEngine, items: list[tuple], with_details: bool = False):
    ys, ss, abn, groups, prios, skipped = [], [], [], [], [], 0
    all_prios: list[tuple] = []  # (label, group, priority) including not-assessed films
    for path, label, *group in items:
        r = engine.triage(path, explain=False).result
        all_prios.append((label, group[0] if group else None, r.priority.value))
        if r.priority is Priority.NOT_ASSESSED or r.tb_score is None:
            skipped += 1
            continue
        ys.append(label)
        ss.append(r.tb_score)
        abn.append(r.abnormality_score)
        groups.append(group[0] if group else None)
        prios.append(r.priority.value)
    if with_details:
        return (np.array(ys), np.array(ss), np.array(abn, float), np.array(groups, object), skipped,
                np.array(prios, object), all_prios)
    return np.array(ys), np.array(ss), skipped


def evaluate(engine: TriageEngine, items: list[tuple], n_boot: int = 1000) -> dict:
    """Score a labelled set with the engine's current model and thresholds (no fitting)."""
    if engine.tb_head is None:
        raise ValueError("Evaluation needs a TB head")
    y, s, abn, groups, skipped, prios, all_prios = score_items(engine, items, with_details=True)
    th = engine.thresholds

    def shares(rows) -> dict:
        n = len(rows)
        return {"n": n, **{p.value: round(sum(r == p.value for r in rows) / n, 3) for p in Priority}} if n else {"n": 0}

    flagged = np.isin(prios, ["urgent", "high", "abnormal"]).astype(float)
    res = {
        "model": engine.model_info().model_dump(),
        "mode": th.mode,
        # every film, including not-assessed ones, by label and by group
        "priority_share_by_label": {str(k): shares([p for lab, _, p in all_prios if lab == k]) for k in (0, 1)},
        "priority_share_by_group": {g: shares([p for _, gg, p in all_prios if gg == g])
                                    for g in sorted({gg for _, gg, _ in all_prios if gg is not None})},
        # moved above routine (urgent/high/abnormal) vs the label, among assessed films
        "flagged_vs_label": {"sensitivity": round(float(flagged[y == 1].mean()), 3) if (y == 1).any() else None,
                             "specificity": round(float(1 - flagged[y == 0].mean()), 3) if (y == 0).any() else None},
        "thresholds": {"high": th.tb_high, "urgent": th.tb_urgent, "source": th.source},
        "not_assessed": skipped,
        "tb_score": summary(y, s, n_boot),
        "abnormality_score": summary(y, abn, n_boot),
        "at_high": operating_point(y, s, th.tb_high, n_boot),
        "at_urgent": operating_point(y, s, th.tb_urgent, n_boot),
        # what a site calibration on this data would give (optimistic: chosen on the same data)
        "at_local_90_sensitivity": operating_point(y, s, threshold_for_sensitivity(y, s, 0.90), n_boot),
    }
    if any(g is not None for g in groups):
        pos = y == 1
        res["tb_vs_each_negative_group"] = {}
        for g in sorted({g for g, p in zip(groups, pos) if not p}):
            mask = pos | (groups == g)
            res["tb_vs_each_negative_group"][g] = {
                "n_negative": int((groups[~pos] == g).sum()),
                **summary(y[mask], s[mask], n_boot),
                "specificity_at_high": round(float((s[~pos & (groups == g)] < th.tb_high).mean()), 3),
            }
        res["sensitivity_by_positive_group"] = {
            g: {"n": int((groups[pos] == g).sum()),
                "sensitivity_at_high": round(float((s[pos & (groups == g)] >= th.tb_high).mean()), 3)}
            for g in sorted({g for g, p in zip(groups, pos) if p})
        }
    return res


def calibrate(
    engine: TriageEngine,
    items: list[tuple[Path, int]],
    site: str,
    target_sensitivity: float = 0.90,
    urgent_specificity: float = 0.95,
    n_boot: int = 1000,
) -> Calibration:
    if engine.tb_head is None:
        raise ValueError("Calibration needs a TB head")
    y, s, skipped = score_items(engine, items)
    n_pos = int(y.sum())
    if n_pos < MIN_POSITIVES:
        log.warning("Only %d confirmed TB cases: thresholds will be unstable (aim for %d+)", n_pos, MIN_POSITIVES)
    high = threshold_for_sensitivity(y, s, target_sensitivity)
    urgent = max(threshold_for_specificity(y, s, urgent_specificity), high)
    return Calibration(
        site=site,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        backbone=engine.backbone.name,
        square=engine.settings.model.square,
        tb_head_version=engine.tb_head.version,
        tb_head_fingerprint=engine.tb_head.fingerprint,
        target_sensitivity=target_sensitivity,
        tb_threshold=high,
        tb_urgent_threshold=urgent,
        n_images=len(y),
        n_positive=n_pos,
        metrics={
            **summary(y, s, n_boot),
            "not_assessed": skipped,
            "high": operating_point(y, s, high, n_boot),
            "urgent": operating_point(y, s, urgent, n_boot),
        },
    )


def write_calibration(cal: Calibration, path: Path) -> None:
    Path(path).write_text(yaml.safe_dump(cal.model_dump(), sort_keys=False))
