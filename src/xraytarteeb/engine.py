"""TriageEngine: load -> quality checks -> model -> heatmap -> priority.

Pure computation with no storage or network side effects; see service.py for
the worklist, audit log and event sinks.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from . import __version__
from .config import Settings
from .explain import grad_cam, overlay
from .io import ImageLoadError, Pseudonymizer, load_image
from .io.loader import ImageMeta, Source, limit_size
from .models import (
    Backbone, FeatureReference, TBHead, XRVAutoencoderOOD, check_weights, load_backbone, verify_weights,
    weight_files,
)
from .preprocess import heatmap_to_image, to_tensor
from .quality import metadata_flags, ood_flag, pixel_flags
from .schemas import ModelInfo, Priority, QualityFlag, StudyRef, TriageResult
from .triage import Thresholds, TriagePolicy

log = logging.getLogger(__name__)

DISPLAY_MAX_SIDE = 1024


class CalibrationMismatchError(ValueError):
    pass


@dataclass
class TriageOutput:
    result: TriageResult
    image: np.ndarray | None = None  # [0,1] grayscale for display
    heatmap: np.ndarray | None = None  # [0,1], same shape as image

    def overlay(self) -> np.ndarray | None:
        if self.image is None or self.heatmap is None:
            return None
        return overlay(self.image, self.heatmap)


class TriageEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        backbone: Backbone | None = None,
        tb_head: TBHead | None = None,
        feature_ref: FeatureReference | None = None,
        ae: XRVAutoencoderOOD | None = None,
        load_defaults: bool = True,
    ):
        self.settings = s = settings or Settings.load()
        if s.model.num_threads:
            torch.set_num_threads(s.model.num_threads)

        if backbone is None:
            check_weights(s.model.backbone, s.model_dir, s.quality.ae_check, s.privacy.offline)
            backbone = load_backbone(s.model.backbone, s.model_dir)
            verify_weights(weight_files(s.model.backbone, s.model_dir, False))  # covers a fresh download
        self.device = s.device
        self.backbone = backbone.to(self.device)
        module = getattr(backbone, "model", None)
        if isinstance(module, torch.nn.Module):
            module.requires_grad_(False)

        if tb_head is None and load_defaults and (path := s.tb_head_path()):
            tb_head = TBHead.load(path)
        if tb_head is not None:
            _check_head(tb_head, backbone)
            if tb_head.meta.get("square", s.model.square) != s.model.square:
                raise ValueError(f"TB head {tb_head.name} was trained with square={tb_head.meta['square']}, "
                                 f"but model.square is {s.model.square}")
        else:
            log.warning("No TB head loaded: running in abnormality-only mode")
        self.tb_head = tb_head

        if feature_ref is None and load_defaults and s.quality.feature_check:
            if not (path := s.feature_ref_path()):
                raise FileNotFoundError(
                    f"quality.feature_check is on but there is no feature reference for "
                    f"{s.model.backbone}/{s.model.square}. Create one with `train-tb-head --feature-ref-out`, "
                    "or set quality.feature_check: false to run without the chest X-ray check."
                )
            feature_ref = FeatureReference.load(path)
        if feature_ref is not None and (feature_ref.backbone, feature_ref.square) != (backbone.name, s.model.square):
            raise ValueError(f"Feature reference is for {feature_ref.backbone}/{feature_ref.square}")
        self.feature_ref = feature_ref
        if s.quality.feature_threshold is not None and feature_ref is not None:
            feature_ref.threshold = s.quality.feature_threshold

        if ae is None and load_defaults and s.quality.ae_check:
            ae = XRVAutoencoderOOD(s.model_dir).to(self.device)
            verify_weights(weight_files(s.model.backbone, s.model_dir, True))
        self.ae = ae

        self.calibration = s.load_calibration()
        self.policy = TriagePolicy(self._thresholds())
        self.pseudonymizer = Pseudonymizer.from_key_file(s.privacy.pseudonym_key_file)
        self._lock = threading.Lock()

    def _thresholds(self) -> Thresholds:
        t, head, cal = self.settings.triage, self.tb_head, self.calibration
        high = urgent = None
        source = "no TB head"
        if head is not None:
            high, urgent = head.thresholds.get("high"), head.thresholds.get("urgent")
            source = f"{head.name} default, not calibrated for this site"
            if t.tb_threshold is not None or t.tb_urgent_threshold is not None:
                high = t.tb_threshold if t.tb_threshold is not None else high
                urgent = t.tb_urgent_threshold if t.tb_urgent_threshold is not None else urgent
                source = "config override"
            if cal is not None:
                running = (self.backbone.name, self.settings.model.square, head.fingerprint)
                if (cal.backbone, cal.square, cal.tb_head_fingerprint) != running:
                    raise CalibrationMismatchError(
                        f"Site calibration was made for {cal.backbone}/{cal.square}/head {cal.tb_head_fingerprint}, "
                        f"but the engine runs {'/'.join(running)}. Re-run calibration."
                    )
                high, urgent = cal.tb_threshold, cal.tb_urgent_threshold
                source = f"site calibration '{cal.site}' {cal.created_at[:10]}"
        elif cal is not None:
            raise CalibrationMismatchError("A site calibration is configured but no TB head is loaded")
        if t.mode == "general":
            unknown = sorted(set(t.urgency_tiers) - set(self.backbone.labels))
            if unknown:
                log.warning("urgency_tiers name findings this backbone does not produce: %s", unknown)
            critical = [k for k, v in t.urgency_tiers.items() if v == "critical"]
            abnormal = [k for k, v in t.urgency_tiers.items() if v != "ignore"]
        else:
            critical, abnormal = t.critical_findings, t.abnormality_findings
        return Thresholds(
            tb_high=high, tb_urgent=urgent, abnormality=t.abnormality_threshold,
            finding_flag=t.finding_flag_threshold, critical=t.critical_threshold,
            critical_findings=critical, abnormality_findings=abnormal, source=source,
            mode=t.mode, urgency_tiers=dict(t.urgency_tiers),
        )

    @property
    def thresholds(self) -> Thresholds:
        return self.policy.th

    def model_info(self) -> ModelInfo:
        cal = self.calibration
        return ModelInfo(
            package_version=__version__,
            backbone=self.backbone.name,
            tb_head=self.tb_head.name if self.tb_head else None,
            calibration=f"{cal.site}@{cal.created_at[:10]}" if cal else "uncalibrated",
        )

    def _study_ref(self, meta: ImageMeta) -> StudyRef:
        return StudyRef(
            study_instance_uid=meta.study_uid, series_instance_uid=meta.series_uid,
            sop_instance_uid=meta.sop_uid, accession_number=meta.accession,
            subject_ref=self.pseudonymizer.ref(meta.patient_id), source_name=meta.source_name,
            modality=meta.modality, view_position=meta.view_position,
            patient_age_years=None if meta.patient_age_years is None else round(meta.patient_age_years, 1),
        )

    def _not_assessed(self, study: StudyRef, flags: list[QualityFlag], timings: dict, image=None) -> TriageOutput:
        d = self.policy.decide(None, {}, flags)
        r = TriageResult(study=study, priority=d.priority, mode=self.thresholds.mode, reasons=d.reasons,
                         quality_flags=flags,
                         model=self.model_info(), timings_ms=timings)
        return TriageOutput(r, image)

    def triage(self, source: Source, filename: str | None = None, explain: bool | None = None) -> TriageOutput:
        """Never raises. Any failure becomes a NOT_ASSESSED result, read before routine."""
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        explain = self.settings.explain.enabled if explain is None else explain
        name = filename or (Path(source).name if isinstance(source, (str, Path)) else None)
        study, display = StudyRef(source_name=name), None
        try:
            img = load_image(source, filename)
            timings["load"] = _ms(t0)
            study = self._study_ref(img.meta)
            display = limit_size(img.pixels, DISPLAY_MAX_SIDE)
            with self._lock:
                return self._run(img, study, display, explain, timings, t0)
        except ImageLoadError as e:
            flag = QualityFlag(code="decode_error", message=str(e), blocking=True)
        except Exception as e:  # noqa: BLE001 - one bad image must not stop a batch
            # Messages and tracebacks can contain file paths (and so patient names): type only.
            log.error("triage failed for one image: %s", type(e).__name__)
            log.debug("triage failure detail", exc_info=True)
            flag = QualityFlag(code="processing_error", blocking=True,
                               message="Internal error while processing this image")
        return self._not_assessed(study, [flag], {"total": _ms(t0)}, display)

    def _run(self, img, study, display, explain, timings, t0) -> TriageOutput:
        s = self.settings
        flags = metadata_flags(img.meta, s.quality) + pixel_flags(img.pixels, img.meta, s.quality)
        x, sqmap = to_tensor(img.pixels, self.backbone.input_size, s.model.square)
        x = x.to(self.device)

        if self.ae is not None and not any(f.blocking for f in flags):
            t = time.perf_counter()
            x224 = x if x.shape[-1] == 224 else to_tensor(img.pixels, 224, s.model.square)[0]
            err = self.ae.score(x224)
            timings["quality"] = _ms(t)
            if flag := ood_flag(err, s.quality.ae_threshold, "autoencoder"):
                flags.append(flag)

        if any(f.blocking for f in flags):
            timings["total"] = _ms(t0)
            return self._not_assessed(study, flags, timings, display)

        t = time.perf_counter()
        with torch.no_grad():
            fm = self.backbone.features(x)
        # Grad-CAM only needs gradients from the score back to the feature map,
        # so autograd tracks just the light head, not the whole network.
        fm = fm.detach().requires_grad_(explain)
        with torch.set_grad_enabled(explain):
            out = self.backbone.head(fm)
            probs = self.backbone.finding_scores(out.logits)[0]
            tb_logit = None
            if self.tb_head is not None:
                head_x = out.logits if self.tb_head.input == "finding_logits" else out.pooled
                tb_logit = self.tb_head.logit(head_x)[0]
        finding_scores = {k: float(v) for k, v in zip(self.backbone.labels, probs.detach().cpu())}
        tb_score = float(torch.sigmoid(tb_logit.detach())) if tb_logit is not None else None
        if not all(np.isfinite(v) for v in finding_scores.values()) or (tb_score is not None and not np.isfinite(tb_score)):
            raise ValueError("model produced non-finite scores")
        timings["model"] = _ms(t)

        if self.feature_ref is not None:
            dist = self.feature_ref.distance(out.pooled[0].detach().cpu().numpy())
            if flag := ood_flag(dist, self.feature_ref.threshold, "feature"):
                flags.append(flag)
                timings["total"] = _ms(t0)
                return self._not_assessed(study, flags, timings, display)

        d = self.policy.decide(tb_score, finding_scores, flags)

        heatmap, target_name = None, None
        if explain:
            t = time.perf_counter()
            target, target_name = self._cam_target(tb_logit, tb_score, d, out.logits[0], finding_scores)
            if target is not None:
                cam = grad_cam(out.feature_map, target)
                heatmap = cv2.resize(heatmap_to_image(cam, sqmap), display.shape[::-1])
            timings["explain"] = _ms(t)

        timings["total"] = _ms(t0)
        r = TriageResult(
            study=study, priority=d.priority, mode=self.thresholds.mode, rank_score=d.rank_score,
            tb_score=tb_score,
            abnormality_score=d.abnormality_score, findings=d.findings, reasons=d.reasons,
            quality_flags=flags, heatmap_target=target_name, model=self.model_info(), timings_ms=timings,
        )
        return TriageOutput(r, display, heatmap)

    def _cam_target(self, tb_logit, tb_score, d, logits, finding_scores):
        """Choose what the heatmap explains.

        auto: only studies moved up (URGENT/HIGH) get a heatmap, and it explains
        the reason they moved: a critical finding, then TB, then the top flagged
        finding. Grad-CAM always shows some hotspot, so a heatmap on a routine
        film could be mistaken for a lesion.
        """
        mode, th = self.settings.explain.target, self.thresholds
        finding = lambda f: (logits[self.backbone.labels.index(f.label)], f.label)  # noqa: E731
        if mode == "tb":
            return (tb_logit, "TB score") if tb_logit is not None else (None, None)
        if mode == "top_finding":
            return finding(d.findings[0]) if d.findings else (None, None)
        if d.priority not in (Priority.URGENT, Priority.HIGH):
            return None, None
        crit = next((f for f in d.findings
                     if f.label in th.critical_findings and finding_scores[f.label] >= th.critical), None)
        if crit is not None:
            return finding(crit)
        if tb_logit is not None and th.tb_high is not None and tb_score >= th.tb_high:
            return tb_logit, "TB score"
        top = next((f for f in d.findings if f.flagged and f.label in th.abnormality_findings), None)
        return finding(top) if top is not None else (None, None)

    def triage_many(self, sources: list[Source], explain: bool | None = None) -> list[TriageOutput]:
        outs = [self.triage(src, explain=explain) for src in sources]
        return sort_outputs(outs)


def _check_head(head: TBHead, backbone: Backbone) -> None:
    if head.backbone != backbone.name:
        raise ValueError(f"TB head {head.name} was trained for {head.backbone}, not {backbone.name}")
    if head.input == "finding_logits":
        if len(head.coef) != len(backbone.labels) or (head.labels and head.labels != list(backbone.labels)):
            raise ValueError(f"TB head {head.name} expects findings {head.labels}, backbone gives {backbone.labels}")
    elif len(head.coef) != backbone.feature_dim:
        raise ValueError(f"TB head {head.name} expects {len(head.coef)} features, backbone gives {backbone.feature_dim}")


def sort_key(r: TriageResult):
    return (r.priority.rank, -(r.rank_score or 0.0), r.created_at)


def sort_outputs(outs: list[TriageOutput]) -> list[TriageOutput]:
    return sorted(outs, key=lambda o: sort_key(o.result))


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


__all__ = ["CalibrationMismatchError", "Priority", "TriageEngine", "TriageOutput", "sort_outputs"]
