"""Input checks. A blocking flag withholds AI scores and marks the study
NOT_ASSESSED, which is read before routine studies, so a failure of the AI can
never push a patient down the queue."""

from __future__ import annotations

import numpy as np

from .config import QualityConfig
from .io.loader import ImageMeta
from .schemas import QualityFlag


def metadata_flags(meta: ImageMeta, cfg: QualityConfig) -> list[QualityFlag]:
    flags: list[QualityFlag] = []
    if meta.modality and meta.modality.upper() not in {m.upper() for m in cfg.allowed_modalities}:
        flags.append(QualityFlag(code="unsupported_modality", blocking=True,
                                 message=f"Modality {meta.modality} is not a radiograph"))
    if meta.view_position and meta.view_position.upper() in {v.upper() for v in cfg.blocked_views}:
        flags.append(QualityFlag(code="lateral_view", blocking=True,
                                 message=f"View {meta.view_position}: model supports frontal (PA/AP) views only"))
    if meta.body_part and not any(k in meta.body_part for k in ("CHEST", "THORAX", "LUNG")):
        flags.append(QualityFlag(code="body_part", blocking=False,
                                 message=f"BodyPartExamined is {meta.body_part}; check this is a chest image"))
    if meta.patient_age_years is not None and meta.patient_age_years < cfg.min_age_years:
        flags.append(QualityFlag(code="age_out_of_scope", blocking=True,
                                 message=f"Patient younger than {cfg.min_age_years:g}; outside intended use"))
    if meta.view_position == "AP":
        flags.append(QualityFlag(code="ap_view", blocking=False,
                                 message="AP film: heart size and some findings are less reliable"))
    return flags


def pixel_flags(pixels: np.ndarray, meta: ImageMeta, cfg: QualityConfig) -> list[QualityFlag]:
    flags: list[QualityFlag] = []
    h, w = meta.original_shape or pixels.shape
    if min(h, w) < cfg.min_side_px:
        flags.append(QualityFlag(code="low_resolution", blocking=True,
                                 message=f"Image is {w}x{h}px; at least {cfg.min_side_px}px per side is required"))
    if float(pixels.std()) < cfg.min_contrast_std:
        flags.append(QualityFlag(code="low_contrast", blocking=True,
                                 message="Image has almost no contrast; it may be blank or badly exposed"))
    ratio = max(h, w) / max(1, min(h, w))
    if ratio > 1.6:
        flags.append(QualityFlag(code="unusual_aspect", blocking=False,
                                 message=f"Aspect ratio {ratio:.2f} is unusual for a chest film"))
    return flags


def ood_flag(value: float, threshold: float, check: str) -> QualityFlag | None:
    if value > threshold:
        return QualityFlag(code="not_chest_xray", blocking=True,
                           message=f"Image does not look like a frontal chest X-ray to the model ({check} check)")
    return None
