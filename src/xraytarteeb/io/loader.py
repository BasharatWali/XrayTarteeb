"""Read DICOM, PNG or JPEG chest X-rays into a normalised grayscale array."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import pydicom
from PIL import Image

from pydicom.pixels import apply_modality_lut, apply_voi_lut

MAX_SIDE = 2048
MAX_PIXELS = 60_000_000  # refuse decompression bombs before decoding

Source = str | Path | bytes | BinaryIO


class ImageLoadError(ValueError):
    pass


@dataclass
class ImageMeta:
    source_name: str | None = None
    is_dicom: bool = False
    modality: str | None = None
    view_position: str | None = None
    body_part: str | None = None
    photometric: str | None = None
    patient_age_years: float | None = None
    study_uid: str | None = None
    series_uid: str | None = None
    sop_uid: str | None = None
    accession: str | None = None
    # Raw patient ID is kept in memory only, to derive a pseudonym. Never serialise it.
    patient_id: str | None = field(default=None, repr=False)
    original_shape: tuple[int, int] = (0, 0)


@dataclass
class LoadedImage:
    pixels: np.ndarray  # float32, HxW, [0, 1], bone bright (MONOCHROME2)
    meta: ImageMeta


def _read_bytes(source: Source) -> tuple[bytes, str | None]:
    if isinstance(source, (str, Path)):
        p = Path(source)
        return p.read_bytes(), p.name
    if isinstance(source, bytes):
        return source, None
    return source.read(), getattr(source, "name", None)


def _looks_like_dicom(data: bytes, name: str | None) -> bool:
    if len(data) >= 132 and data[128:132] == b"DICM":
        return True
    return bool(name) and name.lower().endswith((".dcm", ".dicom"))


def _str(ds, tag: str) -> str | None:
    v = ds.get(tag)
    v = str(v).strip() if v is not None else ""
    return v or None


def _age_years(ds) -> float | None:
    m = re.fullmatch(r"(\d{1,3})([DWMY])", (_str(ds, "PatientAge") or "").upper())
    if m:
        n, unit = int(m.group(1)), m.group(2)
        return {"D": n / 365.25, "W": n * 7 / 365.25, "M": n / 12, "Y": float(n)}[unit]
    birth = _str(ds, "PatientBirthDate")
    ref = _str(ds, "StudyDate") or _str(ds, "AcquisitionDate")
    try:
        b = date(int(birth[:4]), int(birth[4:6]), int(birth[6:8]))
        r = date(int(ref[:4]), int(ref[4:6]), int(ref[6:8]))
        return (r - b).days / 365.25
    except (TypeError, ValueError):
        return None


def _to_unit(arr: np.ndarray, robust: bool) -> np.ndarray:
    arr = arr.astype(np.float32)
    if robust:
        lo, hi = np.percentile(arr, (0.5, 99.5))
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def _dicom_pixels(ds) -> tuple[np.ndarray, bool]:
    rows, cols = int(ds.get("Rows", 0) or 0), int(ds.get("Columns", 0) or 0)
    frames = int(ds.get("NumberOfFrames", 1) or 1)
    if rows * cols * frames > MAX_PIXELS:
        raise ImageLoadError(f"DICOM is too large ({cols}x{rows}x{frames})")
    arr = ds.pixel_array
    if frames > 1:
        arr = arr[0]
    if arr.ndim == 3:  # colour secondary capture: average channels at full bit depth
        arr = arr.astype(np.float32).mean(-1)
        return _to_unit(arr, robust=False), False
    arr = apply_modality_lut(arr, ds)
    has_voi = "WindowCenter" in ds or "VOILUTSequence" in ds
    if has_voi:
        try:
            arr = apply_voi_lut(arr, ds, index=0)
        except Exception:  # noqa: BLE001 - invalid window (e.g. width 0): fall back to robust scaling
            has_voi = False
    return _to_unit(arr, robust=not has_voi), has_voi


def _load_dicom(data: bytes, name: str | None) -> LoadedImage:
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        pixels, _ = _dicom_pixels(ds)
    except ImageLoadError:
        raise
    except Exception as e:  # noqa: BLE001 - pydicom raises many types
        raise ImageLoadError(f"Could not decode DICOM pixel data ({type(e).__name__})") from e
    if pixels.ndim != 2 or min(pixels.shape) < 1 or not np.isfinite(pixels).all():
        raise ImageLoadError("DICOM pixel data has an unsupported shape or values")

    photometric = _str(ds, "PhotometricInterpretation")
    if photometric == "MONOCHROME1":
        pixels = 1.0 - pixels

    meta = ImageMeta(
        source_name=name,
        is_dicom=True,
        modality=_str(ds, "Modality"),
        view_position=(_str(ds, "ViewPosition") or "").upper() or None,
        body_part=(_str(ds, "BodyPartExamined") or "").upper() or None,
        photometric=photometric,
        patient_age_years=_age_years(ds),
        study_uid=_str(ds, "StudyInstanceUID"),
        series_uid=_str(ds, "SeriesInstanceUID"),
        sop_uid=_str(ds, "SOPInstanceUID"),
        accession=_str(ds, "AccessionNumber"),
        patient_id=_str(ds, "PatientID"),
        original_shape=tuple(pixels.shape),
    )
    return LoadedImage(limit_size(pixels, MAX_SIDE).astype(np.float32), meta)


def _load_raster(data: bytes, name: str | None) -> LoadedImage:
    try:
        with Image.open(io.BytesIO(data)) as probe:  # reads the header only
            w, h = probe.size
    except Exception as e:  # noqa: BLE001
        raise ImageLoadError("Unsupported or corrupt image file") from e
    if w * h > MAX_PIXELS:
        raise ImageLoadError(f"Image is too large ({w}x{h})")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageLoadError("Unsupported or corrupt image file")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        pixels = img.astype(np.float32) / 255.0
    else:
        pixels = _to_unit(img, robust=False)
    meta = ImageMeta(source_name=name, original_shape=tuple(pixels.shape))
    return LoadedImage(limit_size(pixels, MAX_SIDE).astype(np.float32), meta)


def load_image(source: Source, filename: str | None = None) -> LoadedImage:
    try:
        data, name = _read_bytes(source)
    except OSError as e:
        raise ImageLoadError(f"Could not read file ({type(e).__name__})") from e
    name = filename or name
    if not data:
        raise ImageLoadError("Empty file")
    if _looks_like_dicom(data, name):
        return _load_dicom(data, name)
    try:
        return _load_raster(data, name)
    except ImageLoadError as raster_error:
        try:
            return _load_dicom(data, name)  # DICOM without preamble
        except ImageLoadError:
            raise raster_error from None
