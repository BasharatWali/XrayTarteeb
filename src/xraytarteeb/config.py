"""Settings loaded from YAML, with a few environment overrides for containers.

Precedence: defaults < YAML file (--config or XRT_CONFIG) < environment.
A site calibration file, when present, overrides the TB thresholds.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ASSETS = Path(__file__).parent / "assets"

BACKBONES = ("xrv-densenet121-res224-all", "xrv-resnet50-res512-all")

DEFAULT_ABNORMALITY_FINDINGS = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax", "Edema",
    "Emphysema", "Fibrosis", "Effusion", "Pneumonia", "Pleural_Thickening",
    "Cardiomegaly", "Nodule", "Mass", "Lung Lesion", "Lung Opacity",
]


class ModelConfig(BaseModel):
    backbone: Literal["xrv-densenet121-res224-all", "xrv-resnet50-res512-all"] = "xrv-densenet121-res224-all"
    model_dir: Path = Path("~/.cache/xraytarteeb/weights")
    tb_head: Path | None = Field(None, description="TB head JSON; defaults to the bundled head for the backbone")
    square: Literal["pad", "crop"] = Field("crop", description="crop matches XRV training and transferred better; pad keeps the full film")
    num_threads: int | None = None
    device: str = Field("cpu", description='"cpu" (hospital default), "cuda", or "auto" (GPU if available)')


class QualityConfig(BaseModel):
    feature_check: bool = Field(True, description="Distance to reference chest X-ray features; free, uses the main pass")
    feature_threshold: float | None = Field(None, description="None = value stored with the bundled reference")
    ae_check: bool = Field(False, description="Autoencoder check; about 0.4 s per image on CPU, mostly redundant")
    ae_threshold: float = Field(0.037, description="About the maximum seen on 800 training chest X-rays")
    min_side_px: int = 256
    min_contrast_std: float = 0.04
    min_age_years: float = 15
    allowed_modalities: list[str] = ["CR", "DX", "DR"]
    blocked_views: list[str] = ["LL", "RL", "LAT", "LATERAL", "LLD", "RLD", "RLO", "LLO", "RAO", "LAO", "OBL"]


# DRAFT urgency tiers for general mode. Not clinically validated: a radiologist must review
# and sign off this mapping before use. "ignore" = too unreliable or not a triage signal.
DEFAULT_URGENCY_TIERS = {
    "Pneumothorax": "critical",
    "Consolidation": "urgent", "Pneumonia": "urgent", "Effusion": "urgent", "Edema": "urgent",
    "Mass": "urgent", "Lung Opacity": "urgent", "Infiltration": "urgent", "Enlarged Cardiomediastinum": "urgent",
    "Cardiomegaly": "non_urgent", "Emphysema": "non_urgent", "Fibrosis": "non_urgent",
    "Pleural_Thickening": "non_urgent", "Nodule": "non_urgent", "Lung Lesion": "non_urgent",
    "Atelectasis": "non_urgent",
    "Hernia": "ignore", "Fracture": "ignore",
}


class TriageConfig(BaseModel):
    mode: Literal["tb_screening", "general"] = Field(
        "tb_screening", description="tb_screening: TB-focused (WHO CAD scope). general: draft urgency tiers by finding")
    urgency_tiers: dict[str, Literal["critical", "urgent", "non_urgent", "ignore"]] = Field(
        default_factory=lambda: dict(DEFAULT_URGENCY_TIERS), description="General mode only; DRAFT, needs clinical sign-off")
    tb_threshold: float | None = Field(None, description="HIGH at or above; None = TB head default")
    tb_urgent_threshold: float | None = Field(None, description="URGENT at or above; None = TB head default")
    abnormality_threshold: float = 0.75
    abnormality_findings: list[str] = DEFAULT_ABNORMALITY_FINDINGS
    finding_flag_threshold: float = 0.75
    critical_findings: list[str] = ["Pneumothorax"]
    critical_threshold: float = 0.85
    routine_max_wait_minutes: int | None = Field(240, description="Routine studies older than this are read with HIGH")


class ExplainConfig(BaseModel):
    enabled: bool = Field(False, description="Model-attention heatmaps. Opt-in: in testing they did not locate "
                                             "lesions better than a fixed map of typical TB sites (docs/results.md §9)")
    target: Literal["auto", "tb", "top_finding"] = "auto"


class PrivacyConfig(BaseModel):
    offline: bool = Field(True, description="Never download anything at runtime")
    pseudonym_key_file: Path = Path("~/.config/xraytarteeb/pseudonym.key")
    allow_remote_sinks: bool = Field(False, description="If false, sinks may only target private/loopback addresses")
    export_source_names: bool = Field(False, description="File names can contain patient names; keep them out of events")
    store_previews: bool = True


class StorageConfig(BaseModel):
    data_dir: Path = Path("./xrt_data")


class SinkConfig(BaseModel):
    kind: Literal["jsonl", "webhook", "fhir"]
    path: Path | None = None
    url: str | None = None
    headers: dict[str, str] = {}
    timeout_s: float = 5.0


class ApiConfig(BaseModel):
    api_key_env: str = "XRT_API_KEY"
    require_api_key: bool = Field(True, description="Refuse to start the API without a key")
    max_upload_mb: int = 64
    max_files: int = 20
    ui_auth_env: str = Field("XRT_UI_AUTH", description='Gradio logins as "user:pass,user2:pass2"')


class Calibration(BaseModel):
    site: str
    created_at: str
    backbone: str
    square: str
    tb_head_version: str
    tb_head_fingerprint: str
    target_sensitivity: float
    tb_threshold: float
    tb_urgent_threshold: float
    n_images: int
    n_positive: int
    metrics: dict = {}


class Settings(BaseModel):
    model: ModelConfig = ModelConfig()
    quality: QualityConfig = QualityConfig()
    triage: TriageConfig = TriageConfig()
    explain: ExplainConfig = ExplainConfig()
    privacy: PrivacyConfig = PrivacyConfig()
    storage: StorageConfig = StorageConfig()
    api: ApiConfig = ApiConfig()
    sinks: list[SinkConfig] = []
    site_calibration: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        path = path or os.environ.get("XRT_CONFIG")
        data: dict = {}
        if path:
            with open(Path(path).expanduser()) as fh:
                data = yaml.safe_load(fh) or {}
        s = cls.model_validate(data)
        env = os.environ
        if "XRT_DATA_DIR" in env:
            s.storage.data_dir = Path(env["XRT_DATA_DIR"])
        if "XRT_MODEL_DIR" in env:
            s.model.model_dir = Path(env["XRT_MODEL_DIR"])
        if "XRT_OFFLINE" in env:
            s.privacy.offline = env["XRT_OFFLINE"].lower() in ("1", "true", "yes")
        if "XRT_SITE_CALIBRATION" in env:
            s.site_calibration = Path(env["XRT_SITE_CALIBRATION"])
        return s

    @property
    def device(self) -> str:
        if self.model.device == "auto":
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.model.device

    @property
    def model_dir(self) -> Path:
        return self.model.model_dir.expanduser()

    @property
    def data_dir(self) -> Path:
        return self.storage.data_dir.expanduser()

    def tb_head_path(self) -> Path | None:
        if self.model.tb_head:
            return self.model.tb_head.expanduser()
        bundled = ASSETS / f"tb_head_{self.model.backbone}.json"
        return bundled if bundled.exists() else None

    def feature_ref_path(self) -> Path | None:
        p = ASSETS / f"feature_ref_{self.model.backbone}_{self.model.square}.json"
        return p if p.exists() else None

    def load_calibration(self) -> Calibration | None:
        if not self.site_calibration:
            return None
        with open(self.site_calibration.expanduser()) as fh:
            return Calibration.model_validate(yaml.safe_load(fh))
