"""Fixtures with a tiny fake backbone so tests run without model weights."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from xraytarteeb.config import Settings
from xraytarteeb.models import Backbone, BackboneOutput, TBHead

DX_STORAGE = "1.2.840.10008.5.1.4.1.1.1.1"
RAW_PATIENT_ID = "MRN-0042-SECRET"


class FakeBackbone(Backbone):
    name = "fake"
    input_size = 32
    feature_dim = 8
    labels = ["Pneumothorax", "Effusion", "Nodule"]

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.model = torch.nn.ModuleDict({
            "conv": torch.nn.Conv2d(1, 8, 3, padding=1),
            "fc": torch.nn.Linear(8, 3),
        })
        with torch.no_grad():
            for p in self.model.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)

    def features(self, x):
        return self.model["conv"](x / 1024)

    def head(self, fm):
        pooled = torch.relu(fm).mean((2, 3))
        return BackboneOutput(fm, pooled, self.model["fc"](pooled))

    def finding_scores(self, logits):
        return torch.sigmoid(logits)


def make_head(high=0.5, urgent=0.9, backbone="fake", input="pooled", labels=None) -> TBHead:
    dim = 8 if input == "pooled" else 3
    rng = np.random.default_rng(1)
    return TBHead(backbone=backbone, version="test", mean=np.zeros(dim), scale=np.ones(dim),
                  coef=rng.normal(size=dim), intercept=0.0, thresholds={"high": high, "urgent": urgent},
                  input=input, labels=labels if labels is not None else
                  (list(FakeBackbone.labels) if input == "finding_logits" else []))


def chest_like(h=320, w=280) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = 0.5 + 0.35 * np.sin(xx / 25.0) * np.cos(yy / 30.0)
    return np.clip(img + np.random.default_rng(0).normal(0, 0.02, img.shape), 0, 1)


def png_bytes(img01: np.ndarray, bits: int = 8) -> bytes:
    arr = (img01 * (255 if bits == 8 else 65535)).astype(np.uint8 if bits == 8 else np.uint16)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def dicom_bytes(img01: np.ndarray, photometric="MONOCHROME2", age="045Y", view="PA", modality="DX",
                patient_id=RAW_PATIENT_ID) -> bytes:
    arr = (img01 * 4095).astype(np.uint16)
    if photometric == "MONOCHROME1":
        arr = 4095 - arr
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = DX_STORAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = DX_STORAGE
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.AccessionNumber = "ACC123"
    ds.PatientID = patient_id
    ds.PatientName = "Test^Patient"
    ds.PatientAge = age
    ds.Modality = modality
    ds.ViewPosition = view
    ds.BodyPartExamined = "CHEST"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.storage.data_dir = tmp_path / "data"
    s.privacy.pseudonym_key_file = tmp_path / "key"
    s.quality.feature_check = False
    s.quality.ae_check = False
    s.triage.abnormality_findings = FakeBackbone.labels
    s.triage.critical_findings = []
    return s


@pytest.fixture
def engine(settings):
    from xraytarteeb.engine import TriageEngine

    return TriageEngine(settings, backbone=FakeBackbone(), tb_head=make_head(), load_defaults=False)


@pytest.fixture
def service(settings, engine):
    from xraytarteeb.service import TriageService

    return TriageService(settings, engine=engine, sinks=[])
