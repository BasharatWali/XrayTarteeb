"""TorchXRayVision backbones (Apache-2.0 code; see NOTICE for weight provenance)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .base import Backbone, BackboneOutput

XRV_WEIGHTS = {
    "xrv-densenet121-res224-all": "densenet121-res224-all",
    "xrv-resnet50-res512-all": "resnet50-res512-all",
}
AE_WEIGHTS = "101-elastic"

# TorchXRayVision weights are pickle-based .pt files, so they are checked against
# hashes pinned when first downloaded from the TorchXRayVision GitHub release (2026-11-14).
WEIGHT_SHA256 = {
    "nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt":
        "56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899",
    "pc-nih-rsna-siim-vin-resnet50-test512-e400-state.pt":
        "7724248ef6972be85a3e0d2fabe0a561634e11eb776d51b3999682c19fc596d9",
    "nihpcrsnamimic_ch-resnet101-2-ae-test2-elastic-e250.pt":
        "877ded430383a2bbce756737b316d76de42defed3079eebf2cce305f7be34df9",
}


class WeightsMissingError(FileNotFoundError):
    pass


class WeightsIntegrityError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _xrv():
    import torchxrayvision as xrv

    return xrv


def weight_files(backbone: str, model_dir: Path, include_ae: bool) -> list[Path]:
    xrv = _xrv()
    urls = [xrv.models.model_urls[XRV_WEIGHTS[backbone]]["weights_url"]]
    if include_ae:
        urls.append(xrv.autoencoders.model_urls[AE_WEIGHTS]["weights_url"])
    return [Path(model_dir) / os.path.basename(u) for u in urls]


def check_weights(backbone: str, model_dir: Path, include_ae: bool, offline: bool) -> None:
    """Raise if weights are missing in offline mode; verify the hash of every file present."""
    files = weight_files(backbone, model_dir, include_ae)
    missing = [p for p in files if not p.exists()]
    if missing and offline:
        raise WeightsMissingError(
            "Model weights not found and offline mode is on: "
            + ", ".join(str(p) for p in missing)
            + ". Run `xraytarteeb download-weights` on a machine with internet access "
            "and copy the model directory to this server."
        )
    verify_weights([p for p in files if p.exists()])


def verify_weights(paths: list[Path]) -> None:
    for p in paths:
        expected = WEIGHT_SHA256.get(p.name)
        if expected and _sha256(p) != expected:
            raise WeightsIntegrityError(f"{p} does not match its pinned SHA-256; refusing to load it")


class XRVDenseNet(Backbone):
    name = "xrv-densenet121-res224-all"
    input_size = 224
    feature_dim = 1024

    def __init__(self, model_dir: Path):
        xrv = _xrv()
        self.model = xrv.models.DenseNet(weights=XRV_WEIGHTS[self.name], cache_dir=str(model_dir)).eval()
        self.labels = list(self.model.pathologies)
        self._op_norm = xrv.models.op_norm

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.features(x)

    def head(self, fm: torch.Tensor) -> BackboneOutput:
        pooled = F.adaptive_avg_pool2d(F.relu(fm), 1).flatten(1)
        return BackboneOutput(fm, pooled, self.model.classifier(pooled))

    def finding_scores(self, logits: torch.Tensor) -> torch.Tensor:
        return self._op_norm(torch.sigmoid(logits), self.model.op_threshs)


class XRVResNet50(Backbone):
    name = "xrv-resnet50-res512-all"
    input_size = 512
    feature_dim = 2048

    def __init__(self, model_dir: Path):
        xrv = _xrv()
        self.wrapper = xrv.models.ResNet(weights=XRV_WEIGHTS[self.name], cache_dir=str(model_dir)).eval()
        self.model = self.wrapper.model
        self.labels = list(self.wrapper.pathologies)
        self._op_norm = xrv.models.op_norm

    def features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        return m.layer4(m.layer3(m.layer2(m.layer1(x))))

    def head(self, fm: torch.Tensor) -> BackboneOutput:
        pooled = torch.flatten(self.model.avgpool(fm), 1)
        return BackboneOutput(fm, pooled, self.model.fc(pooled))

    def finding_scores(self, logits: torch.Tensor) -> torch.Tensor:
        return self._op_norm(torch.sigmoid(logits), self.wrapper.op_threshs)

    def to(self, device: str) -> "XRVResNet50":
        self.wrapper.to(device)  # op_threshs is a buffer on the wrapper
        return self


class XRVAutoencoderOOD:
    """Reconstruction error of the TorchXRayVision chest X-ray autoencoder.

    Images that are not frontal chest X-rays reconstruct poorly, so a high
    error is used to withhold AI scores rather than silently score them.
    """

    input_size = 224

    def __init__(self, model_dir: Path):
        xrv = _xrv()
        self.ae = xrv.autoencoders.ResNetAE(weights=AE_WEIGHTS, cache_dir=str(model_dir)).eval()

    def to(self, device: str) -> "XRVAutoencoderOOD":
        self.ae.to(device)
        return self

    @torch.no_grad()
    def score(self, x224: torch.Tensor) -> float:
        x224 = x224.to(next(self.ae.parameters()).device)
        out = self.ae(x224)["out"]
        return float((out - x224).abs().mean() / 2048.0)


BACKBONES = {cls.name: cls for cls in (XRVDenseNet, XRVResNet50)}


def load_backbone(name: str, model_dir: Path) -> Backbone:
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone {name!r}. Options: {sorted(BACKBONES)}")
    return BACKBONES[name](Path(model_dir))
