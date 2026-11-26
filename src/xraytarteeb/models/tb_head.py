"""Linear TB head on top of a frozen backbone.

Default input is the backbone's 18 finding logits (input="finding_logits").
These were learned on large multi-site datasets, and a head on them transferred
between the Shenzhen and Montgomery sets far better than a head on the 1024
pooled features, which learned site-specific shortcuts (see docs/results.md).

Stored as plain JSON rather than pickle, so a hospital can inspect the file and
loading it can never execute code.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class TBHead:
    backbone: str
    version: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    thresholds: dict[str, float]
    input: str = "finding_logits"  # or "pooled"
    labels: list[str] = field(default_factory=list)  # finding order the coefficients expect
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.input not in ("finding_logits", "pooled"):
            raise ValueError(f"unknown TB head input {self.input!r}")
        self.mean = np.asarray(self.mean, dtype=np.float32)
        self.scale = np.asarray(self.scale, dtype=np.float32)
        self.coef = np.asarray(self.coef, dtype=np.float32)
        w = self.coef / self.scale
        self._w = torch.from_numpy(w)
        self._b = float(self.intercept - (self.coef * self.mean / self.scale).sum())

    @property
    def name(self) -> str:
        return f"tb-head-{self.version}"

    @property
    def fingerprint(self) -> str:
        """Content hash of everything that changes the score; version strings can repeat."""
        payload = json.dumps([self.backbone, self.input, self.labels, self.mean.tolist(), self.scale.tolist(),
                              self.coef.tolist(), float(self.intercept), self.meta.get("square")])
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def logit(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable, so Grad-CAM can explain the TB score."""
        return x @ self._w.to(device=x.device, dtype=x.dtype) + self._b

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit(x))

    def score_numpy(self, x: np.ndarray) -> np.ndarray:
        return self.score(torch.from_numpy(np.asarray(x, np.float32))).numpy()

    def to_dict(self) -> dict:
        return {
            "format": "xraytarteeb.tb_head/1",
            "backbone": self.backbone,
            "version": self.version,
            "input": self.input,
            "labels": self.labels,
            "thresholds": self.thresholds,
            "meta": self.meta,
            "intercept": float(self.intercept),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "TBHead":
        d = json.loads(Path(path).read_text())
        if d.get("format") != "xraytarteeb.tb_head/1":
            raise ValueError(f"{path} is not an XrayTarteeb TB head file")
        n = len(d["coef"])
        if not (len(d["mean"]) == len(d["scale"]) == n):
            raise ValueError("TB head arrays have inconsistent lengths")
        return cls(
            backbone=d["backbone"], version=d["version"], mean=d["mean"], scale=d["scale"],
            coef=d["coef"], intercept=d["intercept"], thresholds=d["thresholds"],
            input=d.get("input", "pooled"), labels=d.get("labels", []), meta=d.get("meta", {}),
        )
