"""Is this image like the chest X-rays the model was built on?

Mean squared z-score of the backbone's pooled features against reference chest
X-rays. It reuses the main forward pass, so it costs nothing extra. Some
features are always zero on chest films (dead ReLU units), so per-feature
spread is floored at a quantile of the spreads; without the floor, a tiny
activation on such a feature rejects perfectly normal films.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FLOOR_QUANTILE = 0.25
PERCENTILE = 99.5


@dataclass
class FeatureReference:
    backbone: str
    square: str
    mean: np.ndarray
    scale: np.ndarray
    threshold: float
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.mean = np.asarray(self.mean, np.float32)
        self.scale = np.asarray(self.scale, np.float32)

    def distance(self, pooled: np.ndarray) -> np.ndarray | float:
        d = (((np.asarray(pooled, np.float32) - self.mean) / self.scale) ** 2).mean(-1)
        return float(d) if np.ndim(d) == 0 else d

    @classmethod
    def fit(cls, pooled: np.ndarray, backbone: str, square: str, **meta) -> "FeatureReference":
        sd = pooled.std(0)
        scale = np.maximum(sd, np.quantile(sd, FLOOR_QUANTILE))
        ref = cls(backbone, square, pooled.mean(0), scale, 0.0, meta)
        ref.threshold = float(np.percentile(ref.distance(pooled), PERCENTILE))
        ref.meta.update(n=int(len(pooled)), floor_quantile=FLOOR_QUANTILE, percentile=PERCENTILE)
        return ref

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "format": "xraytarteeb.feature_ref/1", "backbone": self.backbone, "square": self.square,
            "threshold": self.threshold, "meta": self.meta,
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
        }))

    @classmethod
    def load(cls, path: str | Path) -> "FeatureReference":
        d = json.loads(Path(path).read_text())
        if d.get("format") != "xraytarteeb.feature_ref/1":
            raise ValueError(f"{path} is not an XrayTarteeb feature reference")
        return cls(d["backbone"], d["square"], d["mean"], d["scale"], d["threshold"], d.get("meta", {}))
