from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class BackboneOutput:
    feature_map: torch.Tensor  # B x C x h x w, last conv block (Grad-CAM target)
    pooled: torch.Tensor  # B x C
    logits: torch.Tensor  # B x L, one per finding label


class Backbone(ABC):
    """A chest X-ray network split into a heavy `features` part and a light `head`.

    The split lets the engine run `features` without autograd and only track
    gradients through the head, which is all Grad-CAM needs.

    New backbones (for example a foundation model) plug in by subclassing this
    and registering in models.xrv_backend.BACKBONES. The TB head is trained per
    backbone.
    """

    name: str
    input_size: int
    labels: list[str]
    feature_dim: int

    @abstractmethod
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Image batch -> last convolutional feature map."""

    @abstractmethod
    def head(self, feature_map: torch.Tensor) -> BackboneOutput:
        """Feature map -> pooled features and finding logits."""

    @abstractmethod
    def finding_scores(self, logits: torch.Tensor) -> torch.Tensor:
        """Map logits to [0, 1] with 0.5 at each finding's operating point."""

    def run(self, x: torch.Tensor) -> BackboneOutput:
        return self.head(self.features(x))

    def to(self, device: str) -> "Backbone":
        module = getattr(self, "model", None)
        if isinstance(module, torch.nn.Module):
            module.to(device)
        return self
