"""Grad-CAM heatmaps showing which region drove a score.

A heatmap shows where the model looked. It is not a lesion outline, and the
grid is coarse (7x7 for DenseNet-224, 16x16 for ResNet-512).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(feature_map: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """feature_map: 1xCxhxw tensor in the graph of target (a scalar)."""
    (grads,) = torch.autograd.grad(target, feature_map)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feature_map).sum(1))[0].detach().float().cpu().numpy()
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.55, floor: float = 0.35) -> np.ndarray:
    """Blend a [0,1] heatmap onto a [0,1] grayscale image. Returns uint8 RGB.

    Activation below `floor` is left transparent so only the strongest regions
    are coloured and the rest of the film stays readable.
    """
    base = cv2.cvtColor((np.clip(gray, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    w = (alpha * np.clip((cam - floor) / (1 - floor), 0, 1))[..., None]
    return (base * (1 - w) + heat * w).astype(np.uint8)
