"""Turn a loaded image into model input and map heatmaps back onto it.

TorchXRayVision models expect a square 1-channel image scaled to [-1024, 1024].
The default is a centre crop, as in TorchXRayVision training. Padding keeps the
whole film (a crop can trim the lung apices of a tall portrait film), but in
leave-one-dataset-out tests the crop transferred better (docs/results.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class SquareMap:
    mode: str
    side: int
    oy: int
    ox: int
    h: int
    w: int


def to_square(pixels: np.ndarray, mode: str = "crop") -> tuple[np.ndarray, SquareMap]:
    h, w = pixels.shape
    if mode == "pad":
        side = max(h, w)
        oy, ox = (side - h) // 2, (side - w) // 2
        sq = np.zeros((side, side), dtype=pixels.dtype)
        sq[oy:oy + h, ox:ox + w] = pixels
        return sq, SquareMap(mode, side, oy, ox, h, w)
    if mode == "crop":
        side = min(h, w)
        oy, ox = (h - side) // 2, (w - side) // 2
        return pixels[oy:oy + side, ox:ox + side], SquareMap(mode, side, oy, ox, h, w)
    raise ValueError(f"unknown square mode {mode!r}")


def to_tensor(pixels: np.ndarray, size: int, mode: str = "crop") -> tuple[torch.Tensor, SquareMap]:
    sq, m = to_square(pixels, mode)
    sq = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(sq.astype(np.float32) * 2048.0 - 1024.0)
    return x[None, None], m


def heatmap_to_image(cam: np.ndarray, m: SquareMap) -> np.ndarray:
    """Resize a low-resolution CAM to the square, then undo the pad or crop."""
    full = cv2.resize(cam.astype(np.float32), (m.side, m.side), interpolation=cv2.INTER_CUBIC)
    full = np.clip(full, 0, 1)
    if m.mode == "pad":
        return full[m.oy:m.oy + m.h, m.ox:m.ox + m.w]
    out = np.zeros((m.h, m.w), dtype=np.float32)
    out[m.oy:m.oy + m.side, m.ox:m.ox + m.side] = full
    return out
