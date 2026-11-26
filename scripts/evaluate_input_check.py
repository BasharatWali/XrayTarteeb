"""Evaluate the "is this a chest X-ray?" checks.

Builds a feature reference on 70% of each dataset, then measures on the other
30% (wrongly rejected real films) and on altered or unrelated images (correctly
rejected): inverted, rotated 90 degrees, upside down, and scikit-image sample
photos. The autoencoder check is measured on the same images.

    python scripts/evaluate_input_check.py --data data/shenzhen data/montgomery \
        --model-dir ~/.cache/xraytarteeb/weights --out runs/input_check.json

With --reference (one or more saved feature references), nothing is fitted:
each reference is scored on every real image in --data and on altered copies of
every 4th image, to compare references built from different datasets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from xraytarteeb.io import load_image
from xraytarteeb.models import FeatureReference, XRVAutoencoderOOD, load_backbone
from xraytarteeb.preprocess import to_tensor
from xraytarteeb.training.train_tb_head import read_dataset

SKIMAGE = ["astronaut", "camera", "coins", "moon", "page", "text", "horse", "coffee", "chelsea", "rocket",
           "brick", "grass", "gravel", "hubble_deep_field", "immunohistochemistry", "retina", "cell",
           "human_mitosis", "clock", "checkerboard", "logo", "colorwheel", "shepp_logan_phantom", "cat",
           "eagle", "kidney", "lily", "skin"]


def skimage_photos() -> list[np.ndarray]:
    from skimage import data

    out = []
    for name in SKIMAGE:
        try:
            im = np.asarray(getattr(data, name)())
        except Exception:  # noqa: BLE001 - some samples need an optional download
            continue
        if im.dtype == bool:
            im = im.astype(np.uint8) * 255
        if im.ndim == 3 and im.shape[-1] in (3, 4):
            im = cv2.cvtColor(im[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        elif im.ndim == 3:
            im = im[im.shape[0] // 2]
        im = im.astype(np.float32)
        out.append((im - im.min()) / (im.max() - im.min() + 1e-6))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--backbone", default="xrv-densenet121-res224-all")
    ap.add_argument("--square", default="crop")
    ap.add_argument("--ae-threshold", type=float, default=0.037)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", nargs="*", help="Compare these saved feature references instead of fitting one")
    args = ap.parse_args()
    if args.reference:
        return compare_references(args)

    bb = load_backbone(args.backbone, Path(args.model_dir))
    ae = XRVAutoencoderOOD(Path(args.model_dir))
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def feats(px):
        x = to_tensor(px, bb.input_size, args.square)[0]
        x224 = x if bb.input_size == 224 else to_tensor(px, 224, args.square)[0]
        return bb.run(x).pooled[0].numpy(), ae.score(x224)

    ref, sets = [], {"held_out_cxr": [], "inverted": [], "rotated_90": [], "upside_down": [], "non_cxr_photos": []}
    for d in args.data:
        paths, _ = read_dataset(Path(d))
        idx = rng.permutation(len(paths))
        k = int(0.7 * len(idx))
        for j in idx[:k]:
            ref.append(feats(load_image(paths[j]).pixels)[0])
        for n, j in enumerate(idx[k:]):
            px = load_image(paths[j]).pixels
            sets["held_out_cxr"].append(feats(px))
            if n % 3 == 0:
                sets["inverted"].append(feats(1 - px))
                sets["rotated_90"].append(feats(np.ascontiguousarray(np.rot90(px))))
                sets["upside_down"].append(feats(np.ascontiguousarray(px[::-1])))
    sets["non_cxr_photos"] = [feats(im) for im in skimage_photos()]

    fr = FeatureReference.fit(np.stack(ref), args.backbone, args.square)
    res = {"backbone": args.backbone, "square": args.square, "n_reference": len(ref),
           "feature_threshold": fr.threshold, "ae_threshold": args.ae_threshold, "rejected": {}}
    for name, items in sets.items():
        f_rej = np.array([fr.distance(p) > fr.threshold for p, _ in items])
        a_rej = np.array([e > args.ae_threshold for _, e in items])
        res["rejected"][name] = {"n": len(items), "feature": round(float(f_rej.mean()), 3),
                                 "autoencoder": round(float(a_rej.mean()), 3),
                                 "either": round(float((f_rej | a_rej).mean()), 3)}
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


def compare_references(args) -> int:
    bb = load_backbone(args.backbone, Path(args.model_dir))

    @torch.no_grad()
    def pooled(px):
        return bb.run(to_tensor(px, bb.input_size, args.square)[0]).pooled[0].numpy()

    sets: dict[str, list] = {"real_cxr": [], "inverted": [], "rotated_90": [], "upside_down": []}
    for d in args.data:
        paths, _ = read_dataset(Path(d))
        for n, p in enumerate(paths):
            px = load_image(p).pixels
            sets["real_cxr"].append(pooled(px))
            if n % 4 == 0:
                sets["inverted"].append(pooled(1 - px))
                sets["rotated_90"].append(pooled(np.ascontiguousarray(np.rot90(px))))
                sets["upside_down"].append(pooled(np.ascontiguousarray(px[::-1])))
    sets["non_cxr_photos"] = [pooled(im) for im in skimage_photos()]
    res = {"data": [Path(d).name for d in args.data], "references": {}}
    for path in args.reference:
        ref = FeatureReference.load(path)
        res["references"][Path(path).name] = {
            "threshold": ref.threshold, "reference_n": ref.meta.get("n"),
            "rejected": {k: {"n": len(v), "rate": round(float(np.mean(ref.distance(np.stack(v)) > ref.threshold)), 3)}
                         for k, v in sets.items()},
        }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
