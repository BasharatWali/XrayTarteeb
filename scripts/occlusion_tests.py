"""Occlusion tests: is the TB score driven by the lesions, by the lungs, or by something else?

Each test edits the image and compares the TB score of the same films before and after.

  1. Lesions: inpaint the radiologists' TB boxes, against a control that inpaints
     same-shaped patches at random places inside the lungs. A larger drop for the real
     boxes means the score depends on the lesions.
  2. No lungs: fill both lungs (mask slightly dilated) with flat grey. If TB films can
     still be told from normal ones, the score uses information outside the lungs.
  3. Lungs only: fill everything outside the lungs with flat grey.

Lung masks come from TorchXRayVision's ChestX-Det PSPNet. The backbone is frozen. Each
film is scored by a TB head (same recipe as the shipped one) fitted on the *other* four
folds of unedited films, so no film is scored by a head that saw it.

The mask outline survives tests 2 and 3, and lung shape can itself reflect TB (volume
loss), so test 2 does not isolate pure shortcuts.

    python scripts/occlusion_tests.py --data data/shenzhen data/montgomery \
        --model-dir weights --out runs/occlusion.json --examples runs/occlusion_examples
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from xraytarteeb.io import load_image
from xraytarteeb.metrics import summary, threshold_for_sensitivity
from xraytarteeb.models import load_backbone
from xraytarteeb.preprocess import heatmap_to_image, to_square, to_tensor
from xraytarteeb.training.train_tb_head import _fit, _scores, read_dataset

LUNGS = ("Left Lung", "Right Lung")


def lung_mask(seg, pixels: np.ndarray, device: str) -> np.ndarray:
    sq, m = to_square(pixels, "pad")
    x = torch.from_numpy(cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA) * 2048 - 1024)[None, None]
    with torch.no_grad():
        out = torch.sigmoid(seg(x.float().to(device)))[0].cpu().numpy()
    prob = np.max([out[seg.targets.index(t)] for t in LUNGS], axis=0)
    return heatmap_to_image(prob, m) > 0.5


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def flat_fill(pixels: np.ndarray, region: np.ndarray) -> np.ndarray:
    out = pixels.copy()
    out[region] = float(np.median(pixels))
    return out


def inpaint(pixels: np.ndarray, region: np.ndarray) -> np.ndarray:
    u8 = (np.clip(pixels, 0, 1) * 255).astype(np.uint8)
    return cv2.inpaint(u8, dilate(region, 3).astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32) / 255


def box_mask(shape, boxes) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x, y, w, h in boxes:
        m[max(0, int(y)):int(np.ceil(y + h)), max(0, int(x)):int(np.ceil(x + w))] = True
    return m


def random_placements(lesion: np.ndarray, lungs: np.ndarray, k: int, rng) -> list[np.ndarray]:
    """Shift the lesion mask so it lies inside the lungs and away from the real lesions."""
    ys, xs = np.nonzero(lesion)
    if len(ys) == 0:
        return []
    h, w = lesion.shape
    out = []
    for _ in range(400):
        dy = rng.integers(-ys.min(), h - ys.max())
        dx = rng.integers(-xs.min(), w - xs.max())
        m = np.zeros_like(lesion)
        m[ys + dy, xs + dx] = True
        if (m & lungs).sum() >= 0.9 * m.sum() and (m & lesion).sum() <= 0.1 * m.sum():
            out.append(m)
            if len(out) == k:
                break
    return out


def boot_ci(v: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    return [round(float(x), 3) for x in np.percentile(
        [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [2.5, 97.5])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=Path)
    ap.add_argument("--dilate-frac", type=float, default=0.02, help="Lung mask dilation, fraction of image width")
    ap.add_argument("--controls", type=int, default=3, help="Random patch placements per film")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torchxrayvision as xrv

    rng = np.random.default_rng(args.seed)
    bb = load_backbone("xrv-densenet121-res224-all", Path(args.model_dir)).to(args.device)
    seg = xrv.baseline_models.chestx_det.PSPNet(cache_dir=args.model_dir).to(args.device).eval()

    @torch.no_grad()
    def logits(px: np.ndarray) -> np.ndarray:
        return bb.run(to_tensor(px, 224, "crop")[0].to(args.device)).logits[0].cpu().numpy()

    conds = ("original", "no_lungs", "lungs_only")
    L = {c: [] for c in conds}
    ys, ds, lesion = [], [], {}
    examples = []
    for di, d in enumerate(map(Path, args.data)):
        paths, y = read_dataset(d)
        boxes = defaultdict(list)
        if (d / "boxes.csv").exists():
            for r in csv.DictReader(open(d / "boxes.csv")):
                boxes[r["filename_base"]].append(tuple(float(r[k]) for k in ("x", "y", "w", "h")))
        for i, (p, lab) in enumerate(zip(paths, y)):
            px = load_image(p).pixels
            lungs = lung_mask(seg, px, args.device)
            region = dilate(lungs, max(1, round(args.dilate_frac * px.shape[1])))
            edited = {"original": px, "no_lungs": flat_fill(px, region), "lungs_only": flat_fill(px, ~region)}
            for c in conds:
                L[c].append(logits(edited[c]))
            idx = len(ys)
            ys.append(int(lab))
            ds.append(di)
            fb = boxes.get(os.path.basename(p))
            if lab == 1 and fb:
                les = box_mask(px.shape, fb)
                ctrl = random_placements(les, lungs, args.controls, rng)
                lesion[idx] = {"lesion": logits(inpaint(px, les)),
                               "random": [logits(inpaint(px, m)) for m in ctrl], "dataset": d.name}
                if len(examples) < 3 and ctrl and i % 7 == 0:
                    examples.append((idx, px, lungs, edited, inpaint(px, les), inpaint(px, ctrl[0]), les, ctrl[0]))
            if (i + 1) % 100 == 0:
                print(f"{d.name}: {i + 1}/{len(paths)}", flush=True)
    y, ds = np.array(ys), np.array(ds)
    L = {c: np.stack(v) for c, v in L.items()}

    # out-of-fold scores: each film scored by a head fitted on the other folds' unedited films
    from sklearn.model_selection import StratifiedKFold

    S = {c: np.zeros(len(y)) for c in conds}
    les_s, rnd_s = {}, {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=args.seed).split(L["original"], y + 2 * ds):
        model = _fit(L["original"][tr], y[tr], args.seed)
        for c in conds:
            S[c][te] = _scores(model, L[c][te])
        for j in te:
            if j in lesion:
                les_s[j] = float(_scores(model, lesion[j]["lesion"][None])[0])
                rnd_s[j] = float(np.mean(_scores(model, np.stack(lesion[j]["random"])))) if lesion[j]["random"] else None
    thr = threshold_for_sensitivity(y, S["original"], 0.90)

    names = [Path(d).name for d in args.data]
    res = {"datasets": names, "n": int(len(y)), "n_tb": int(y.sum()), "dilate_frac": args.dilate_frac,
           "threshold_90_sensitivity_oof": round(thr, 4), "auc": {}}
    for c in conds:
        res["auc"][c] = {"pooled": summary(y, S[c]),
                         **{n: summary(y[ds == k], S[c][ds == k]) for k, n in enumerate(names)}}

    rows = [j for j in les_s if rnd_s[j] is not None]
    o = np.array([S["original"][j] for j in rows])
    le = np.array([les_s[j] for j in rows])
    rn = np.array([rnd_s[j] for j in rows])

    def lesion_block(sel):
        oo, ll, rr = o[sel], le[sel], rn[sel]
        return {"n": int(sel.sum()),
                "mean_score": {"original": round(float(oo.mean()), 3), "lesions_inpainted": round(float(ll.mean()), 3),
                               "random_patches_inpainted": round(float(rr.mean()), 3)},
                "drop_lesions": {"mean": round(float((oo - ll).mean()), 3), "ci95": boot_ci(oo - ll)},
                "drop_random": {"mean": round(float((oo - rr).mean()), 3), "ci95": boot_ci(oo - rr)},
                "extra_drop_from_lesions": {"mean": round(float((rr - ll).mean()), 3), "ci95": boot_ci(rr - ll)},
                "share_above_threshold": {"original": round(float((oo >= thr).mean()), 3),
                                          "lesions_inpainted": round(float((ll >= thr).mean()), 3),
                                          "random_patches_inpainted": round(float((rr >= thr).mean()), 3)}}

    dsn = np.array([lesion[j]["dataset"] for j in rows])
    res["lesion_test"] = {"all": lesion_block(np.ones(len(rows), bool)),
                          **{n: lesion_block(dsn == n) for n in names if (dsn == n).any()},
                          "films_without_control": int(len(les_s) - len(rows))}
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({c: {k: v["auc"] for k, v in res["auc"][c].items()} for c in conds}, indent=2))
    print(json.dumps(res["lesion_test"]["all"], indent=2))

    if args.examples and examples:
        args.examples.mkdir(parents=True, exist_ok=True)
        tiles_rows = []
        for idx, px, lungs, edited, les_img, rnd_img, les, ctrl in examples:
            def tile(img, text, overlay=None):
                t = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                if overlay is not None:
                    cnts, _ = cv2.findContours(overlay.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(t, cnts, -1, (0, 255, 0), 3)
                t = cv2.resize(t, (300, int(300 * t.shape[0] / t.shape[1])))
                t = cv2.copyMakeBorder(t, 0, 380 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) if t.shape[0] < 380 else t[:380]
                cv2.putText(t, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                return t
            j = idx
            tiles_rows.append(np.hstack([
                tile(px, f"original {S['original'][j]:.2f}", les),
                tile(px, "lung mask", lungs),
                tile(edited["no_lungs"], f"no lungs {S['no_lungs'][j]:.2f}"),
                tile(edited["lungs_only"], f"lungs only {S['lungs_only'][j]:.2f}"),
                tile(les_img, f"lesions out {les_s[j]:.2f}"),
                tile(rnd_img, "random patch out", ctrl),
            ]))
        cv2.imwrite(str(args.examples / "occlusion_examples.png"), np.vstack(tiles_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
