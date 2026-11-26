"""Do the TB heatmaps point at the radiologists' TB boxes?

For every TB film with at least one radiologist box (TBX11K boxes.csv, written by
scripts/prepare_tbx11k.py), the engine makes the Grad-CAM heatmap for the TB score.
Per film:

  pointing hit     the heatmap's peak lies inside a box (also with a pixel tolerance)
  energy inside    share of the heatmap's total weight that falls inside the boxes
  box share        share of the image the boxes cover (what a random heatmap would score)

Baseline: one fixed "prior" heatmap, the average box mask over all films (where TB
usually is). It is computed on the same films, which slightly favours the baseline.
If Grad-CAM does no better than the prior, the heatmaps carry no film-specific information.

    python scripts/evaluate_heatmaps.py --data data/tbx11k --model-dir weights \
        --out runs/heatmap_boxes.json --examples runs/heatmap_examples
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from xraytarteeb.config import Settings
from xraytarteeb.engine import TriageEngine
from xraytarteeb.explain import overlay

GRID = 256  # common frame for averaging masks


def read_boxes(path: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    boxes: dict[str, list] = defaultdict(list)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            boxes[r["filename_base"]].append(tuple(float(r[k]) for k in ("x", "y", "w", "h")))
    return boxes


def box_mask(shape, boxes, sx, sy) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x, y, w, h in boxes:
        x0, y0 = max(0, int(np.floor(x * sx))), max(0, int(np.floor(y * sy)))
        x1, y1 = min(shape[1], int(np.ceil((x + w) * sx))), min(shape[0], int(np.ceil((y + h) * sy)))
        m[y0:y1, x0:x1] = True
    return m


def boot_ci(values: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def summarise(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    if not rows:
        return out
    for k in ("hit", "hit_tol", "energy", "prior_hit", "prior_hit_tol", "prior_energy", "box_share"):
        v = np.array([r[k] for r in rows], float)
        out[k] = {"mean": round(float(v.mean()), 3), "ci95": boot_ci(v)}
    for k in ("hit_tol", "energy"):
        d = np.array([r[k] - r[f"prior_{k}"] for r in rows], float)  # paired difference
        out[f"{k}_minus_prior"] = {"mean": round(float(d.mean()), 3), "ci95": boot_ci(d)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="Folder with images/, labels.csv (group column) and boxes.csv")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config", help="Optional YAML config (e.g. another TB head)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tolerance", type=int, default=15, help="Pixels, in a 512-px frame")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=Path, help="Folder for example overlays with boxes drawn")
    ap.add_argument("--n-examples", type=int, default=8)
    args = ap.parse_args()

    s = Settings.load(args.config)
    s.model.model_dir = Path(args.model_dir)
    s.model.device = args.device
    s.explain.enabled, s.explain.target = True, "tb"  # explain the TB score on every film
    s.privacy.pseudonym_key_file = Path(tempfile.mkdtemp()) / "key"
    engine = TriageEngine(s)
    high = engine.thresholds.tb_high

    boxes = read_boxes(args.data / "boxes.csv")
    with open(args.data / "labels.csv", newline="") as fh:
        films = [r for r in csv.DictReader(fh) if r["label"] == "1" and os.path.basename(r["filename"]) in boxes]

    rows, maps, skipped, out_of_frame = [], [], 0, 0
    for r in films:
        path = args.data / "images" / r["filename"]
        out = engine.triage(path)
        if out.heatmap is None:
            skipped += 1
            continue
        heat = out.heatmap
        w0, h0 = Image.open(path).size
        sx, sy = heat.shape[1] / w0, heat.shape[0] / h0
        fb = boxes[os.path.basename(r["filename"])]
        out_of_frame += sum(x + w > w0 + 1 or y + h > h0 + 1 for x, y, w, h in fb)
        mask = box_mask(heat.shape, fb, sx, sy)
        tol = max(1, round(args.tolerance * heat.shape[1] / 512))
        mask_tol = cv2.dilate(mask.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
        peak = np.unravel_index(np.argmax(heat), heat.shape)
        rows.append({
            "file": r["filename"], "path": path, "group": r.get("group", "tb"), "tb_score": out.result.tb_score,
            "prioritised": out.result.tb_score is not None and out.result.tb_score >= high,
            "hit": bool(mask[peak]), "hit_tol": bool(mask_tol[peak]),
            "energy": float((heat * mask).sum() / max(heat.sum(), 1e-9)), "box_share": float(mask.mean()),
        })
        maps.append((cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA),
                     cv2.resize(mask_tol.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0))

    if not rows:
        raise SystemExit("No TB film with boxes could be scored")
    prior = np.mean([m for m, _ in maps], axis=0)
    ppeak = np.unravel_index(np.argmax(prior), prior.shape)
    for row, (m, mtol) in zip(rows, maps):
        row["prior_hit"] = bool(m[ppeak] > 0.5)
        row["prior_hit_tol"] = bool(mtol[ppeak])
        row["prior_energy"] = float((prior * m).sum() / prior.sum())

    res = {
        "model": engine.model_info().model_dump(), "tolerance_px_at_512": args.tolerance,
        "tb_films_with_boxes": len(films), "not_assessed": skipped, "boxes_outside_image": int(out_of_frame),
        "prior_peak_fraction_xy": [round(ppeak[1] / GRID, 3), round(ppeak[0] / GRID, 3)],
        "all": summarise(rows),
        "prioritised_only": summarise([r for r in rows if r["prioritised"]]),
        "by_group": {g: summarise([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
    }
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("tb_films_with_boxes", "not_assessed", "boxes_outside_image")}))
    a = res["all"]
    print(f"pointing (±{args.tolerance}px): Grad-CAM {a['hit_tol']['mean']} {a['hit_tol']['ci95']} "
          f"vs prior {a['prior_hit_tol']['mean']}; energy in boxes: Grad-CAM {a['energy']['mean']} "
          f"vs prior {a['prior_energy']['mean']} vs box share {a['box_share']['mean']}")

    if args.examples and rows:
        args.examples.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        picks = []
        for want in (True, False):  # half hits, half misses, among prioritised films
            idx = [i for i, r in enumerate(rows) if r["hit_tol"] == want and r["prioritised"]]
            picks += list(rng.choice(idx, min(len(idx), args.n_examples // 2), replace=False)) if idx else []
        tiles = []
        for i in picks:  # re-run the few example films instead of keeping every heatmap in memory
            path = rows[i]["path"]
            out = engine.triage(path)
            w0, h0 = Image.open(path).size
            sx, sy = out.heatmap.shape[1] / w0, out.heatmap.shape[0] / h0
            fb = boxes[os.path.basename(rows[i]["file"])]
            img = overlay(out.image, out.heatmap)
            for x, y, w, h in fb:
                cv2.rectangle(img, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 2)
            py, px = np.unravel_index(np.argmax(out.heatmap), out.heatmap.shape)
            cv2.drawMarker(img, (int(px), int(py)), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
            tag = "hit" if rows[i]["hit_tol"] else "miss"
            cv2.imwrite(str(args.examples / f"{tag}_{Path(rows[i]['file']).stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            tiles.append(cv2.resize(img, (384, 384)))
        if tiles:
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
            cv2.imwrite(str(args.examples / "examples_grid.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
