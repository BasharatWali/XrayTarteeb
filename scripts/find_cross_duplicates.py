"""Find the same radiograph appearing in more than one dataset.

Public TB sets are often assembled from each other. If a film appears in two datasets,
any "train on one, test on the other" result is leaking. Each image is reduced to two
64-bit perceptual hashes (8x8 average hash and 9x8 difference hash, both on a centre
crop). A pair is a candidate when the hashes differ by at most 2 and 3 bits. Each candidate
is then verified on fine detail (rib and vessel edges): correlation of high-pass images at
128 px, allowing small shifts. On Shenzhen films, re-saved copies scored 0.98-0.99 and
different films 0.03-0.57, so a candidate is confirmed at >= 0.9.
On Shenzhen/Montgomery films re-saved at 256 px (JPEG q60) and 512 px (q85), that caught
every copy, with no false match among 7,140 pairs of different films. Across large datasets
the hash alone gives many coincidental look-alikes (399 Shenzhen-TBX11K candidates, none
confirmed), which is why the detail check exists. --examples writes pairs side by side.

    python scripts/find_cross_duplicates.py --data data/shenzhen data/montgomery data/pakistan \
        --out runs/cross_duplicates.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from xraytarteeb.training.train_tb_head import read_dataset


def hashes(path: Path) -> tuple[int, int]:
    im = Image.open(path).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    a = np.asarray(im.resize((8, 8), Image.Resampling.BOX), np.float32)
    d = np.asarray(im.resize((9, 8), Image.Resampling.BOX), np.float32)
    to_int = lambda bits: int("".join("1" if b else "0" for b in bits.flatten()), 2)  # noqa: E731
    return to_int(a > a.mean()), to_int(d[:, 1:] > d[:, :-1])


MAX_A, MAX_D = 2, 3
CONFIRM = 0.9


def _square_gray(path: Path, n: int = 320) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L"), np.float32)
    h, w = a.shape
    s = min(h, w)
    a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return np.asarray(Image.fromarray(a).resize((n, n), Image.Resampling.BOX), np.float32)


def detail_similarity(p1: Path, p2: Path, n: int = 128, shift: int = 4) -> float:
    """Best correlation of high-pass (edge) images over small shifts; ~1.0 for the same film."""
    import cv2

    def hp(a):
        a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
        d = a - cv2.GaussianBlur(a, (0, 0), 3)
        return (d - d.mean()) / (d.std() + 1e-6)

    A, B = hp(_square_gray(p1)), hp(_square_gray(p2))
    best = -1.0
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            sa = A[max(0, dy):n + min(0, dy), max(0, dx):n + min(0, dx)]
            sb = B[max(0, -dy):n + min(0, -dy), max(0, -dx):n + min(0, -dx)]
            best = max(best, float((sa * sb).mean() / (sa.std() * sb.std() + 1e-6)))
    return best
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


def popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    return sum(_POP16[((x >> np.uint64(s)) & np.uint64(0xFFFF)).astype(np.int64)].astype(np.int32)
               for s in (0, 16, 32, 48))


def near_pairs(h1: np.ndarray, h2: np.ndarray, chunk: int = 256) -> list[tuple[int, int]]:
    out = []
    for i in range(0, len(h1), chunk):
        a = popcount(h1[i:i + chunk, 0][:, None] ^ h2[None, :, 0])
        d = popcount(h1[i:i + chunk, 1][:, None] ^ h2[None, :, 1])
        r, c = np.nonzero((a <= MAX_A) & (d <= MAX_D))
        out += [(i + int(x), int(y)) for x, y in zip(r, c)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=Path, help="Write candidate pairs side by side here for review")
    ap.add_argument("--max-examples", type=int, default=40)
    args = ap.parse_args()
    sets = {}
    roots = {Path(d).name: Path(d) for d in args.data}
    for d in map(Path, args.data):
        paths, y = read_dataset(d)
        # path relative to images/, so nested layouts such as TBX11K's health/h0001.png work
        sets[d.name] = ([str(p.relative_to(d / "images")) for p in paths], y,
                        np.array([hashes(p) for p in paths], np.uint64))
        print(f"hashed {d.name}: {len(paths)}", flush=True)
    sizes = {k: len(v[0]) for k, v in sets.items()}
    pairs: dict[str, list] = defaultdict(list)
    for d1, d2 in itertools.combinations(sets, 2):
        (n1, y1, h1), (n2, y2, h2) = sets[d1], sets[d2]
        for i, j in near_pairs(h1, h2):
            sim = detail_similarity(roots[d1] / "images" / n1[i], roots[d2] / "images" / n2[j])
            pairs[f"{d1} | {d2}"].append({"a": f"{d1}/{n1[i]}", "b": f"{d2}/{n2[j]}", "same_label": bool(y1[i] == y2[j]),
                                          "detail_similarity": round(sim, 3), "confirmed": sim >= CONFIRM})
    res = {"datasets": sizes,
           "thresholds_bits": {"average_hash": MAX_A, "difference_hash": MAX_D},
           "confirm_threshold": CONFIRM,
           "cross_dataset_matches": {k: {"candidates": len(v), "confirmed": sum(x["confirmed"] for x in v),
                                         "confirmed_label_disagreements": sum(x["confirmed"] and not x["same_label"] for x in v),
                                         "max_detail_similarity": max(x["detail_similarity"] for x in v),
                                         "examples": sorted(v, key=lambda x: -x["detail_similarity"])[:5]}
                                     for k, v in pairs.items()}}
    args.out.write_text(json.dumps(res, indent=2))
    if args.examples:
        args.examples.mkdir(parents=True, exist_ok=True)
        shown = 0
        for v in pairs.values():
            for x in sorted(v, key=lambda x: -x["detail_similarity"]):  # most similar first
                if shown >= args.max_examples:
                    break
                tiles = []
                for side in ("a", "b"):
                    ds, f = x[side].split("/", 1)
                    tiles.append(Image.open(roots[ds] / "images" / f).convert("L").resize((320, 320)))
                canvas = Image.new("L", (640, 320))
                canvas.paste(tiles[0], (0, 0))
                canvas.paste(tiles[1], (320, 0))
                canvas.save(args.examples / f"pair_{shown:03d}.png")
                shown += 1
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "examples"}
                      for k, v in res["cross_dataset_matches"].items()} or "no cross-dataset matches"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
