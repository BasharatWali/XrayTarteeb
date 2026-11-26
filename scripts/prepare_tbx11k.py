"""Convert an extracted TBX11K download into the XrayTarteeb dataset layout.

Uses the labelled train+val part only (test labels are withheld by the authors).
Writes <out>/images (symlink to TBX11K imgs/), <out>/labels.csv with columns
filename,label,source,group and, when the COCO annotation file is present,
<out>/boxes.csv with the radiologists' TB boxes (for checking heatmaps later).

group: health | sick (sick but not TB) | tb_active | tb_latent | tb_active_latent | tb
label: 1 for any TB, 0 otherwise.

TBX11K: Liu Y. et al., "Rethinking Computer-aided Tuberculosis Diagnosis", CVPR 2020.
Licence CC BY 4.0, https://mmcheng.net/tb/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

FOLDER_LABEL = {"health": 0, "sick": 0, "tb": 1}


def find_root(path: Path) -> Path:
    for p in [path, *path.rglob("*")]:
        if p.is_dir() and (p / "imgs").is_dir():
            return p
    raise SystemExit(f"No imgs/ folder found under {path}")


def trainval_files(root: Path) -> list[str]:
    lists = sorted(root.rglob("*trainval*.txt"), key=lambda p: ("all_" not in p.name, str(p)))
    if lists:
        print(f"using list {lists[0].relative_to(root)}")
        names = [ln.split()[0] for ln in lists[0].read_text().splitlines() if ln.strip()]
        return [n.removeprefix("imgs/") for n in names]
    print("no trainval list found: using every image in imgs/{health,sick,tb}")
    return sorted(str(p.relative_to(root / "imgs")) for f in FOLDER_LABEL for p in (root / "imgs" / f).glob("*.png"))


def tb_types(root: Path) -> tuple[dict[str, str], list[dict]]:
    """file name -> tb_active / tb_latent / tb_active_latent, plus boxes, from COCO JSON if present."""
    # Exactly one train+val file: the archive ships several overlapping ones (train, *_only_tb, all_*),
    # and reading more than one would duplicate boxes.
    files = sorted((p for p in root.rglob("*.json")
                    if "trainval" in p.name.lower() and "only" not in p.name.lower()),
                   key=lambda p: (not p.name.startswith("TBX11K"), p.name))[:1]
    types: dict[str, set[str]] = {}
    boxes: list[dict] = []
    for f in files:
        d = json.loads(f.read_text())
        if not {"images", "annotations", "categories"} <= d.keys():
            continue
        cats = {c["id"]: c["name"] for c in d["categories"]}
        imgs = {i["id"]: os.path.basename(i["file_name"]) for i in d["images"]}
        for a in d["annotations"]:
            name, cat = imgs[a["image_id"]], cats[a["category_id"]]
            kind = "latent" if "obsolete" in cat.lower() or "latent" in cat.lower() else "active"
            types.setdefault(name, set()).add(kind)
            x, y, w, h = a["bbox"]
            boxes.append({"filename_base": name, "type": kind, "x": x, "y": y, "w": w, "h": h})
        print(f"read TB annotations from {f.relative_to(root)}")
    named = {k: "tb_" + "_".join(sorted(v)) for k, v in types.items()}
    return named, boxes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tbx11k", type=Path, help="Folder where the TBX11K archive was extracted")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = find_root(args.tbx11k)
    names = trainval_files(root)
    types, boxes = tb_types(root)
    rows = []
    for n in names:
        folder = n.split("/")[0]
        if folder not in FOLDER_LABEL:
            continue
        if not (root / "imgs" / n).exists():
            raise SystemExit(f"listed image missing: {n}")
        group = types.get(os.path.basename(n), "tb") if folder == "tb" else folder
        rows.append([n, FOLDER_LABEL[folder], "tbx11k", group])

    counts = Counter(r[3] for r in rows)
    print(f"{len(rows)} labelled images: {dict(counts)}")
    if not rows or sum(r[1] for r in rows) == 0:
        raise SystemExit("No TB images found: check the archive layout")

    args.out.mkdir(parents=True, exist_ok=True)
    link = args.out / "images"
    if not link.exists():
        link.symlink_to((root / "imgs").resolve(), target_is_directory=True)
    with open(args.out / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "label", "source", "group"])
        w.writerows(rows)
    if boxes:
        with open(args.out / "boxes.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(boxes[0]))
            w.writeheader()
            w.writerows(boxes)
    print(f"wrote {args.out / 'labels.csv'}" + (f" and {len(boxes)} boxes" if boxes else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
