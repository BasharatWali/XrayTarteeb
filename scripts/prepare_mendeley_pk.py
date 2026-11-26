"""Prepare the Pakistani "Dataset of Tuberculosis Chest X-rays Images" (Mendeley Data).

Kiran S., Jabeen I. Dataset of Tuberculosis Chest X-rays Images. Mendeley Data, V3, 2026.
doi:10.17632/8j2g3csprk.3, CC BY 4.0. 2,494 TB and 514 normal films from a hospital in
Pakistan, released as 256 x 256 JPEGs.

Writes <out>/images/*.jpg and <out>/labels.csv (filename,label,source,group) and reports
exact and near duplicates (8x8 average hash), which would inflate any accuracy measured
on this set.

    python scripts/prepare_mendeley_pk.py pk_tb_v3.zip --out data/pakistan
    (zip: https://data.mendeley.com/public-api/zip/8j2g3csprk/download/3)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

FOLDERS = {"TB Chest X-rays": (1, "tb"), "Normal Chest X-rays": (0, "normal")}


def ahash(img: Image.Image) -> int:
    a = np.asarray(img.convert("L").resize((8, 8), Image.Resampling.BOX), dtype=np.float32)
    bits = (a > a.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rows, md5s, hashes = [], defaultdict(list), defaultdict(list)
    with zipfile.ZipFile(args.zip) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if name.endswith("/") or len(parts) < 2 or parts[-2] not in FOLDERS:
                continue
            label, group = FOLDERS[parts[-2]]
            data = z.read(name)
            fname = f"{group}_{parts[-1].replace(' ', '_').replace('(', '').replace(')', '')}"
            (args.out / "images" / fname).write_bytes(data)
            rows.append([fname, label, "pakistan_mendeley", group])
            md5s[hashlib.md5(data).hexdigest()].append(fname)
            hashes[ahash(Image.open(io.BytesIO(data)))].append(fname)

    with open(args.out / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "label", "source", "group"])
        w.writerows(rows)

    exact = [v for v in md5s.values() if len(v) > 1]
    near = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in near if len({f.split("_")[0] for f in v}) > 1]
    report = {
        "films": len(rows), "tb": sum(r[1] for r in rows), "normal": sum(1 - r[1] for r in rows),
        "exact_duplicate_groups": len(exact), "files_in_exact_groups": sum(len(v) for v in exact),
        "near_duplicate_groups": len(near), "files_in_near_groups": sum(len(v) for v in near),
        "near_groups_mixing_tb_and_normal": len(cross), "examples": near[:5],
    }
    (args.out / "duplicates.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
