"""Download the public NLM TB chest X-ray sets (Shenzhen, Montgomery).

Images are resized so the long side is at most --max-side pixels and written
as 8-bit grayscale PNG, with a labels.csv per dataset (filename,label,source).
Label comes from the file name suffix: _0 normal, _1 TB.

Jaeger S. et al. Two public chest X-ray datasets for computer-aided screening
of pulmonary diseases. Quant Imaging Med Surg 2014;4(6):475-477.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets"
SOURCES = {
    "shenzhen": f"{BASE}/Shenzhen-Hospital-CXR-Set/CXR_png",
    "montgomery": f"{BASE}/Montgomery-County-CXR-Set/MontgomerySet/CXR_png",
}


def list_pngs(url: str) -> list[str]:
    with urllib.request.urlopen(f"{url}/index.html", timeout=60) as r:
        html = r.read().decode()
    return sorted(set(re.findall(r"href='([^']+\.png)'", html)))


def fetch(url: str, dest: Path, max_side: int) -> Path:
    if dest.exists():
        return dest
    with urllib.request.urlopen(url, timeout=120) as r:
        buf = np.frombuffer(r.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"could not decode {url}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    scale = max_side / max(img.shape)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tmp = dest.with_suffix(".part.png")
    cv2.imwrite(str(tmp), img)
    tmp.replace(dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    for name in args.datasets:
        url = SOURCES[name]
        files = list_pngs(url)
        img_dir = args.out / name / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {len(files)} images", flush=True)
        failed = []
        with ThreadPoolExecutor(args.workers) as pool:
            futs = {pool.submit(fetch, f"{url}/{f}", img_dir / f, args.max_side): f for f in files}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001
                    failed.append(futs[fut])
                    print(f"  failed {futs[fut]}: {e}", file=sys.stderr)
                if i % 50 == 0:
                    print(f"  {i}/{len(files)}", flush=True)
        with open(args.out / name / "labels.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["filename", "label", "source"])
            for f in files:
                if f not in failed:
                    w.writerow([f, int(f.rsplit("_", 1)[-1][0]), name])
        print(f"{name}: done, {len(failed)} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
