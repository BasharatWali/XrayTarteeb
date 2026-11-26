"""Convert the NLM consensus TB regions into boxes.csv for scripts/evaluate_heatmaps.py.

NLM publishes radiologist consensus boxes for the Shenzhen and Montgomery TB films
(`*_consensus_roi.csv`, columns patientId,x_dis,y_dis,width_dis,height_dis,Labels).
The coordinates are in a 1024 x 1024 display frame: every film was shown squashed to a
square. They are rescaled here to the pixel frame of the images in <dataset>/images.

    python scripts/prepare_nlm_roi.py data/montgomery --roi montgomery_consensus_roi.csv
"""

from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

from PIL import Image

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets"
URLS = {
    "montgomery": f"{BASE}/Montgomery-County-CXR-Set/MontgomerySet/montgomery_consensus_roi.csv",
    "shenzhen": f"{BASE}/Shenzhen-Hospital-CXR-Set/shenzhen_consensus_roi.csv",
}
FRAME = 1024


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path, help="Folder with images/ and labels.csv (montgomery or shenzhen)")
    ap.add_argument("--roi", type=Path, help="Local consensus ROI CSV (downloaded from NLM if omitted)")
    args = ap.parse_args()

    if args.roi:
        lines = args.roi.read_text().splitlines()
    else:
        with urllib.request.urlopen(URLS[args.dataset.name], timeout=60) as r:
            lines = r.read().decode().splitlines()
    rows, missing = [], 0
    for r in csv.DictReader(lines):
        img = args.dataset / "images" / r["patientId"]
        if not img.exists():
            missing += 1
            continue
        w, h = Image.open(img).size
        sx, sy = w / FRAME, h / FRAME
        rows.append({"filename_base": r["patientId"], "type": r["Labels"].lower(),
                     "x": round(int(r["x_dis"]) * sx, 1), "y": round(int(r["y_dis"]) * sy, 1),
                     "w": round(int(r["width_dis"]) * sx, 1), "h": round(int(r["height_dis"]) * sy, 1)})
    with open(args.dataset / "boxes.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["filename_base", "type", "x", "y", "w", "h"])
        wr.writeheader()
        wr.writerows(rows)
    films = len({r["filename_base"] for r in rows})
    print(f"wrote {len(rows)} boxes for {films} films to {args.dataset / 'boxes.csv'} ({missing} rows without image)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
