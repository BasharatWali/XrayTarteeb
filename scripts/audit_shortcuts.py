"""Can trivial image properties tell a dataset's classes apart?

If simple acquisition traits (grid-line stripes, colour tint, JPEG size, border
statistics) separate TB films from normal ones, the classes probably came from different
machines or pipelines. A model trained on that data can then learn "which source" instead
of "TB". Brightness statistics are reported separately, because disease itself changes
them (opacities are bright).

Cross-validated AUC (5-fold, logistic regression and gradient boosting) per dataset and
feature group:

    python scripts/audit_shortcuts.py --data data/shenzhen data/montgomery data/pakistan \
        --out runs/shortcut_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from xraytarteeb.training.train_tb_head import read_dataset

SIZE = 256


def features(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    im = Image.open(path)
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    g = cv2.resize(rgb.mean(-1), (SIZE, SIZE), interpolation=cv2.INTER_AREA) / 255.0
    dx = np.abs(np.diff(g, axis=1)).mean()
    dy = np.abs(np.diff(g, axis=0)).mean()
    hp = g - cv2.GaussianBlur(g, (0, 0), 2)  # fine texture, where grid lines live
    col_profile = np.abs(np.fft.rfft(hp.mean(0)))[SIZE // 8:].mean()  # periodic vertical stripes
    border = np.concatenate([g[:12].ravel(), g[-12:].ravel(), g[:, :12].ravel(), g[:, -12:].ravel()])
    tint = np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()
    pcts = np.percentile(g, [1, 5, 25, 50, 75, 95, 99])
    hist = np.histogram(g, bins=16, range=(0, 1))[0] / g.size
    return {
        "acquisition": np.array([dx / (dy + 1e-6), col_profile, tint, np.log(len(raw)),
                                 border.mean(), border.std(), float(im.size[0]) / im.size[1]]),
        "brightness": np.r_[g.mean(), g.std(), pcts, hist],
    }


def cv_auc(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from xraytarteeb.metrics import bootstrap_ci, roc_auc

    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {}
    for name, model in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                        ("boosting", HistGradientBoostingClassifier(max_iter=200, random_state=seed))):
        s = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        out[name] = {"auc": round(roc_auc(y, s), 3), "auc_ci95": [round(v, 3) for v in bootstrap_ci(roc_auc, y, s, 500)]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {}
    for d in map(Path, args.data):
        paths, y = read_dataset(d)
        F = [features(p) for p in paths]
        res[d.name] = {"n": len(y), "n_tb": int(y.sum())}
        for group in ("acquisition", "brightness"):
            res[d.name][group] = cv_auc(np.stack([f[group] for f in F]), y)
        res[d.name]["both"] = cv_auc(np.stack([np.r_[f["acquisition"], f["brightness"]] for f in F]), y)
        print(d.name, json.dumps({k: v for k, v in res[d.name].items() if isinstance(v, dict)}), flush=True)
    args.out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
