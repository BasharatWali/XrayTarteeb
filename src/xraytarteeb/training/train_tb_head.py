"""Train and evaluate the linear TB head on a frozen backbone.

Protocol:
1. Extract per-image features once; the backbone is never updated.
   Two candidate head inputs are kept: the 18 finding logits and the pooled
   features.
2. Leave-one-dataset-out (LODO): train on the other datasets, test on the
   held-out one with thresholds fixed from the training side. This is the
   closest available proxy for deploying at a new hospital. It is run for both
   head inputs and reported side by side.
3. Pooled stratified 5-fold CV for the chosen input; out-of-fold scores set the
   default thresholds (high = 90% sensitivity, urgent = 95% specificity).
4. Fit the final head on all data and save it as JSON.

The L2 strength is chosen by inner 5-fold CV on the training portion only.
The backbone's zero-shot abnormality score is reported as a baseline.

Needs scikit-learn (pip install xraytarteeb[train]).
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..config import DEFAULT_ABNORMALITY_FINDINGS, Settings
from ..io import load_image
from ..metrics import operating_point, sens_spec, summary, threshold_for_sensitivity, threshold_for_specificity
from ..models import FeatureReference, TBHead, XRVAutoencoderOOD, check_weights, load_backbone
from ..preprocess import to_tensor

log = logging.getLogger(__name__)

CS = np.logspace(-4, 2, 13)
INPUT_KEYS = {"finding_logits": "logits", "pooled": "pooled"}


def read_dataset(root: Path) -> tuple[list[Path], np.ndarray]:
    """A dataset folder holds images/ and labels.csv (filename,label[,source])."""
    root = Path(root)
    with open(root / "labels.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [root / "images" / r["filename"] for r in rows], np.array([int(r["label"]) for r in rows])


@torch.no_grad()
def extract(settings: Settings, paths: list[Path], with_ood: bool = False, batch: int = 16) -> dict:
    s = settings
    check_weights(s.model.backbone, s.model_dir, with_ood, offline=False)
    dev = s.device
    bb = load_backbone(s.model.backbone, s.model_dir).to(dev)
    ood = XRVAutoencoderOOD(s.model_dir).to(dev) if with_ood else None
    pooled, logits, findings, errors = [], [], [], []
    for i in range(0, len(paths), batch):
        pix = [load_image(p).pixels for p in paths[i:i + batch]]
        x = torch.cat([to_tensor(px, bb.input_size, s.model.square)[0] for px in pix]).to(dev)
        out = bb.run(x)
        pooled.append(out.pooled.cpu().numpy())
        logits.append(out.logits.cpu().numpy())
        findings.append(bb.finding_scores(out.logits).cpu().numpy())
        if ood is not None:
            x224 = x if bb.input_size == 224 else torch.cat([to_tensor(px, 224, s.model.square)[0] for px in pix])
            errors.extend(ood.score(x224[j:j + 1]) for j in range(len(x224)))
        log.info("features %d/%d", min(i + batch, len(paths)), len(paths))
    out = {"pooled": np.concatenate(pooled), "logits": np.concatenate(logits),
           "findings": np.concatenate(findings), "labels": np.array(bb.labels)}
    if errors:
        out["ood"] = np.array(errors)
    return out


class _NonNegLogistic:
    """Logistic regression whose coefficients are all >= 0, so no finding can lower the TB score.

    Unconstrained fits on correlated findings gave TB signs such as Fibrosis and Atelectasis
    negative weights (docs/results.md §12). L2 strength C is chosen by inner 5-fold CV AUC.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    @staticmethod
    def _solve(Z, y, w, C):
        from scipy.optimize import minimize

        def f(p):
            b, c = p[0], p[1:]
            t = Z @ c + b
            sig = 1 / (1 + np.exp(-t))
            loss = np.sum(w * (np.logaddexp(0, t) - y * t)) + 0.5 / C * c @ c
            g = w * (sig - y)
            return loss, np.r_[g.sum(), Z.T @ g + c / C]

        r = minimize(f, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B",
                     bounds=[(None, None)] + [(0, None)] * Z.shape[1])
        return r.x[0], r.x[1:]

    def fit(self, Z, y, sample_weight=None):
        from sklearn.model_selection import StratifiedKFold

        from ..metrics import roc_auc

        w = sample_weight if sample_weight is not None else np.where(
            y == 1, len(y) / (2 * max(1, y.sum())), len(y) / (2 * max(1, len(y) - y.sum())))
        best = (-1.0, None)
        for C in CS:
            aucs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=self.seed).split(Z, y):
                b, c = self._solve(Z[tr], y[tr], w[tr], C)
                aucs.append(roc_auc(y[te], Z[te] @ c + b))
            if np.mean(aucs) > best[0]:
                best = (float(np.mean(aucs)), C)
        self.C_ = np.array([best[1]])
        b, c = self._solve(Z, y, w, best[1])
        self.intercept_, self.coef_ = np.array([b]), c[None, :]
        return self

    def predict_proba(self, Z):
        p = 1 / (1 + np.exp(-(Z @ self.coef_[0] + self.intercept_[0])))
        return np.c_[1 - p, p]


NONNEGATIVE = False  # set by train(); module-level so the LODO/CV helpers pick it up


def _fit(X: np.ndarray, y: np.ndarray, seed: int = 0, groups: np.ndarray | None = None):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    w = None if groups is None else balanced_weights(y, groups)
    scaler = StandardScaler().fit(X, sample_weight=w)
    if NONNEGATIVE:
        return scaler, _NonNegLogistic(seed).fit(scaler.transform(X), y, sample_weight=w)
    clf = LogisticRegressionCV(
        Cs=CS, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc",
        class_weight="balanced" if w is None else None, max_iter=5000, n_jobs=-1,
    ).fit(scaler.transform(X), y, sample_weight=w)
    return scaler, clf


def balanced_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Equal total weight for every (dataset, class) cell, so a large dataset cannot dominate."""
    cells = np.asarray(groups) * 2 + np.asarray(y)
    uniq, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    return len(y) / (len(uniq) * counts[inv])


def _scores(model, X: np.ndarray) -> np.ndarray:
    scaler, clf = model
    return clf.predict_proba(scaler.transform(X))[:, 1]


def _oof(X: np.ndarray, y: np.ndarray, strata: np.ndarray, seed: int,
         groups: np.ndarray | None = None) -> np.ndarray:
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strata):
        oof[te] = _scores(_fit(X[tr], y[tr], seed, None if groups is None else groups[tr]), X[te])
    return oof


def _abnormality(findings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    idx = [i for i, lab in enumerate(labels) if lab in DEFAULT_ABNORMALITY_FINDINGS]
    return findings[:, idx].max(1)


def _lodo(names, feats, ys, key, target_sensitivity, n_boot, seed, balance=False) -> dict:
    res = {}
    for i, held in enumerate(names):
        Xtr = np.concatenate([f[key] for j, f in enumerate(feats) if j != i])
        ytr = np.concatenate([y for j, y in enumerate(ys) if j != i])
        gtr = np.concatenate([np.full(len(y), j) for j, y in enumerate(ys) if j != i]) if balance else None
        strata = ytr if gtr is None else ytr + 2 * gtr
        thr = threshold_for_sensitivity(ytr, _oof(Xtr, ytr, strata, seed, gtr), target_sensitivity)
        s_ext = _scores(_fit(Xtr, ytr, seed, gtr), feats[i][key])
        local = threshold_for_sensitivity(ys[i], s_ext, target_sensitivity)
        res[held] = {
            "trained_on": [n for n in names if n != held],
            **summary(ys[i], s_ext, n_boot),
            "at_training_threshold": operating_point(ys[i], s_ext, thr, n_boot),
            # optimistic: threshold picked on the test set itself, i.e. what local calibration recovers
            "at_local_threshold": {"threshold": round(local, 4),
                                   "specificity": round(sens_spec(ys[i], s_ext, local)[1], 3)},
        }
    return res


def train(
    settings: Settings,
    datasets: list[Path],
    out: Path,
    report: Path | None = None,
    version: str = "1.0",
    head_input: str = "finding_logits",
    target_sensitivity: float = 0.90,
    urgent_specificity: float = 0.95,
    cache_dir: Path | None = None,
    feature_ref_out: Path | None = None,
    ae_stats: bool = False,
    balance_datasets: bool = False,
    nonnegative: bool = False,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    global NONNEGATIVE
    NONNEGATIVE = nonnegative
    s = settings
    names, feats, ys = [], [], []
    for d in datasets:
        paths, y = read_dataset(d)
        cache = Path(cache_dir) / f"{Path(d).name}_{s.model.backbone}_{s.model.square}.npz" if cache_dir else None
        f = dict(np.load(cache, allow_pickle=False)) if cache and cache.exists() else None
        if f is None or "logits" not in f:
            f = extract(s, paths, with_ood=ae_stats)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, **f)
        names.append(Path(d).name)
        feats.append(f)
        ys.append(y)
        log.info("%s: %d images, %d TB", names[-1], len(y), y.sum())

    res: dict = {
        "backbone": s.model.backbone, "square": s.model.square, "head_input": head_input, "version": version,
        "balance_datasets": balance_datasets, "nonnegative": nonnegative,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": {n: {"n": int(len(y)), "n_tb": int(y.sum())} for n, y in zip(names, ys)},
        "target_sensitivity": target_sensitivity, "urgent_specificity": urgent_specificity,
        "zero_shot_abnormality": {n: summary(y, _abnormality(f["findings"], f["labels"]), n_boot)
                                  for n, f, y in zip(names, feats, ys)},
    }
    if len(names) > 1:
        res["lodo"] = {inp: _lodo(names, feats, ys, key, target_sensitivity, n_boot, seed, balance_datasets)
                       for inp, key in INPUT_KEYS.items()
                       if not (nonnegative and inp == "pooled")}  # constrained 1,024-d fits: slow, not needed

    key = INPUT_KEYS[head_input]
    X = np.concatenate([f[key] for f in feats])
    y = np.concatenate(ys)
    strata = np.concatenate([yy + 2 * k for k, yy in enumerate(ys)])  # dataset x label
    groups = strata // 2 if balance_datasets else None
    oof = _oof(X, y, strata, seed, groups)
    high = threshold_for_sensitivity(y, oof, target_sensitivity)
    urgent = max(threshold_for_specificity(y, oof, urgent_specificity), high)
    res["pooled_cv"] = {
        **summary(y, oof, n_boot),
        "high": operating_point(y, oof, high, n_boot),
        "urgent": operating_point(y, oof, urgent, n_boot),
        "per_dataset_auc": {n: summary(y[strata // 2 == k], oof[strata // 2 == k], n_boot)["auc"]
                            for k, n in enumerate(names)},
    }
    errs = [f["ood"] for f in feats if "ood" in f]
    if errs:
        e = np.concatenate(errs)
        res["ood_error_on_training_cxrs"] = {q: float(np.percentile(e, p)) for q, p in
                                             (("p50", 50), ("p99", 99), ("p99_9", 99.9))} | {"max": float(e.max())}

    scaler, clf = _fit(X, y, seed, groups)
    head = TBHead(
        backbone=s.model.backbone, version=version, input=head_input,
        labels=[str(v) for v in feats[0]["labels"]] if head_input == "finding_logits" else [],
        mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_[0], intercept=float(clf.intercept_[0]),
        thresholds={"high": high, "urgent": urgent},
        meta={
            "trained_on": res["datasets"], "square": s.model.square, "C": float(clf.C_[0]),
            "balance_datasets": balance_datasets, "nonnegative": nonnegative,
            "threshold_source": f"pooled 5-fold CV: high at {target_sensitivity:.0%} sensitivity, "
                                f"urgent at {urgent_specificity:.0%} specificity",
            "pooled_cv_auc": res["pooled_cv"]["auc"],
            "lodo_auc": {k: v["auc"] for k, v in res.get("lodo", {}).get(head_input, {}).items()},
            "created_at": res["created_at"],
            "intended_use": "Triage ordering of adult frontal chest X-rays. Not for diagnosis.",
        },
    )
    head.save(out)
    res["head_file"] = str(out)
    if feature_ref_out:
        ref = FeatureReference.fit(np.concatenate([f["pooled"] for f in feats]), s.model.backbone,
                                   s.model.square, trained_on=res["datasets"], created_at=res["created_at"])
        ref.save(feature_ref_out)
        res["feature_ref"] = {"file": str(feature_ref_out), "threshold": ref.threshold}
    if report:
        Path(report).write_text(json.dumps(res, indent=2))
    return res
