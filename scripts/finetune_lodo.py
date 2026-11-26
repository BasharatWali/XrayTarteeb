"""Does fine-tuning the whole network on a GPU beat the shipped frozen design at an unseen site?

Leave-one-dataset-out. For each held-out dataset, four models are trained on the
remaining datasets, with the same images, preprocessing and splits, then scored
on the held-out one:

  frozen_logit_head     frozen TorchXRayVision DenseNet, logistic regression on its 18 finding logits (shipped)
  frozen_pooled_head    frozen DenseNet, logistic regression on the 1,024 pooled features
  finetune_pooled_head  whole network fine-tuned, new TB output on the pooled features (standard transfer learning)
  finetune_logit_head   whole network fine-tuned, TB output on the 18 finding logits

Training data is split 90/10 (stratified). The validation part picks the best epoch
and the 90%-sensitivity threshold, which is then applied unchanged to the held-out set.

    python scripts/finetune_lodo.py --data data/shenzhen data/montgomery data/tbx11k \
        --model-dir weights --cache cache --out runs/finetune_lodo.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from xraytarteeb.io import load_image
from xraytarteeb.metrics import operating_point, roc_auc, summary, threshold_for_sensitivity
from xraytarteeb.models import load_backbone
from xraytarteeb.preprocess import to_square
from xraytarteeb.training.train_tb_head import _fit, _scores, read_dataset

SIZE = 224
BACKBONE = "xrv-densenet121-res224-all"


def load_arrays(root: Path, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    f = cache / f"{root.name}_crop_u8_{SIZE}.npz"
    if f.exists():
        d = np.load(f)
        return d["x"], d["y"]
    paths, y = read_dataset(root)
    x = np.empty((len(paths), SIZE, SIZE), np.uint8)
    for i, p in enumerate(paths):
        sq, _ = to_square(load_image(p).pixels, "crop")
        x[i] = np.round(cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA) * 255)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, y=y)
    return x, y


def to_input(xb: torch.Tensor, device: str) -> torch.Tensor:
    return (xb.to(device).float() / 255.0 * 2048 - 1024).unsqueeze(1)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Per-image small rotation, scale, shift and contrast change."""
    b, dev = x.shape[0], x.device
    ang = (torch.rand(b, device=dev) - 0.5) * 2 * math.radians(7)
    sc = 1 + (torch.rand(b, device=dev) - 0.5) * 0.2
    t = (torch.rand(b, 2, device=dev) - 0.5) * 0.1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    gain = 1 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.2
    return (x * gain).clamp(-1024, 1024)


class TBNet(nn.Module):
    def __init__(self, densenet: nn.Module, head_input: str):
        super().__init__()
        self.net, self.head_input = densenet, head_input
        self.tb = nn.Linear(1024 if head_input == "pooled" else len(densenet.pathologies), 1)

    def features(self, x):
        pooled = F.adaptive_avg_pool2d(F.relu(self.net.features(x)), 1).flatten(1)
        return pooled, self.net.classifier(pooled)

    def forward(self, x):
        pooled, logits = self.features(x)
        return self.tb(pooled if self.head_input == "pooled" else logits).squeeze(1)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: str, fn=None, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = to_input(torch.from_numpy(x[i:i + batch]), device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            r = (fn or model)(xb)
        out.append(r.float().cpu() if isinstance(r, torch.Tensor) else r)
    return torch.cat(out).numpy() if isinstance(out[0], torch.Tensor) else out


def frozen_features(model_dir: Path, x: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    net = TBNet(load_backbone(BACKBONE, model_dir).model, "logits").to(device)
    parts = predict(net, x, device, fn=net.features)
    return (np.concatenate([p[0].float().cpu().numpy() for p in parts]),
            np.concatenate([p[1].float().cpu().numpy() for p in parts]))


def finetune(model_dir, head_input, xtr, ytr, xva, yva, args, device) -> tuple[nn.Module, float, int]:
    torch.manual_seed(args.seed)
    model = TBNet(load_backbone(BACKBONE, model_dir).model, head_input).to(device)
    model.net.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": model.net.parameters(), "lr": args.lr_backbone},
                             {"params": model.tb.parameters(), "lr": args.lr_head}], weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(xtr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_backbone, args.lr_head], total_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    pos_weight = torch.tensor(float((ytr == 0).sum()) / max(1, int((ytr == 1).sum())), device=device)
    xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr).float()
    best_auc, best_state, best_ep = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(xt)).split(args.batch):
            xb, yb = augment(to_input(xt[idx], device)), yt[idx].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        auc = roc_auc(yva, predict(model, xva, device))
        print(f"    epoch {ep}: val AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, best_state, best_ep = auc, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(best_state)
    return model, best_auc, best_ep


def report(yva, sva, yte, ste, n_boot, **extra) -> dict:
    thr = threshold_for_sensitivity(yva, sva, 0.90)
    return {**summary(yte, ste, n_boot), "val_auc": round(roc_auc(yva, sva), 4),
            "at_val_90_sensitivity_threshold": operating_point(yte, ste, thr, n_boot), **extra}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", choices=["pooled", "logits"], default=["pooled", "logits"],
                    help="Which fine-tuned heads to train (frozen heads are always fitted)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    names, X, Y = [], [], []
    for d in map(Path, args.data):
        x, y = load_arrays(d, args.cache)
        names.append(d.name)
        X.append(x)
        Y.append(y)
        print(f"{d.name}: {len(y)} images, {int(y.sum())} TB", flush=True)
    feats = [frozen_features(args.model_dir, x, device) for x in X]

    rng = np.random.default_rng(args.seed)
    results: dict = {"datasets": {n: {"n": len(y), "n_tb": int(y.sum())} for n, y in zip(names, Y)},
                     "settings": {k: v for k, v in vars(args).items() if k not in ("data", "model_dir", "cache", "out")},
                     "held_out": {}}
    for h, held in enumerate(names):
        t0 = time.time()
        tr_idx = [i for i in range(len(names)) if i != h]
        x = np.concatenate([X[i] for i in tr_idx])
        y = np.concatenate([Y[i] for i in tr_idx])
        pooled = np.concatenate([feats[i][0] for i in tr_idx])
        logits = np.concatenate([feats[i][1] for i in tr_idx])
        va = np.concatenate([rng.choice(np.nonzero(y == k)[0], max(1, int(0.1 * (y == k).sum())), replace=False)
                             for k in (0, 1)])
        tr = np.setdiff1d(np.arange(len(y)), va)
        print(f"held out {held}: train {len(tr)}, val {len(va)}, test {len(Y[h])}", flush=True)

        r = {}
        for name, F_tr, F_te in (("frozen_logit_head", logits, feats[h][1]), ("frozen_pooled_head", pooled, feats[h][0])):
            m = _fit(F_tr[tr], y[tr], args.seed)
            r[name] = report(y[va], _scores(m, F_tr[va]), Y[h], _scores(m, F_te), args.n_boot)
        for head_input in args.variants:
            print(f"  fine-tuning ({head_input} head)", flush=True)
            model, val_auc, ep = finetune(args.model_dir, head_input, x[tr], y[tr], x[va], y[va], args, device)
            r[f"finetune_{head_input.replace('logits', 'logit')}_head"] = report(
                y[va], predict(model, x[va], device), Y[h], predict(model, X[h], device), args.n_boot, best_epoch=ep)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        results["held_out"][held] = r
        print(f"  {held}: " + ", ".join(f"{k} AUC {v['auc']:.3f}" for k, v in r.items())
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        args.out.write_text(json.dumps(results, indent=2))  # save progress after each fold
    print(json.dumps({h: {k: v["auc"] for k, v in r.items()} for h, r in results["held_out"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
