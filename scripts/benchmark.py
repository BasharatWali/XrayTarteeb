"""Per-image CPU latency of the engine.

    python scripts/benchmark.py --images data/montgomery/images --model-dir ~/.cache/xraytarteeb/weights -n 40
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch

from xraytarteeb.config import Settings
from xraytarteeb.engine import TriageEngine


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    paths = sorted(Path(args.images).glob("*.png"))[: args.n]
    tmp = Path(tempfile.mkdtemp())
    results = {}
    for name, explain, target, ae in [("scores only", False, "auto", False),
                                      ("scores + heatmap", True, "tb", False),
                                      ("scores + heatmap + autoencoder check", True, "tb", True)]:
        s = Settings()
        s.model.model_dir = Path(args.model_dir)
        s.model.num_threads = args.threads
        s.privacy.pseudonym_key_file = tmp / "key"
        s.explain.target = target
        s.quality.ae_check = ae
        eng = TriageEngine(s)
        eng.triage(paths[0], explain=explain)  # warm-up
        times = []
        for p in paths:
            t = time.perf_counter()
            eng.triage(p, explain=explain)
            times.append((time.perf_counter() - t) * 1000)
        results[name] = {"median_ms": round(statistics.median(times)), "p90_ms": round(sorted(times)[int(0.9 * len(times)) - 1])}
    results["torch_threads"] = torch.get_num_threads()
    results["n_images"] = len(paths)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
