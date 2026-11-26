"""Command line entry point: `xraytarteeb <command>`."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from . import __version__

IMAGE_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg"}


def _settings(args):
    from .config import Settings

    s = Settings.load(args.config)
    if getattr(args, "mode", None):
        s.triage.mode = args.mode
    return s


def _expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMAGE_SUFFIXES)
        else:
            out.append(p)
    return out


def cmd_info(args) -> int:
    from .engine import TriageEngine

    eng = TriageEngine(_settings(args))
    th = eng.thresholds
    print(json.dumps({
        "model": eng.model_info().model_dump(),
        "mode": th.mode,
        "thresholds": {"tb_high": th.tb_high, "tb_urgent": th.tb_urgent, "abnormality": th.abnormality,
                       "source": th.source},
        **({"urgency_tiers_DRAFT": th.urgency_tiers} if th.mode == "general" else {}),
        "chest_xray_checks": {"feature": eng.feature_ref is not None, "autoencoder": eng.ae is not None},
        "offline": eng.settings.privacy.offline,
        "data_dir": str(eng.settings.data_dir),
    }, indent=2))
    return 0


def cmd_download_weights(args) -> int:
    from .models import XRVAutoencoderOOD, load_backbone, verify_weights, weight_files

    s = _settings(args)
    model_dir = Path(args.model_dir or s.model_dir).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    for bb in args.backbones or [s.model.backbone]:
        load_backbone(bb, model_dir)
    XRVAutoencoderOOD(model_dir)
    for bb in args.backbones or [s.model.backbone]:
        files = weight_files(bb, model_dir, include_ae=True)
        verify_weights(files)
        for p in files:
            print(f"ok  {p}  ({p.stat().st_size / 1e6:.0f} MB, SHA-256 verified)")
    print(f"Copy {model_dir} to the hospital server and set model.model_dir (or XRT_MODEL_DIR) to it.")
    return 0


def cmd_triage(args) -> int:
    s = _settings(args)
    if args.overlays:  # explicit opt-in for this run
        s.explain.enabled = True
        print("note: heatmaps show model attention, not lesion locations (docs/results.md §9)", file=sys.stderr)
    paths = _expand(args.paths)
    if not paths:
        print("no images found", file=sys.stderr)
        return 1
    if args.store:
        from .service import TriageService

        svc = TriageService(s)
        outs = svc.process_many([(p, None) for p in paths], channel="cli")
    else:
        from .engine import TriageEngine

        outs = TriageEngine(s).triage_many(paths)

    if args.overlays:
        import cv2

        Path(args.overlays).mkdir(parents=True, exist_ok=True)
        for o in outs:
            if (ov := o.overlay()) is not None:
                cv2.imwrite(str(Path(args.overlays) / f"{o.result.result_id}.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    if args.jsonl:
        with open(args.jsonl, "w") as fh:
            for o in outs:
                fh.write(o.result.model_dump_json() + "\n")
    rows = [
        {"rank": i, "priority": o.result.priority.value, "tb_score": o.result.tb_score,
         "abnormality_score": o.result.abnormality_score,
         "findings": "; ".join(f.label for f in o.result.flagged_findings[:3]),
         "flags": "; ".join(q.code for q in o.result.quality_flags),
         "source": o.result.study.source_name, "result_id": o.result.result_id}
        for i, o in enumerate(outs, 1)
    ]
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        tb = "-" if r["tb_score"] is None else f"{r['tb_score']:.2f}"
        ab = "-" if r["abnormality_score"] is None else f"{r['abnormality_score']:.2f}"
        print(f"{r['rank']:>4}  {r['priority']:<13} tb={tb:<5} abn={ab:<5} {r['source']}  {r['findings']} {r['flags']}")
    return 0


def cmd_serve_api(args) -> int:
    import uvicorn

    from .api.server import create_app

    uvicorn.run(create_app(_settings(args)), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_serve_ui(args) -> int:
    from .ui.gradio_app import launch

    launch(_settings(args), demo=args.demo, host=args.host, port=args.port)
    return 0


def cmd_listen_dicom(args) -> int:
    from .integrations.dicom_listener import serve_dicom
    from .service import TriageService

    serve_dicom(TriageService(_settings(args)), args.ae_title, args.host, args.port)
    return 0


def cmd_watch(args) -> int:
    from .integrations.watch_folder import watch
    from .service import TriageService

    n = watch(TriageService(_settings(args)), Path(args.folder), args.interval, once=args.once)
    if args.once:
        print(f"processed {n} files")
    return 0


def cmd_worklist(args) -> int:
    from .worklist import Worklist

    s = _settings(args)
    for it in Worklist(s.data_dir, s.triage.routine_max_wait_minutes, False).items(limit=args.limit):
        od = " OVERDUE" if it.overdue else ""
        tb = "-" if it.tb_score is None else f"{it.tb_score:.2f}"
        ab = "-" if it.abnormality_score is None else f"{it.abnormality_score:.2f}"
        print(f"{it.position:>4}  {it.effective_priority.value:<13}{od} tb={tb:<5} abn={ab:<5}"
              f" acc={it.accession_number or '-'} {it.source_name or ''} waited={it.waiting_minutes:.0f}min")
    return 0


def cmd_stats(args) -> int:
    from .worklist import Worklist

    s = _settings(args)
    print(json.dumps(Worklist(s.data_dir, store_previews=False).stats(), indent=2))
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate, read_labels, write_calibration
    from .engine import TriageEngine

    s = _settings(args)
    s.site_calibration = None  # calibrate against the uncalibrated head
    cal = calibrate(TriageEngine(s), read_labels(Path(args.labels), Path(args.images)), args.site,
                    args.target_sensitivity, args.urgent_specificity)
    write_calibration(cal, Path(args.out))
    print(json.dumps(cal.model_dump(), indent=2))
    print(f"\nWrote {args.out}. Set site_calibration: {args.out} in the config to use it.")
    return 0


def cmd_evaluate(args) -> int:
    from .calibrate import evaluate, read_labels
    from .engine import TriageEngine

    s = _settings(args)
    if args.device:
        s.model.device = args.device
    res = evaluate(TriageEngine(s), read_labels(Path(args.labels), Path(args.images), args.group_column))
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


def cmd_train(args) -> int:
    from .training.train_tb_head import train

    s = _settings(args)
    if args.device:
        s.model.device = args.device
    if args.backbone:
        s.model.backbone = args.backbone
    if args.square:
        s.model.square = args.square
    res = train(s, [Path(d) for d in args.data], Path(args.out), Path(args.report) if args.report else None,
                version=args.version, head_input=args.head_input, target_sensitivity=args.target_sensitivity,
                urgent_specificity=args.urgent_specificity, cache_dir=Path(args.cache) if args.cache else None,
                feature_ref_out=Path(args.feature_ref_out) if args.feature_ref_out else None,
                ae_stats=args.ae_stats, balance_datasets=args.balance_datasets, nonnegative=args.nonnegative)
    print("zero-shot abnormality AUC:", {k: v["auc"] for k, v in res["zero_shot_abnormality"].items()})
    for inp, by_ds in res.get("lodo", {}).items():
        print(f"leave-one-dataset-out AUC ({inp}):", {k: v["auc"] for k, v in by_ds.items()})
    cv = res["pooled_cv"]
    print(f"pooled CV AUC {cv['auc']} {cv['auc_ci95']}; high: {cv['high']}; urgent: {cv['urgent']}")
    print(f"saved {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xraytarteeb", description="On-premise chest X-ray triage (not a diagnostic device).")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--config", help="YAML config (or set XRT_CONFIG)")
    p.add_argument("--mode", choices=["tb_screening", "general"],
                   help="Triage mode (overrides config): tb_screening, or general with draft urgency tiers")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show model, thresholds and calibration").set_defaults(fn=cmd_info)

    q = sub.add_parser("download-weights", help="Fetch model weights once, for offline use")
    q.add_argument("--model-dir")
    q.add_argument("--backbones", nargs="*")
    q.set_defaults(fn=cmd_download_weights)

    q = sub.add_parser("triage", help="Triage files or folders and print the worklist")
    q.add_argument("paths", nargs="+")
    q.add_argument("--csv")
    q.add_argument("--jsonl")
    q.add_argument("--overlays", help="Folder for model-attention heatmaps (turns them on for this run)")
    q.add_argument("--store", action="store_true", help="Also add to the local worklist, audit log and sinks")
    q.set_defaults(fn=cmd_triage)

    q = sub.add_parser("serve-api", help="REST API for other hospital services")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=8000)
    q.set_defaults(fn=cmd_serve_api)

    q = sub.add_parser("serve-ui", help="Radiologist worklist UI (Gradio)")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=7860)
    q.add_argument("--demo", action="store_true", help="Public demo mode: nothing is stored")
    q.set_defaults(fn=cmd_serve_ui)

    q = sub.add_parser("listen-dicom", help="DICOM C-STORE receiver for PACS/modality routing")
    q.add_argument("--ae-title", default="XRAYTARTEEB")
    q.add_argument("--host", default="0.0.0.0")
    q.add_argument("--port", type=int, default=11112)
    q.set_defaults(fn=cmd_listen_dicom)

    q = sub.add_parser("watch", help="Process files dropped into a folder")
    q.add_argument("folder")
    q.add_argument("--interval", type=float, default=5.0)
    q.add_argument("--once", action="store_true")
    q.set_defaults(fn=cmd_watch)

    q = sub.add_parser("worklist", help="Print the pending worklist")
    q.add_argument("--limit", type=int, default=50)
    q.set_defaults(fn=cmd_worklist)

    sub.add_parser("stats", help="Monitoring stats from radiologist reviews").set_defaults(fn=cmd_stats)

    q = sub.add_parser("calibrate", help="Set TB thresholds on local confirmed cases")
    q.add_argument("--labels", required=True, help="CSV with filename,label")
    q.add_argument("--images", required=True)
    q.add_argument("--site", required=True)
    q.add_argument("--out", default="site_calibration.yaml")
    q.add_argument("--target-sensitivity", type=float, default=0.90)
    q.add_argument("--urgent-specificity", type=float, default=0.95)
    q.set_defaults(fn=cmd_calibrate)

    q = sub.add_parser("evaluate", help="Score a labelled set with the current model and thresholds")
    q.add_argument("--labels", required=True, help="CSV with filename,label[,group]")
    q.add_argument("--images", required=True)
    q.add_argument("--group-column", help="Optional column for subgroup results (e.g. health/sick/tb)")
    q.add_argument("--device", help="cpu, cuda or auto")
    q.add_argument("--out", help="Write the JSON report here")
    q.set_defaults(fn=cmd_evaluate)

    q = sub.add_parser("train-tb-head", help="Train the TB head on labelled datasets")
    q.add_argument("--data", nargs="+", required=True, help="Dataset folders with images/ and labels.csv")
    q.add_argument("--out", required=True)
    q.add_argument("--report")
    q.add_argument("--version", default="1.0")
    q.add_argument("--backbone")
    q.add_argument("--square", choices=["pad", "crop"])
    q.add_argument("--head-input", choices=["finding_logits", "pooled"], default="finding_logits")
    q.add_argument("--feature-ref-out", help="Also save the chest X-ray feature reference here")
    q.add_argument("--ae-stats", action="store_true", help="Also record autoencoder errors (slow)")
    q.add_argument("--balance-datasets", action="store_true",
                   help="Give every dataset (and each class within it) equal weight in training")
    q.add_argument("--nonnegative", action="store_true",
                   help="Constrain all finding weights to be >= 0 (no finding can lower the TB score)")
    q.add_argument("--device", help="cpu, cuda or auto")
    q.add_argument("--cache", help="Folder to cache extracted features")
    q.add_argument("--target-sensitivity", type=float, default=0.90)
    q.add_argument("--urgent-specificity", type=float, default=0.95)
    q.set_defaults(fn=cmd_train)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
