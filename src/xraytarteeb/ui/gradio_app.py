"""Radiologist review screen.

demo=True  : public demo (Hugging Face Spaces). Results live only in the
             browser session; nothing is written to disk.
demo=False : hospital mode. Uses the shared worklist, previews and audit log,
             and records the radiologist's decision for monitoring.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry from hospital servers

from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from ..config import Settings  # noqa: E402
from ..schemas import DISCLAIMER, Review, ReviewDecision, TriageResult  # noqa: E402

COLUMNS = ["#", "Priority", "TB score", "Abnormality", "Model flags", "Quality", "File"]
EXAMPLES_DIR = Path(os.environ.get("XRT_EXAMPLES_DIR", "examples"))
DEMO_MAX_FILES = 50  # keeps one demo batch inside a GPU time slot

HEADER = """# XrayTarteeb · chest X-ray triage
Upload a batch of chest X-rays (DICOM, PNG or JPG). Each one is scored for signs of TB and other
abnormalities, and the batch is sorted so the most urgent films are read first.
"""

DEMO_NOTE = """> **Demo only.** Do not upload real patient images here. For hospital use, install the package and
> run it on your own server, where no image leaves the building."""


def _u8(a: np.ndarray | None) -> np.ndarray | None:
    return None if a is None else (np.clip(a, 0, 1) * 255).astype(np.uint8)


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{v:.2f}"


def _row(i: int, r: TriageResult) -> list:
    return [
        i, r.priority.value.replace("_", " ").upper(), _fmt(r.tb_score), _fmt(r.abnormality_score),
        ", ".join(f.label for f in r.flagged_findings[:3]),
        ", ".join(q.code for q in r.quality_flags), r.study.source_name or "",
    ]


def _details(r: TriageResult, overdue: bool = False) -> str:
    lines = [f"### {r.priority.value.replace('_', ' ').title()}" + (" (overdue, moved up)" if overdue else "")]
    lines += [f"- {x}" for x in r.reasons]
    if r.findings:
        lines.append("\n**Model finding scores** (0.5 = the model's operating point)\n")
        lines.append("| Finding | Score |\n|---|---|")
        lines += [f"| {'**' + f.label + '**' if f.flagged else f.label} | {f.score:.2f} |" for f in r.findings[:8]]
    if r.quality_flags:
        lines.append("\n**Quality checks**")
        lines += [f"- `{q.code}`: {q.message}" for q in r.quality_flags]
    if r.heatmap_target:
        lines.append(f"\nHeatmap: model attention for *{r.heatmap_target}*. In testing it did not locate "
                     "radiologist-marked lesions better than a fixed map of typical TB sites. "
                     "Do not use it to find lesions.")
    m = r.model
    mode = "general (draft urgency tiers)" if r.mode == "general" else "TB screening"
    lines.append(f"\n<sub>mode: {mode} · {m.backbone} · {m.tb_head or 'no TB head'} · calibration: {m.calibration} · "
                 f"{r.timings_ms.get('total', 0):.0f} ms</sub>")
    lines.append(f"\n> {r.disclaimer}")
    return "\n".join(lines)


def build(settings: Settings | None = None, demo: bool = False, gpu: Callable | None = None) -> gr.Blocks:
    """gpu: optional decorator for the demo's scoring step, e.g. spaces.GPU on ZeroGPU.

    It wraps only a pure function (paths in, results out), because ZeroGPU runs it in a
    forked worker and pickles the results back.
    """
    settings = settings or Settings.load()
    if demo:
        from ..engine import TriageEngine, sort_outputs

        engine, service = TriageEngine(settings), None

        def score(paths: list[str]) -> list:
            return sort_outputs([engine.triage(p) for p in paths])

        if gpu is not None:
            score = gpu(score)
    else:
        from ..service import TriageService

        service = TriageService(settings)
        engine = service.engine

    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".dcm"}) \
        if EXAMPLES_DIR.is_dir() else []

    def run(files, session):
        paths = [f if isinstance(f, str) else f.name for f in (files or [])]
        if not paths:
            raise gr.Error("Add at least one image")
        if demo:
            if len(paths) > DEMO_MAX_FILES:
                raise gr.Error(f"The demo takes up to {DEMO_MAX_FILES} images at a time")
            outs = score(paths)
            session = {o.result.result_id: (o.result, _u8(o.image), o.overlay()) for o in outs}
            order = [o.result.result_id for o in outs]
            rows = [_row(i, o.result) for i, o in enumerate(outs, 1)]
        else:
            service.process_many([(p, Path(p).name) for p in paths], channel="ui")
            rows, order = refresh()
        # Open the top of the queue straight away; clicking a row shows another film.
        return rows, order, session, *show(order[0] if order else None, session)

    def refresh():
        items = service.worklist.items(limit=500)
        rows, order = [], []
        for it in items:
            r = service.worklist.get(it.result_id)
            row = _row(it.position, r)
            if it.overdue:
                row[1] += " (overdue)"
            rows.append(row)
            order.append(it.result_id)
        return rows, order

    def select(order, session, evt: gr.SelectData):
        idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if idx is None or idx >= len(order):
            return None, None, "", None
        return show(order[idx], session)

    def show(rid, session):
        if rid is None:
            return None, None, "", None
        if demo:
            r, image, ov = session[rid]
            return image, ov, _details(r), rid
        r = service.worklist.get(rid)
        img = service.worklist.preview_path(rid, "image")
        ov = service.worklist.preview_path(rid, "overlay")
        return (str(img) if img else None), (str(ov) if ov else None), _details(r), rid

    def save_review(rid, decision, reviewer, note, request: gr.Request):
        if not rid:
            raise gr.Error("Select a study first")
        if not decision:
            raise gr.Error("Choose a decision")
        # With logins enabled, the review is recorded under the logged-in user, not a typed name.
        who = (getattr(request, "username", None) or reviewer or "").strip()[:64]
        if not who:
            raise gr.Error("Enter your name or staff ID")
        service.review(rid, Review(decision=ReviewDecision(decision), reviewer=who, note=note or None))
        rows, order = refresh()
        return rows, order, f"Saved review for {rid[:8]}"

    # Gradio keeps uploads in a temp cache; purge files older than 30 min every 30 min.
    with gr.Blocks(title="XrayTarteeb", analytics_enabled=False, delete_cache=(1800, 1800)) as app:
        mode_note = ("\n**Mode: general radiology.** Urgency tiers are a draft and need clinical sign-off."
                     if settings.triage.mode == "general" else "\n**Mode: TB screening.**")
        gr.Markdown(HEADER + mode_note + ("\n" + DEMO_NOTE if demo else ""))
        order = gr.State([])
        session = gr.State({})
        selected = gr.State(None)
        with gr.Row():
            files = gr.File(file_count="multiple", file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                            label="Chest X-rays", scale=3)
            with gr.Column(scale=1):
                run_btn = gr.Button("Triage batch", variant="primary")
                if examples:
                    ex_btn = gr.Button("Load sample X-rays")
                if not demo:
                    refresh_btn = gr.Button("Refresh worklist")
        table = gr.Dataframe(headers=COLUMNS, interactive=False, wrap=True,
                             label="Worklist: read from the top. The top film is shown below; click a row to review another.")
        with gr.Row():
            img = gr.Image(label="X-ray", interactive=False, height=520)
            ov = gr.Image(label="Model attention (not a lesion locator)", interactive=False, height=520,
                          visible=settings.explain.enabled)
        details = gr.Markdown()
        if not demo:
            with gr.Row():
                decision = gr.Radio([d.value for d in ReviewDecision], label="Radiologist decision")
                reviewer = gr.Textbox(label="Reviewer (name or staff ID)", max_lines=1)
                note = gr.Textbox(label="Note (optional)", max_lines=2)
            with gr.Row():
                save_btn = gr.Button("Save review")
                status = gr.Markdown()
        gr.Markdown(f"<sub>{DISCLAIMER}</sub>")

        run_btn.click(run, [files, session], [table, order, session, img, ov, details, selected])
        table.select(select, [order, session], [img, ov, details, selected])
        if examples:
            ex_btn.click(lambda: examples, None, files)
        if not demo:
            refresh_btn.click(refresh, None, [table, order])
            save_btn.click(save_review, [selected, decision, reviewer, note], [table, order, status])
            app.load(refresh, None, [table, order])
    return app


def _logins(raw: str | None) -> list[tuple[str, str]]:
    pairs = [p.split(":", 1) for p in (raw or "").split(",") if ":" in p]
    return [(u.strip(), pw) for u, pw in pairs if u.strip() and pw]


def launch(settings: Settings | None = None, demo: bool = False, host: str = "127.0.0.1", port: int = 7860):
    settings = settings or Settings.load()
    logins = _logins(os.environ.get(settings.api.ui_auth_env))
    if not demo and not logins and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            f"Refusing to serve the hospital worklist on {host} without logins. "
            f'Set {settings.api.ui_auth_env}="user:password,..." or bind to 127.0.0.1.'
        )
    app = build(settings, demo)
    app.launch(server_name=host, server_port=port, theme=gr.themes.Soft(), auth=logins or None,
               max_file_size=f"{settings.api.max_upload_mb}mb", show_error=True)
