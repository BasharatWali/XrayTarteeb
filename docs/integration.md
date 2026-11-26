# Integration guide

Four ways to connect XrayTarteeb to a hospital system. They can be combined, because all of them
share one worklist.

## 1. DICOM routing (no code changes in the hospital)

Run the receiver and point the PACS or X-ray unit at it as an extra DICOM destination:

```bash
xraytarteeb --config configs/default.yaml listen-dicom --ae-title XRAYTARTEEB --port 11112
```

- Accepts CR and DX storage (uncompressed, JPEG Lossless, JPEG 2000 Lossless) and C-ECHO.
- Each image is written to `data_dir/dicom_spool/` and then acknowledged, and a worker thread
  processes it. Studies still in the spool after a restart are processed on start-up. If 1,000
  studies are waiting, it replies `0xA700` (out of resources) so the sender retries later.
- With Orthanc, `deploy/orthanc/autoroute.lua` forwards every new CR/DX instance automatically:
  `docker compose --profile pacs up`.

## 2. REST API

```bash
export XRT_API_KEY=$(openssl rand -hex 24)
xraytarteeb serve-api --host 0.0.0.0 --port 8000     # bind to the hospital network only
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness (no key needed) |
| GET | `/v1/info` | model, thresholds and their source, schema version |
| POST | `/v1/triage` | multipart `files` (one or more), returns `TriageResult[]` sorted by priority |
| GET | `/v1/worklist?status=pending&limit=200` | ordered queue, with aging applied |
| GET | `/v1/results/{id}` | one result |
| GET | `/v1/results/{id}/fhir[?transaction=true]` | FHIR R4 Bundle (Observation + Task) |
| GET | `/v1/results/{id}/image.png`, `/overlay.png` | previews for a viewer (`overlay.png` only when heatmaps are enabled) |
| POST | `/v1/results/{id}/review` | `{"decision": "tb_suspected"\|"other_abnormal"\|"normal"\|"unreadable", "reviewer": "...", "note": "..."}` |
| GET | `/v1/stats` | monitoring: priority mix, radiologist agreement |

Interactive docs are served at `/docs`. Example:

```bash
curl -s -H "X-API-Key: $XRT_API_KEY" -F files=@study1.dcm -F files=@study2.dcm \
     http://xrt.hospital.local:8000/v1/triage | jq '.[] | {priority, tb_score, reasons}'
```

## 3. Events (push)

Configure `sinks` in the YAML. Each finished result is sent to every sink:

- `jsonl`: append to `data_dir/events.jsonl` (for log shippers or batch jobs).
- `webhook`: `POST {"event": "xraytarteeb.triage.completed", "result": TriageResult}`.
- `fhir`: `POST` a transaction Bundle (`Observation` with the scores, `Task` with the reading
  priority, both linked to the `ImagingStudy` by Study Instance UID, and the `Task` grouped by
  accession number).

Webhook and FHIR targets must resolve to private or loopback addresses unless
`privacy.allow_remote_sinks: true`.

## 4. Python (embedding in another service)

```python
from xraytarteeb import Settings, TriageEngine, TriageService

engine = TriageEngine(Settings.load("configs/default.yaml"))   # pure, no storage
out = engine.triage("study.dcm")
print(out.result.priority, out.result.tb_score, out.result.reasons)

service = TriageService(Settings.load("configs/default.yaml"))  # with worklist, audit, sinks
service.process(open("study.dcm", "rb").read(), filename="study.dcm", channel="my-module")
```

## Result contract

`TriageResult` (`schemas.py`, `schema_version` "1.0"):

```json
{
  "schema_version": "1.1",
  "result_id": "9f2c...",
  "created_at": "2026-11-14T10:02:11Z",
  "study": {"study_instance_uid": "1.2...", "accession_number": "ACC123",
            "subject_ref": "sub-4be1c0...", "view_position": "PA", "patient_age_years": 45.0},
  "priority": "high",
  "mode": "tb_screening",
  "rank_score": 0.81,
  "tb_score": 0.8132,
  "abnormality_score": 0.62,
  "findings": [{"label": "Infiltration", "score": 0.62, "flagged": false}],
  "reasons": ["TB score 0.81 at or above threshold 0.47 (site calibration 'District Hospital' 2026-11-01)"],
  "quality_flags": [],
  "heatmap_target": null,
  "model": {"package_version": "0.1.0", "backbone": "xrv-densenet121-res224-all",
            "tb_head": "tb-head-1.0", "calibration": "District Hospital@2026-11-01"},
  "timings_ms": {"load": 14.0, "model": 190.4, "explain": 6.1, "total": 214.2},
  "disclaimer": "Triage aid only. ..."
}
```

Changes that break existing fields bump `schema_version`. Version 1.1 added, without breaking
anything, `mode` (`tb_screening` or `general`) and the `abnormal` priority, which general mode
uses for non-urgent findings and which maps to FHIR `routine`. Consumers that switch on
`priority` should handle `abnormal`.

## Deployment checklist for a hospital

1. Build the Docker image (weights are baked in), or `pip install xraytarteeb[all]` and run
   `download-weights` on a connected machine, then copy the weights folder over.
2. Set `XRT_API_KEY` (the API won't start without it) and `XRT_UI_AUTH` (logins for the review
   screen). Keep `privacy.offline: true`, and bind the API and UI to the internal network only.
   Put a reverse proxy with a request-size limit in front of the API.
3. Collect at least 50, and ideally 100 or more, bacteriologically confirmed TB X-rays plus controls
   from your own machines. Run `xraytarteeb evaluate --labels local.csv --images local/ --group-column group`
   to see how the shipped thresholds do there (overall and per group, e.g. TB vs other lung disease).
   Then run `xraytarteeb calibrate --labels local.csv --images local/ --site "Hospital name"` and
   set `site_calibration` in the config.
4. Run in **silent mode** first: triage happens, but the queue order is not shown to readers. Then
   compare `/v1/stats` against radiologist reviews before turning on reordering.
5. Keep reviewing `tb_prioritised.rate` in `/v1/stats`. A drop means drift (new X-ray unit, new
   population). Re-calibrate.
6. Clinical use needs regulatory clearance (DRAP in Pakistan). Until then, use it for research or
   quality improvement under the hospital's ethics process.
