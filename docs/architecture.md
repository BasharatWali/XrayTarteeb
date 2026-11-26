# Architecture

XrayTarteeb is one feature module of a larger hospital platform. It does one job: given a chest
X-ray, return a reading priority with reasons. It owns its own small store (the worklist) and
announces results to the rest of the platform through events. It does not own patients, orders or
reports.

```mermaid
flowchart LR
    subgraph Hospital network
        MOD[X-ray unit / CR reader] -- DICOM C-STORE --> PACS[(PACS e.g. Orthanc)]
        PACS -- auto-route CR/DX --> L
        MOD -. hot folder .-> W
        HIS[HIS / RIS / other modules] -- REST --> A

        subgraph XrayTarteeb
            L[DICOM listener] --> S
            W[Watch folder] --> S
            A[REST API] --> S
            U[Review UI] --> S
            S[TriageService] --> E[TriageEngine]
            S --> WL[(Worklist SQLite)]
            S --> AU[(Audit log JSONL)]
            S --> K[Event sinks]
        end
        K -- webhook / FHIR Observation + Task --> HIS
        RAD[Radiologist] -- reads in priority order --> U
    end
```

## Layers

| Layer | Module | Responsibility | Side effects |
|---|---|---|---|
| Contract | `schemas.py` | `TriageResult`, `Priority`, `Review`; versioned by `SCHEMA_VERSION` | none |
| Engine | `engine.py` | load → quality checks → model → priority (→ Grad-CAM if enabled) | none (pure) |
| Models | `models/` | `Backbone` interface, TorchXRayVision backbones, JSON TB head, OOD autoencoder | none |
| Policy | `triage.py` | thresholds → priority and human-readable reasons | none |
| Service | `service.py` | engine + worklist + audit + sinks; the one entry point for all channels | local disk, local network |
| Channels | `api/`, `ui/`, `integrations/`, `cli.py` | REST, Gradio, DICOM listener, hot folder, CLI | via the service |
| Calibration | `calibrate.py`, `training/` | site thresholds; training the TB head | writes files |

The engine has no side effects, so it can be embedded directly (`TriageEngine(settings).triage(path)`)
by a platform that wants to manage storage itself. Channels never talk to the engine directly.
They go through `TriageService`, so every path writes the same audit record and emits the same event.

## Per-image pipeline

1. **Load** (`io/loader.py`): DICOM (modality and VOI LUT, MONOCHROME1 inversion, multi-frame;
   JPEG Lossless and JPEG-LS via pylibjpeg, JPEG 2000 via Pillow, RLE via pydicom) or PNG/JPEG
   (8 and 16 bit). Very large images are reduced to 2048 px.
2. **Metadata checks** (`quality.py`): wrong modality, lateral view, age under 15, unexpected body
   part, AP film.
3. **Pixel checks**: resolution, contrast, aspect ratio.
4. **Model**: centre crop to a square, then one DenseNet forward pass without autograd. It gives the
   18 finding logits (scores normalised so 0.5 is each finding's operating point) and the pooled
   features. The TB head is a logistic regression on the 18 logits.
5. **Is it a chest X-ray?** The distance of the pooled features from 800 reference chest X-rays
   (free, on by default). An optional autoencoder check runs before the model. See
   `docs/results.md` §4 for what each catches and misses.
6. **Policy**: priority and reasons (see below).
7. **Explain** (opt-in, `explain.enabled: false` by default; the heatmaps did not locate lesions in
   testing, `docs/results.md` §9): only for studies moved to URGENT or HIGH. Grad-CAM for the reason that moved them
   (critical finding, then TB score, then top flagged finding). Autograd runs only through the
   small head on top of the detached feature map, so the heatmap costs milliseconds. It is mapped
   back through the crop onto the original image, and weak activations stay transparent.

## Priority policy (`triage.py`)

Two modes share the same model scores. Set `triage.mode` in the config, or pass `--mode` on the
command line. Every result records the mode that produced it.

**`tb_screening`** (default). TB-focused, the scope of WHO's CAD recommendation:

| Priority | When | FHIR Task.priority |
|---|---|---|
| URGENT | TB score ≥ urgent threshold, or a critical finding (default Pneumothorax ≥ 0.85) | stat |
| HIGH | TB score ≥ TB threshold, or abnormality score ≥ 0.75 | asap |
| NOT_ASSESSED | any blocking quality flag, or a decode/processing error | urgent |
| ROUTINE | everything else | routine |

**`general`** (hospital worklist). Each finding sits in an urgency tier (`triage.urgency_tiers`):

| Priority | When | FHIR Task.priority |
|---|---|---|
| URGENT | a critical-tier finding ≥ 0.85, or TB score ≥ urgent threshold | stat |
| HIGH | an urgent-tier finding ≥ 0.75, or TB score ≥ TB threshold (infection control) | asap |
| NOT_ASSESSED | as above | urgent |
| ABNORMAL | a non-urgent-tier finding ≥ 0.75 | routine |
| ROUTINE | everything else | routine |

| Tier (DRAFT) | Findings |
|---|---|
| critical | Pneumothorax |
| urgent | Consolidation, Pneumonia, Effusion, Edema, Mass, Lung Opacity, Infiltration, Enlarged Cardiomediastinum |
| non_urgent | Cardiomegaly, Emphysema, Fibrosis, Pleural Thickening, Nodule, Lung Lesion, Atelectasis |
| ignore | Hernia, Fracture (unreliable outputs, or not a triage signal) |

**The tier mapping is a draft and is not clinically validated.** A radiologist must review it
before use. It ranks by *type of finding*, then by the model's *confidence that the finding is
present*. It is **not** a severity score: the model doesn't measure size or severity, and its 18
outputs are calibrated separately, so their scores aren't comparable. Some urgent conditions
can't be detected at all because they aren't among the 18 labels: free air under the diaphragm,
misplaced tubes and lines, signs of aortic dissection.

Safety rules that the tests enforce:

- **AI failure never lowers priority.** Unreadable, out-of-scope or non-chest images go to
  NOT_ASSESSED, which is read *before* ROUTINE. `TriageEngine.triage()` never raises: any decode
  or processing error becomes NOT_ASSESSED, so one bad file cannot stop a batch.
- **Nothing is called normal.** ROUTINE means "no score above threshold; read in normal order".
- **No starvation.** ROUTINE, ABNORMAL and NOT_ASSESSED studies that wait longer than
  `routine_max_wait_minutes` are read as HIGH (overdue, oldest first). The queue is ordered over
  every pending study, so a new urgent study can never be hidden by a backlog.
- **Thresholds are traceable.** Every result records the backbone, TB head version and calibration
  in use, and every reason names the threshold that was crossed and where it came from.
- **A calibration can't be applied to the wrong model.** A site calibration records the backbone,
  crop mode and a content fingerprint of the TB head. The engine refuses it if any of them differ,
  even when a retrained head reuses a version string.

## Privacy by design

- Runs on the hospital's own server, on CPU. No GPU and no cloud are needed.
- `privacy.offline: true` (the default) means nothing is downloaded at runtime. Weights come from a
  local folder, and `download-weights` is run once on a connected machine (the Docker image does it
  at build time).
- The raw PatientID is held in memory only to compute `subject_ref`, a keyed HMAC-SHA256 pseudonym.
  The key is generated locally and never leaves the server. The audit log, events and FHIR output
  carry only the pseudonym. Patient names are never read. File names (which can contain names)
  are kept out of logs, error messages and exported events.
- Event sinks refuse non-private addresses unless `allow_remote_sinks: true` is set deliberately.
  The check runs on every send, environment proxies are ignored and redirects are refused.
- The REST API refuses to start without an API key. In hospital mode, the review screen refuses to
  listen beyond localhost without logins (`XRT_UI_AUTH`) and records reviews under the logged-in
  user.
- XrayTarteeb's own model files (TB head, feature reference) are plain JSON, so loading them can
  never run code. The TorchXRayVision weights are PyTorch pickle files; they are checked against
  SHA-256 hashes pinned in `models/xrv_backend.py` before loading.
- Received DICOM images are written to a spool folder before they are acknowledged, so a crash or
  restart cannot lose a study that a PACS believes was delivered.
- Uploads are limited by size, file count and pixel count (no decompression bombs).
- Gradio analytics are off and its upload cache is purged every 30 minutes. The public Hugging
  Face demo stores nothing and warns users not to upload patient images.

## Extending

- **New backbone:** subclass `models.base.Backbone` (implement `run` and `finding_scores`), register
  it in `models/xrv_backend.BACKBONES`, train a head with `xraytarteeb train-tb-head --backbone ...`.
- **New finding head** (e.g. silicosis, COVID): same pattern as `TBHead`. Add a score to
  `TriageResult` and a rule to `TriagePolicy`.
- **New output channel:** implement `emit(result)` (the `ResultSink` protocol) and add a `kind` to
  `SinkConfig`.
- **Scaling up:** the worklist is SQLite, which suits one server. A larger deployment can swap
  `Worklist` for Postgres behind the same methods and run several engine workers.
