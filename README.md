# XrayTarteeb

**On-premise chest X-ray triage for TB and other abnormalities.** *Tarteeb* (ترتیب) is Urdu for
order or priority.

XrayTarteeb scores each chest X-ray for signs of TB and other abnormalities and sorts the reading
queue so the most urgent films are read first. It runs on a hospital's
own CPU server, so no image or patient data leaves the building. It is built as one feature module
of a larger hospital system, with DICOM, REST, FHIR and event interfaces.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/basharatwali/XrayTarteeb), with public sample X-rays.

> **Triage aid only.** It reorders the queue and never makes a diagnosis. A qualified reader reads
> every film. It is not a cleared medical device.

## Why

- Pakistan had about **670,000 estimated TB cases in 2024** and accounts for **7.2% of the world's
  undiagnosed cases** (WHO Global TB Report 2025).
- It has roughly **2 to 10 radiologists per million people**, so chest X-rays wait in
  first-come, first-served queues.
- WHO endorses computer-aided detection for TB screening and triage in people aged 15 and over. The
  validated products are commercial, closed and priced per scan or per licence. Models trained
  elsewhere also lose accuracy at new sites, so each hospital needs to calibrate locally.

Full evidence and sources: [docs/research.md](docs/research.md).

## What it does

![XrayTarteeb architecture: chest X-rays come in from PACS, upload or a watch folder; are read and checked; scored by a frozen TorchXRayVision model into a TB score and an abnormality score, with an opt-in heatmap; ranked by priority; then sent to the worklist, hospital systems and the radiologist review screen](docs/images/architecture.png)

Two modes share the same model (`--mode` or `triage.mode`):

| Priority | **TB screening** (default) | **General radiology** (draft urgency tiers) |
|---|---|---|
| **Urgent** | TB score at or above the urgent threshold, or possible pneumothorax | Critical-tier finding (pneumothorax), or TB at the urgent threshold |
| **High** | TB score at or above the TB threshold, or abnormality score ≥ 0.75 | Urgent-tier finding (e.g. effusion, consolidation, mass, edema), or TB |
| **Not assessed** | AI couldn't assess (lateral, under 15, not a chest X-ray, unreadable). Read before routine | Same |
| **Abnormal** | n/a | Non-urgent-tier finding (e.g. cardiomegaly, nodule, fibrosis) |
| **Routine** | Below thresholds; read in normal order. Never labelled "normal" | Same |

Routine (and abnormal) films waiting longer than 4 hours move up, so nothing waits forever.

General mode orders films by *type of finding*, then by the model's confidence that the finding
is present. It is **not** a severity score, and its tier mapping is a draft that a radiologist
must sign off (`docs/architecture.md`).

### Sample run on the live demo

![The live demo after triaging the four sample X-rays: both TB films ranked URGENT at the top, both normal films ROUTINE, with the most urgent film open below](docs/images/demo_space.png)

The [live demo](https://huggingface.co/spaces/basharatwali/XrayTarteeb) ranked its four sample films like this:

| Rank | Film | Dataset label | Priority | TB score | Abnormality |
|---|---|---|---|---|---|
| 1 | MCUCXR_0104_1 | TB | Urgent | 0.91 | 0.54 |
| 2 | CHNCXR_0455_1 | TB | Urgent | 0.90 | 0.80 (lung opacity flagged) |
| 3 | MCUCXR_0001_0 | Normal | Routine | 0.17 | 0.58 |
| 4 | CHNCXR_0001_0 | Normal | Routine | 0.15 | 0.51 |

These films come from the Montgomery and Shenzhen sets the TB head was trained on, so they show
what the output looks like, not how accurate it is. For accuracy, see Results.

## Results

The shipped TB head was trained on the NLM Shenzhen (662 images) and Montgomery (138) sets. It
was then tested, unchanged, on **TBX11K**: 8,400 films with biologically confirmed TB, half of the
non-TB films showing other lung disease. Intervals are 95% bootstrap:

| Test | AUC | Sensitivity / specificity at the "high" threshold |
|---|---|---|
| Pooled 5-fold CV (Shenzhen + Montgomery) | 0.904 (0.882–0.924) | 0.90 / 0.75 |
| New site: trained Shenzhen → tested Montgomery | 0.933 (0.875–0.974) | 0.88 / 0.80 |
| New site: trained Montgomery → tested Shenzhen | 0.840 (0.809–0.870) | 0.88 / 0.53 |
| **Untouched external test: TBX11K** | **0.833 (0.817–0.849)** | **0.94 / 0.38** |

- **It still finds TB at a new site, but it flags too much there.** On TBX11K it caught 94% of TB
  films but moved 65% of all films up. Even with the threshold re-set on that data, specificity was
  0.48, below WHO's 70% triage benchmark. TB vs other lung disease is the weak spot (AUC 0.80).
  **Do not use the default thresholds without local evaluation and calibration.**
- **Lesson from the build:** the usual transfer-learning head (on 1,024 deep features) scored AUC
  0.92 in CV but **0.48 at a new site**, because it had learned the training hospital's quirks. A
  head on the backbone's 18 named findings transfers far better and is the one shipped.
- **GPU fine-tuning (Colab T4):** it helped only when trained on thousands of diverse films. It
  clearly beat the shipped head on one held-out site (0.86 vs 0.74), tied on another, and collapsed
  when trained on 800 films (0.58). It is not adopted yet (see results §6).
- **Heatmaps are off by default.** They show model attention, not lesion location. On radiologist-marked TB regions in
  three datasets, they did *worse* than a fixed map of typical TB locations. On TBX11K the peak
  hit a lesion 44% of the time vs 71% for that map (results §9).
- **Where the score comes from is only partly settled.** On Shenzhen and Montgomery, filling the
  lungs grey made TB and normal films nearly indistinguishable (AUC 0.56–0.60). Erasing the
  radiologist-marked lesions also lowered the score more than erasing random lung patches. On
  TBX11K, heads trained there still reached AUC 0.67 with the lungs grey, so some information
  outside the lungs is used. Its source (lung outline, hila, or dataset artifacts) is not yet
  known (results §10).
- **A public Pakistani TB set can't be used for training.** Its TB and normal films came through
  different pipelines (trivial image traits separate them almost perfectly). Adding it to training
  dropped transfer to Shenzhen to chance. On it, the shipped TB score was *inverted*, because the
  head gives TB signs such as fibrosis negative weights. A sign-constrained head (`--nonnegative`)
  avoids that. On TBX11K it caught more old TB but confused TB with other diseases more, and was
  worse overall, so it is not adopted (results §12–13).
- **Fine-tuning still doesn't beat the shipped model consistently,** even with four datasets.
  Every fine-tuned model was far below it on TBX11K (best 0.666 vs 0.833), so no fine-tuned
  weights are shipped (results §6, §13).
- **General mode:** on TBX11K the findings-based abnormality score separated diseased from healthy
  films at AUC 0.822. The urgency-tier ordering itself still needs site-calibrated TB thresholds
  before it can be evaluated (results §13).
- The "is this a chest X-ray?" check rejects 100% of non-medical photos and inverted films, and
  0.4% of real held-out films, though 4% of TBX11K's real films. Rotated films mostly pass (a known
  gap).

Details, including the failure that shaped the design: [docs/results.md](docs/results.md).
Model card: [MODEL_CARD.md](MODEL_CARD.md).

## Quick start

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all]"

xraytarteeb download-weights                    # once, on a machine with internet (SHA-256 checked)
xraytarteeb triage path/to/xrays/ --csv worklist.csv   # add --overlays DIR for opt-in heatmaps
xraytarteeb serve-ui                            # radiologist screen at http://127.0.0.1:7860
XRT_API_KEY=$(openssl rand -hex 24) xraytarteeb serve-api   # REST API at http://127.0.0.1:8000/docs
xraytarteeb listen-dicom --port 11112           # receive images routed from PACS
```

Docker (weights are baked in, runs with no internet; *not yet tested: the image has not been built*):

```bash
docker build -t xraytarteeb .
export XRT_API_KEY=$(openssl rand -hex 24) XRT_UI_AUTH="dr_ali:choose-a-password"
docker compose up                       # API + review UI (with login) + DICOM receiver
docker compose --profile pacs up        # plus an Orthanc PACS that auto-routes chest films
```

## Calibrate at your hospital

The shipped thresholds come from two public datasets. Before relying on the order, collect local
films with confirmed TB status. First see how the current model does on them, then set your own
thresholds:

```bash
xraytarteeb evaluate --labels local_labels.csv --images local_xrays/ --out local_check.json
xraytarteeb calibrate --labels local_labels.csv --images local_xrays/ \
    --site "District Hospital" --target-sensitivity 0.90 --out site_calibration.yaml
# then set `site_calibration: site_calibration.yaml` in the config
```

The engine refuses a calibration file made for a different model version.

## Integrating with a hospital system

| Channel | Use |
|---|---|
| DICOM C-STORE | PACS or X-ray units route CR/DX images. Orthanc auto-routing script included |
| REST API | `/v1/triage`, `/v1/worklist`, `/v1/results/{id}/fhir`, `/v1/results/{id}/review`, `/v1/stats` |
| Events | JSONL, webhook, or FHIR R4 Bundle (`Observation` + `Task` with reading priority) |
| Python | `TriageEngine` (pure) or `TriageService` (with worklist, audit and events) |

See [docs/integration.md](docs/integration.md) and [docs/architecture.md](docs/architecture.md).

## Privacy and safety

- On-premise CPU inference, offline by default, no telemetry (Gradio analytics off).
- Raw patient IDs never reach logs, events or FHIR output. They are replaced by a keyed pseudonym
  whose key stays on the server. File names stay out of logs and exported events.
- Event targets must be on the hospital network unless explicitly allowed (no proxies, no
  redirects).
- The API needs a key and the review screen needs logins when reachable from other machines.
- XrayTarteeb's model files are plain JSON. The TorchXRayVision weights are pickle files, so they
  are checked against pinned SHA-256 hashes before loading.
- AI failures can't lower a patient's priority, a backlog can't hide a new urgent study, and every
  result records the model, thresholds and calibration used.
- Radiologist reviews are stored next to AI priorities, so `/v1/stats` can show drift after
  deployment.

## Train the TB head yourself

```bash
python scripts/download_public_tb_data.py --out data            # Shenzhen + Montgomery, ~320 MB
xraytarteeb train-tb-head --data data/shenzhen data/montgomery \
    --out tb_head.json --report report.json --cache features/
```

Any folder with `images/` and `labels.csv` (`filename,label`) works, including your own data.
Add `--device cuda` on a GPU.

**On a GPU (Colab):** [notebooks/colab_training.ipynb](notebooks/colab_training.ipynb) runs three
experiments on TBX11K (11,200 images, CC BY 4.0, biologically confirmed TB, including "sick but not
TB" films): an untouched external test of the shipped head, a head trained on three sites, and a
full fine-tuning comparison under leave-one-site-out (`scripts/finetune_lodo.py`).

## Project layout

```
src/xraytarteeb/
  schemas.py        result contract shared with other services
  engine.py         load → quality → model → heatmap → priority (pure)
  service.py        engine + worklist + audit log + event sinks
  triage.py         priority policy
  quality.py        input checks
  models/           backbone interface, TorchXRayVision backbones, JSON TB head
  io/               DICOM/PNG/JPG loading, pseudonymisation
  integrations/     DICOM listener, watch folder, FHIR, sinks
  api/  ui/  cli.py REST API, Gradio review screen, command line
  calibrate.py      site thresholds
  training/         TB head training and evaluation
notebooks/          Colab GPU experiments (TBX11K)
scripts/            data download, TBX11K prep, input-check evaluation, benchmark, fine-tuning test
deploy/             Hugging Face Space, Orthanc routing
docs/               research, architecture, integration, results
tests/              run without model weights (fake backbone)
```

## Hugging Face Space

Live: [huggingface.co/spaces/basharatwali/XrayTarteeb](https://huggingface.co/spaces/basharatwali/XrayTarteeb).

`deploy/huggingface/build_space.sh dist/hf_space data/montgomery/images/MCUCXR_0104_1.png ...`
assembles a demo Space (demo mode stores nothing). Upload it to a Gradio Space with
`hf upload <user>/XrayTarteeb dist/hf_space . --repo-type space`; a plain `git push` is rejected
because the example images are binary. It runs on CPU or ZeroGPU hardware. On ZeroGPU each batch
borrows a GPU through `@spaces.GPU`; hospital installs stay CPU-only.

## Acknowledgements

- TorchXRayVision: Cohen J.P. et al., MIDL 2022.
- Shenzhen and Montgomery chest X-ray sets: Jaeger S. et al., Quant Imaging Med Surg 2014.

## Licence

Apache-2.0 for the code. Model weights and datasets keep their own terms (see [NOTICE](NOTICE)).

Author: Basharat Ali
