# Model card: XrayTarteeb TB triage head v1.0

## Summary

| | |
|---|---|
| Task | Order a chest X-ray reading queue. Score each film for TB signs and general abnormality. |
| Output | `tb_score`, `abnormality_score`, 18 finding scores, priority (urgent/high/not_assessed/routine); optional Grad-CAM heatmap, off by default |
| Backbone | TorchXRayVision DenseNet-121, 224 px, weights `densenet121-res224-all` (frozen) |
| TB head | Logistic regression on the backbone's 18 finding logits (JSON, 18 coefficients) |
| Runtime | CPU only; about 0.22 s per image on a 4-core laptop (heatmap adds ~7 ms when enabled; optional autoencoder check: 0.7 s) |
| Licence | Code Apache-2.0. Weights: see NOTICE |
| Author | Basharat Ali |

## Intended use

- **Users:** radiology departments and TB screening programmes, run on the hospital's own server.
- **Use:** reorder the reading worklist so films more likely to show TB or other abnormalities are
  read first. A qualified reader still reads every film.
- **Modes:** `tb_screening` (default) is the use evaluated in this card. `general` ranks by draft
  urgency tiers of the 18 findings. That mapping is not clinically validated, and the model's
  per-finding accuracy has not been tested on external data. On TBX11K its abnormality score
  separated diseased from healthy films at AUC 0.822, but the tier ordering was masked by
  uncalibrated TB thresholds (`docs/results.md` §13). It is for research and evaluation until a
  radiologist signs off the tiers and a local validation is done.
- **Population:** adults and adolescents aged 15 and over, frontal (PA/AP) chest radiographs from
  CR or DR units. This matches the scope of WHO's recommendation on computer-aided detection.

## Out of scope

- Diagnosis, ruling TB out, or deciding who gets a confirmatory test without a human reader.
- Children under 15, lateral views, CT, or any non-chest image. These are flagged and shown as
  NOT_ASSESSED, never scored.
- Clinical deployment without local calibration and regulatory clearance (DRAP in Pakistan).

## Training data

| Dataset | Images | TB | Origin | Licence |
|---|---|---|---|---|
| Shenzhen (NLM) | 662 | 336 | Shenzhen No.3 Hospital, China; digital radiography | Public research dataset |
| Montgomery (NLM) | 138 | 58 | Montgomery County, USA; computed radiography | Public research dataset |

The backbone weights come from TorchXRayVision. They were trained on NIH ChestX-ray14, PadChest,
CheXpert, MIMIC-CXR, Google NIH labels, OpenI and RSNA Pneumonia, none of which overlap with the TB
sets above.

## Evaluation

Full details are in `docs/results.md`. Intervals are 95% bootstrap.

| Test | AUC | At the shipped/transferred "high" threshold |
|---|---|---|
| Pooled 5-fold CV (both sets, 800 images) | 0.904 (0.882–0.924) | sens 0.901, spec 0.746 (0.704–0.786) |
| Trained on Shenzhen, tested on Montgomery | 0.933 (0.875–0.974) | sens 0.879, spec 0.800 |
| Trained on Montgomery, tested on Shenzhen | 0.840 (0.809–0.870) | sens 0.878, spec 0.534 |
| Zero-shot abnormality score (no TB training), Montgomery / Shenzhen | 0.894 / 0.764 | n/a |
| **Untouched external: TBX11K train+val** (8,064 scored; 336 not assessed) | **0.833 (0.817–0.849)** | sens 0.936, **spec 0.375** (65% flagged) |
| TBX11K, TB vs healthy / TB vs sick but not TB | 0.869 / 0.796 | spec 0.377 / 0.374 |

Shipped thresholds (from pooled CV): high = 0.315 (90% sensitivity), urgent = 0.732 (95%
specificity, 68% sensitivity).

**Design note.** A head on the 1,024 pooled features scored 0.92 in pooled CV, but only 0.48 when
trained on Shenzhen and tested on Montgomery. It had learned site-specific shortcuts. The shipped
head uses the 18 finding logits instead. The input and crop mode were chosen after seeing those
cross-dataset results. TBX11K was opened only after everything was fixed, so its result is the
honest external estimate. Ranking held up (0.833). Specificity at the default threshold did not.

## Limitations

- **Small and old training data.** 800 images from two sites, neither in Pakistan. Performance on
  Pakistani machines and patients is unknown until a site calibrates and validates locally.
- **Low specificity at a new site.** On TBX11K, the default threshold flagged 65% of films
  (specificity 0.375). Re-setting it on that data reached 0.481 at 90% sensitivity, still below
  WHO's 70% triage benchmark. A site must run `xraytarteeb evaluate` and `calibrate` first. It may
  also need a different operating point, accepting lower sensitivity for a usable flag rate.
- **Negative weights on TB signs.** The head gives Fibrosis, Atelectasis and Enlarged
  Cardiomediastinum negative weights, so chronic or fibrotic-looking TB can score lower. On a
  Pakistani public set, where TB films look like digitized film, the TB score inverted (AUC 0.294).
  Film-digitized or photographed X-rays, common where analog film is still used, are out of scope
  until validated locally (`docs/results.md` §12).
- **TB vs other lung disease** is harder than TB vs healthy (AUC 0.796 vs 0.869 on TBX11K). The
  head was trained only on TB vs normal films.
- **Labels are dataset-level TB/normal labels**, not culture-confirmed per lesion. Some "normal"
  films may contain other disease.
- **Heatmaps do not locate lesions, so they are off by default** (`explain.enabled`). They are Grad-CAM on a 7x7 grid. Against radiologist
  consensus boxes they did no better than a fixed map of typical TB locations (`docs/results.md`
  §9). Treat them as model attention only. On TBX11K's independent boxes they did worse than that map.
- **Information outside the lungs.** On Shenzhen/Montgomery the score depends on the lungs, and
  partly on the lesions. On TBX11K, heads trained there kept AUC 0.672 with the lungs filled grey,
  so they use something outside the segmented lungs. The source is not yet identified
  (`docs/results.md` §10).
- **More "abnormal lung" than "TB".** Removing the boxed lesions lowered the TB score but left
  every flagged film flagged. Together with TB vs other disease at AUC 0.796, this shows the head
  responds to general lung abnormality more than to TB-specific patterns.
- **The chest X-ray check is imperfect.** It rejects all tested photos and inverted films, but
  most rotated or upside-down films pass (`docs/results.md` §4).
- **Centre crop trims tall films.** On portrait films the crop can cut the top of the lung apices,
  where post-primary TB is common. The crop still transferred better than padding on the public
  data. `model.square: pad` is available but needs its own head and calibration.
- **The score is not a probability of TB in your population.** It is a ranking score. Only the
  thresholds from local calibration have a meaning (target sensitivity) at your site.

## Ethical and privacy considerations

- Designed so no patient data leaves the hospital: on-premise CPU inference, offline by default,
  keyed pseudonyms in logs and events, and no telemetry.
- The safety rules in `docs/architecture.md` make sure an AI failure cannot push a patient down the
  queue.
- Fairness across age, sex and HIV status has **not** been measured; the public sets lack enough
  metadata. Sites should check performance by subgroup during local validation.
