# Results

All numbers come from saved run files. Nothing is typed by hand.

- **Local runs** (laptop CPU, 14 November 2026): `runs/report_*.json` and `runs/input_check.json`,
  produced by `xraytarteeb train-tb-head` and `scripts/evaluate_input_check.py`.
- **GPU runs** (Colab, Tesla T4, same day): `runs/colab/*.json`, produced by
  `notebooks/colab_training.ipynb`. The executed notebook, with its outputs, is in the repo.

Intervals are 95% stratified bootstrap (1,000 resamples).

**Data**

| Dataset | Films | TB | Origin | Notes |
|---|---|---|---|---|
| Shenzhen (NLM) | 662 | 336 | China, digital radiography | TB vs normal |
| Montgomery (NLM) | 138 | 58 | USA, computed radiography | TB vs normal |
| TBX11K train+val | 8,400 | 800 | China, 512 px | TB biologically confirmed; 3,800 healthy and 3,800 **sick but not TB**; TB types: 630 active, 139 latent, 30 both, 1 untyped (notebook output) |

The TorchXRayVision backbone saw none of these sets during its own training.

## Protocol

- **Leave-one-dataset-out (LODO):** train on the other datasets, test on the held-out one, with
  thresholds fixed on the training side. This stands in for "install at a new hospital".
- **Pooled 5-fold CV:** stratified by dataset and label. Its out-of-fold scores set the shipped
  default thresholds.
- **Zero-shot baseline:** the backbone's own abnormality score (max over 15 findings), with no TB
  training.
- **Untouched external test:** TBX11K was downloaded *after* the shipped head (v1.0) and all its
  design choices were fixed. Nothing was tuned on it.

## Summary

| Question | Answer |
|---|---|
| Does the shipped head rank TB films well at a new, larger, harder site? | **Yes, moderately.** AUC 0.833 on TBX11K, untouched (§4) |
| Does it keep its sensitivity there? | **Yes.** 0.936 at the shipped threshold |
| Does it keep its specificity? | **No.** 0.375 at the shipped threshold, 0.481 after local calibration, below WHO's 70% |
| Can it tell TB from other lung disease? | **Only partly.** AUC 0.796 for TB vs sick-but-not-TB (0.869 vs healthy) |
| Does adding TBX11K to training help? | **No** for the frozen head, even with equal weight per dataset (§5, §11) |
| Does full GPU fine-tuning help? | **Only with thousands of diverse films.** Clear gain on one held-out site, none on another, collapse when trained on 800 films (§6) |
| Do the heatmaps point at the lesions? | **No.** Worse than a fixed map of where TB usually is, on all three datasets (§9) |
| Does general mode separate diseased from healthy films? | **Partly.** Abnormality score AUC 0.822 on TBX11K; the tier ordering itself is untested, because uncalibrated TB thresholds dominate (§13) |
| Can the Pakistani public TB set be used for training? | **No.** Its classes are separable by acquisition traits alone, and adding it made transfer worse (§12) |
| Is the score using information outside the lungs? | **Not on Shenzhen/Montgomery** (near chance with the lungs grey). **Yes on TBX11K** for heads trained there (AUC 0.672 with the lungs grey; §10) |

## 1. The failure that shaped the design

The first head was a logistic regression on DenseNet's 1,024 pooled features, the standard
transfer-learning choice. Pooled CV looked strong: AUC 0.924 (0.905–0.942), *higher* than the
shipped head (`runs/report_densenet121_crop_pooled.json`). LODO showed it doesn't transfer:

| Head input (DenseNet-121, crop) | Test Shenzhen (trained on Montgomery) | Test Montgomery (trained on Shenzhen) |
|---|---|---|
| 1,024 pooled features | 0.760 (0.726–0.797) | **0.483 (0.391–0.579)**, chance level |
| **18 finding logits** (shipped) | **0.840 (0.809–0.870)** | **0.933 (0.875–0.974)** |
| Zero-shot abnormality score (no TB training) | 0.764 (0.729–0.799) | 0.894 (0.831–0.945) |

With 1,024 features and a few hundred images, the head learned what makes *Shenzhen* TB films look
different from *Shenzhen* normal films. Those cues don't hold in Montgomery. With padding instead of
cropping, the Shenzhen-trained head even ranked Montgomery images *backwards* (AUC 0.356,
`runs/report_densenet121_pad.json`). The 18 finding logits were learned by TorchXRayVision on seven
large multi-site datasets. A head over them has little room to learn site quirks.

I chose the head input and crop mode after seeing these LODO results, so on their own they were
optimistic. §4 is the untouched check.

## 2. Configuration comparison

| Backbone | Square | LODO → Shenzhen | LODO → Montgomery | Pooled CV AUC | Spec. at 90% sens. (pooled CV) |
|---|---|---|---|---|---|
| **DenseNet-121, 224 px** | **crop** | **0.840** | **0.933** | **0.904 (0.882–0.924)** | **0.746 (0.704–0.786)** |
| DenseNet-121, 224 px | pad | 0.818 | 0.885 | 0.895 (0.872–0.915) | 0.640 (0.594–0.685) |
| ResNet-50, 512 px | crop | 0.831 | 0.801 | 0.894 (0.870–0.917) | 0.589 (0.544–0.631) |

All rows use the 18-finding-logit head. The ResNet-50 runs at 512 px and is several times slower on
CPU. Its zero-shot abnormality score was near chance on these sets (AUC 0.54 Shenzhen, 0.58
Montgomery). With ResNet-50, a head on its 2,048 pooled features did *not* collapse (LODO 0.870 →
Shenzhen, 0.815 → Montgomery), so the collapse in §1 is a property of the DenseNet-224 features,
not a general rule.

I expected padding to help, because a centre crop can trim the lung apices of tall films. The data
said otherwise: crop matches how TorchXRayVision was trained, while padding adds black borders the
network never saw. Crop is the default and `model.square: pad` remains available.

## 3. Operating points of the shipped head (pooled CV, Shenzhen + Montgomery)

| Threshold | Value | Sensitivity | Specificity | Share of films flagged |
|---|---|---|---|---|
| HIGH (target 90% sensitivity) | 0.315 | 0.901 (0.873–0.929) | 0.746 (0.704–0.786) | 57% |
| URGENT (target 95% specificity) | 0.732 | 0.680 (0.635–0.726) | 0.951 (0.929–0.970) | 36% |

The share flagged depends on prevalence (49% TB in this data). At an unseen site within these two
sets, sensitivity held near target (0.878 Montgomery → Shenzhen, 0.879 Shenzhen → Montgomery), but
specificity swung from 0.534 to 0.800.

## 4. Untouched external test: TBX11K

`runs/colab/tbx11k_external.json`: the shipped v1.0 head and thresholds, run through
`xraytarteeb evaluate`.

| | Result |
|---|---|
| Films scored | 8,064 of 8,400 (336 sent to NOT_ASSESSED by the chest X-ray check, see §7) |
| TB vs all others, AUC | **0.833 (0.817–0.849)** |
| TB vs healthy, AUC | 0.869 (0.853–0.886) |
| TB vs sick but not TB, AUC | 0.796 (0.780–0.813) |
| At shipped HIGH threshold (0.315) | sensitivity **0.936** (0.919–0.954), specificity **0.375** (0.365–0.387), 65% flagged |
| At shipped URGENT threshold (0.732) | sensitivity 0.743 (0.711–0.772), specificity 0.788 (0.779–0.797), 26% flagged |
| Threshold re-set for 90% sensitivity on this data (optimistic) | threshold 0.403, specificity 0.481 (0.470–0.493) |
| Sensitivity at HIGH by TB type | active 0.942 (n=601), latent 0.898 (n=137), active + latent 1.000 (n=30) |
| Zero-shot abnormality score, TB vs all others | AUC 0.576 (0.557–0.596) |

**What this means:**

- **Ranking transferred.** AUC 0.833 at a site no design choice had seen is close to the LODO
  estimates (0.840 and 0.933). The optimism caveat in §1 was not hiding a collapse.
- **Sensitivity transferred, specificity did not.** The model still caught 94% of TB films, but
  it moved 65% of all films up. Even with a threshold re-set on this data, specificity was 0.481,
  below WHO's 70% triage benchmark. Specificity was just as low against *healthy* films (0.377) as
  against sick ones (0.374). Scores on TBX11K sit higher overall, so this is a calibration shift
  as well as a harder population.
- **TB vs other lung disease is the weak spot** (AUC 0.796). The head was trained only on TB vs
  normal films. The low zero-shot abnormality AUC is expected: half of TBX11K's non-TB films are
  diseased, and that score is meant to flag *any* disease.

## 5. Three-site head (v1.1 candidate, not shipped)

`runs/colab/report_3site.json`: the same recipe trained on all three datasets.

| | → Shenzhen | → Montgomery | → TBX11K |
|---|---|---|---|
| LODO, 18-logit head, trained on the other two | 0.752 (0.715–0.788) | 0.911 (0.860–0.954) | 0.826 (0.809–0.843) |
| Same, two-site version (§1) | 0.840 (trained on Montgomery only) | 0.933 (trained on Shenzhen only) | n/a |
| LODO, 1,024 pooled features | 0.689 (0.648–0.731) | 0.524 (0.425–0.607) | 0.857 (0.842–0.872) |

Pooled CV was 0.913 (0.905–0.922). By dataset, that was Shenzhen 0.794 (0.897 in the two-site CV),
Montgomery 0.912 and TBX11K 0.914.

Adding TBX11K, which is 91% of the images, made the head fit TBX11K and transfer *worse* to the
smaller sites. Its coefficients changed character: Pneumonia +1.27 and Cardiomegaly −1.29 lead,
where v1.0 led with Nodule +1.68. It is relearning what separates TB from TBX11K's sick negatives.
There is no untouched site left to test it on. **Decision:** keep v1.0, the only head with an
untouched external result. Next step: weight each dataset equally in training.

## 6. Does full GPU fine-tuning help?

`runs/colab/finetune_lodo.json` (`scripts/finetune_lodo.py`, 5 epochs, AdamW, backbone learning
rate 2e-5). Same images, preprocessing and splits for all four variants. The best epoch and the
90%-sensitivity threshold come from a 10% validation split of the training sites.

| Held-out site (training size) | Frozen, 18-logit head (shipped) | Frozen, pooled head | Fine-tuned, pooled head | Fine-tuned, 18-logit head |
|---|---|---|---|---|
| Shenzhen (7,685 train, from Montgomery + TBX11K) | 0.741 (0.704–0.779) | 0.670 (0.629–0.714) | 0.791 (0.760–0.825) | **0.857 (0.830–0.884)** |
| Montgomery (8,157, from Shenzhen + TBX11K) | 0.915 (0.863–0.956) | 0.469 (0.366–0.556) | 0.887 (0.835–0.935) | 0.923 (0.877–0.963) |
| TBX11K (721, from Shenzhen + Montgomery) | **0.838 (0.822–0.854)** | 0.849 (0.835–0.863) | 0.733 (0.716–0.748) | 0.576 (0.555–0.595) |

- **With thousands of diverse films in training,** fine-tuning the whole network, with the TB
  output on the finding logits, clearly beat the frozen head on Shenzhen (0.857 vs 0.741;
  intervals don't overlap). It was no different on Montgomery (0.923 vs 0.915).
- **With 721 training films, fine-tuning failed:** 0.576 and 0.733 on TBX11K against 0.838 for
  the frozen head. This is the overfitting predicted before the run.
- **The frozen pooled head is unstable again** (0.469 on Montgomery).
- **Validation thresholds didn't transfer either.** The fine-tuned logit head reached sensitivity
  0.724 on Montgomery against a 0.90 target.

**Decision:** not adopted yet, for three reasons:

1. The gain is shown on one of two held-out sites.
2. Fine-tuning changes the backbone that also produces the 18 finding scores used for "other
   abnormalities" and the pneumothorax rule. That effect wasn't measured.
3. No untouched site is left to test an all-data fine-tuned model.

The way forward is a two-model setup (the original backbone for findings plus a fine-tuned TB
model, roughly twice the CPU time), validated on a fourth dataset or on local Pakistani films.

## 7. Is the image a chest X-ray?

**Held-out test on Shenzhen and Montgomery** (`runs/input_check.json`): the reference is built on
70% of each dataset (559 films). Thresholds: feature distance 3.24, autoencoder 0.037.

| Input | n | Feature check (default) | Autoencoder check (optional) | Either |
|---|---|---|---|---|
| Held-out real chest X-rays (rejected in error) | 241 | 0.4% | 0.0% | 0.4% |
| Inverted films (negative) | 81 | **100%** | 18.5% | 100% |
| Non-medical photos (scikit-image samples) | 23 | **100%** | 60.9% | 100% |
| Rotated 90° | 81 | 7.4% | 18.5% | 24.7% |
| Upside down | 81 | 11.1% | 8.6% | 18.5% |

**On TBX11K** the shipped reference sent 336 of 8,400 real films (4.0%) to NOT_ASSESSED: 82
healthy (2.2%), 223 sick (5.9%) and 31 TB (3.9%), from the counts in
`runs/colab/tbx11k_external.json`. That is safe, because those films are read before routine
ones, but it is extra work. A reference built from all three datasets
(`runs/colab/feature_ref_comparison.json`) only moves the problem. Because TBX11K is 91% of it,
it rejected 3.0% of real Shenzhen/Montgomery films (shipped reference: 0.5%). It caught
misoriented films slightly more often (upside down 11.9% vs 8.0%). The shipped reference stays.
A site can set `quality.feature_threshold` after `xraytarteeb evaluate` shows its not-assessed
rate.

- The **feature check** reuses the main forward pass, so it costs nothing extra. Per-feature
  spread is floored at its 25th percentile. Without the floor, a few always-zero features gave real
  films distances in the thousands, and 12% of real films were rejected.
- The **autoencoder check** costs about 0.4 s per image and misses most non-chest photos. Its
  errors are *lower* than real films for smooth, dark images. It is off by default.
- **Known gap:** wrongly oriented films mostly pass. DICOM from CR/DX units rarely has this
  problem. JPEG uploads can.

## 8. Speed

`scripts/benchmark.py` on a laptop CPU (Intel i7-8650U, 4 cores, torch using 4 threads, desktop
apps open). 40 Montgomery films, one at a time, including file loading:

| Mode | Median | 90th percentile |
|---|---|---|
| Scores and chest X-ray check | 216 ms | 256 ms |
| + Grad-CAM heatmap (opt-in, prioritised films only) | 223 ms | 238 ms |
| + optional autoencoder check | 700 ms | 754 ms |

That is about 16,000 films per hour on one ordinary CPU. The heatmap adds almost nothing because
autograd runs only through the small head on top of the feature map (`engine.py`).

## 9. Do the heatmaps point at the lesions?

NLM publishes radiologist consensus TB boxes for 55 Montgomery and 68 Shenzhen TB films, and
TBX11K has boxes from an independent team for 799 TB films (`runs/colab2/heatmap_boxes_tbx11k.json`).
`scripts/prepare_nlm_roi.py` converts them: they are drawn in a 1024 × 1024 squashed display
frame, which I checked by overlaying them on the films. `scripts/evaluate_heatmaps.py` then makes
the TB-score Grad-CAM for every such film (`runs/heatmaps/*.json`). It compares the heatmaps with
a **prior**: one fixed map, the average of all box masks, i.e. "where TB usually is". The prior is
computed on the same films, which slightly favours it.

| | Shenzhen (67 scored) | Montgomery (53 scored) | TBX11K (768 scored, untouched) |
|---|---|---|---|
| Peak inside a box (±15 px): Grad-CAM | 0.567 (0.433–0.687) | 0.170 (0.075–0.264) | 0.436 (0.398–0.473) |
| Peak inside a box (±15 px): prior | 0.582 | 0.245 | 0.712 |
| Paired difference, Grad-CAM − prior | −0.015 (−0.194 to 0.164) | −0.075 (−0.226 to 0.094) | **−0.276 (−0.318 to −0.230)** |
| Share of heatmap inside boxes: Grad-CAM | 0.117 (0.097–0.139) | 0.055 (0.041–0.071) | 0.155 (0.146–0.165) |
| Share of heatmap inside boxes: prior | 0.226 | 0.109 | 0.330 |
| Paired difference, Grad-CAM − prior | **−0.109 (−0.136 to −0.082)** | **−0.053 (−0.070 to −0.037)** | **−0.175 (−0.185 to −0.165)** |
| Box area, i.e. a random map's share | 0.059 | 0.026 | 0.092 |

The heatmaps beat a random map, about 2× the box area. But they did **not** beat the fixed prior,
and they put significantly *less* of their weight on the lesions than the prior did. The example
grids (`runs/heatmaps/examples_*`) show why: broad blobs, often over the heart, the mediastinum or
below the diaphragm. Shenzhen and Montgomery are in-sample for the TB head, although it never saw lesion locations.
TBX11K is not: its square 512-px films have no crop effect, and its boxes come from an independent
team. There the heatmaps did clearly *worse* than the prior on both measures. The centre crop is
not the cause on the NLM films either: only 0.4% of Montgomery box area lies outside it.

**Consequence:** the rule fixed before the TBX11K run is met (paired differences well below zero),
so **heatmaps are now opt-in**: `explain.enabled: false` by default, and the review screen hides the
attention pane unless they are enabled. `xraytarteeb triage --overlays DIR` turns them on for one
run. When shown, they are labelled as model attention that does not locate lesions.

## 10. What drives the TB score? Occlusion tests

The heatmaps (§9) can't say whether the *model* is wrong or only the *explanation* is.
`scripts/occlusion_tests.py` answers that by editing the images and re-scoring them
(`runs/occlusion/occlusion.json`, examples in `runs/occlusion/occlusion_examples.png`).
Every film is scored by a TB head fitted on the other four folds of unedited films. The backbone
never saw these sets. Lung masks come from TorchXRayVision's ChestX-Det segmenter, widened by 2%
of the image width and checked visually. The rules below were written before the run.

| Condition (AUC, TB vs normal) | Both sets | Shenzhen | Montgomery |
|---|---|---|---|
| Unedited films | 0.904 (0.882–0.924) | 0.897 (0.874–0.920) | 0.923 (0.864–0.969) |
| **Lungs filled grey** | 0.560 (0.519–0.601) | 0.599 (0.554–0.641) | 0.574 (0.482–0.670) |
| **Lungs only** | 0.829 (0.800–0.856) | 0.837 (0.806–0.867) | 0.833 (0.756–0.900) |

**Lesion test.** 96 TB films with radiologist boxes and room for a control; 27 boxes were
too large to fit elsewhere in the lungs. The boxes were inpainted, and the control inpainted
same-shaped patches at random places inside the lungs.

| | Original | Boxes inpainted | Random patches inpainted |
|---|---|---|---|
| Mean TB score | 0.858 | 0.804 | 0.870 |
| Share still at or above HIGH | 0.948 | 0.948 | 0.948 |

Score drop from removing the lesions: 0.054 (0.015–0.088); from random patches:
−0.012 (−0.030 to 0.005). Extra drop due to the lesions themselves: **0.066 (0.033–0.099)**
(Shenzhen 0.050 (0.015–0.085), Montgomery 0.082 (0.030–0.142)).

**On TBX11K** (`runs/colab2/occlusion_tbx11k.json`, all 8,400 films). Here the heads were fitted
out-of-fold on TBX11K itself, so they learned TB against healthy *and* sick films. They are not
the shipped head.

| Condition (AUC, TB vs all others) | TBX11K |
|---|---|
| Unedited films | 0.921 (0.910–0.932) |
| **Lungs filled grey** | **0.672 (0.654–0.689)** |
| **Lungs only** | 0.869 (0.854–0.881) |

Lesion test on TBX11K: 631 films (168 without room for a control). Mean TB score
0.763 → 0.672 with the boxes inpainted → 0.545 with random patches inpainted. Extra drop due to
the lesions: −0.127 (−0.145 to −0.109). Random patches lowered the score *more*.

**What this says:**

- **On Shenzhen and Montgomery, the score comes from the lungs.** With both lungs filled grey,
  TB and normal films become nearly indistinguishable (rule: shortcut if the lower bound stayed
  above 0.6; it didn't). A little signal remains in Shenzhen, which the lung outline (volume loss)
  or the hila could explain.
- **On TBX11K, heads trained there also use information outside the segmented lungs.** AUC
  stayed at 0.672 with the lungs grey, so the rule is met. Possible
  sources include the lung outline, hilar or mediastinal TB signs, dense consolidation the
  segmenter left outside the mask, and differences in how TBX11K's TB and non-TB films were
  acquired. This test cannot tell them apart, so "no shortcuts" cannot be claimed in general.
- **The TBX11K lesion test is inconclusive, not negative.** TBX11K boxes are large (9% of the
  image) and the films are 512 px, so inpainting leaves big bow-tie-shaped artifacts
  (`runs/colab2/occlusion_tbx11k/`). Heads trained against sick films read such opacities as
  other disease and lower the TB score. The random patches also land in different lung zones. The
  control is not neutral here.
- **The lesions matter, but they are not the whole story.** Removing the radiologists' boxes
  lowers the score significantly more than removing random lung patches. Yet every film that was
  at or above HIGH stayed there. The model also uses wider lung changes beyond the boxed lesions,
  consistent with it being a general lung-abnormality detector more than a TB-specific one.
- **Context outside the lungs helps a little.** "Lungs only" lost 0.06–0.09 AUC (rule: under 0.05
  would mean "lungs only"; not met). Part of that loss comes from the grey surround, which the
  network never saw in training.
- **So the heatmap failure in §9 is mainly a failure of the explanation method**, not proof that
  the model ignores TB. Grad-CAM on a 7×7 grid is too coarse and unfaithful to locate lesions.

Caveats: the inpainted patches look artificial. On the NLM films the matched control shares the
artifact; on TBX11K it doesn't work as a control. A better design, not yet run, would: score
external films with the shipped head; use a mirrored control (same zone, other lung); blur instead
of inpainting; and add a "background only" image (everything inside the body removed) to test
acquisition shortcuts directly.

## 11. Dataset-balanced three-site head (rule written before the run)

`runs/colab2/report_3site_balanced.json`, from `notebooks/colab_followup.ipynb`. `--balance-datasets`
gives every dataset and class equal weight. Rule: adopt as v1.2 only if its leave-one-dataset-out
AUC is within 0.01 of the current best at every site.

| | → Shenzhen | → Montgomery | → TBX11K |
|---|---|---|---|
| Bar (current best − 0.01) | 0.830 | 0.923 | 0.823 |
| **Balanced three-site** | 0.812 (0.781–0.843) | 0.919 (0.867–0.960) | 0.829 (0.812–0.845) |
| Unbalanced three-site (§5) | 0.752 | 0.911 | 0.826 |

Balancing helped compared with the unbalanced head, but it missed the bar on Shenzhen and
Montgomery. **Not adopted; v1.0 stays.** Training on one other site still transferred to these
two better than training on TBX11K plus that site.

## 12. A Pakistani TB dataset, and a sign-constrained head

The only sizeable public Pakistani set: Kiran & Jabeen, Mendeley Data 2026, CC BY 4.0
(`scripts/prepare_mendeley_pk.py`, `runs/pakistan/`). It has 2,494 TB and 514 normal films,
released as 256-px JPEGs, with 26 groups of exact duplicates (52 files).
No film matches Shenzhen or Montgomery (`scripts/find_cross_duplicates.py`; one candidate was
checked visually and is a different patient).

**Shortcut audit** (`scripts/audit_shortcuts.py`): cross-validated AUC for TB vs normal using
trivial image properties only, with no model.

| Dataset | Acquisition traits (stripes, tint, JPEG size, borders) | Brightness histogram | Both |
|---|---|---|---|
| Shenzhen | 0.849 | 0.854 | 0.870 |
| Montgomery | 0.726 | 0.616 | 0.706 |
| **Pakistan** | **0.975** | **0.995** | **1.000** |

In the Pakistani set, simple acquisition traits separate TB from normal almost perfectly. The
normals show grid-line artifacts, while the TB films look like digitized film. The two classes
came through different pipelines.

**Untouched external test of the shipped head:** 781 of 3,008 films were rejected
by the chest X-ray check: 739 TB (30%) and 42 normal
(8%). On the rest, the TB score was **inverted**: AUC 0.294 (0.270–0.316), and at the shipped
threshold specificity was 0.008. The general abnormality score gave AUC
0.880 (0.865–0.894). Given the audit, neither number is a clean measure of TB detection.

**Does training on it help?** Leave-one-dataset-out with the Pakistani set added
(`runs/pakistan/report_s_m_pk.json`):

| Held-out site | Trained without it (§1) | Trained with it |
|---|---|---|
| Shenzhen | 0.840 (Montgomery only) | **0.537** (Montgomery + Pakistan) |
| Montgomery | 0.933 (Shenzhen only) | **0.826** (Shenzhen + Pakistan) |

Pooled CV with it was 0.969, with 0.994 on the Pakistani films
themselves. That is the shortcut signature: near-perfect inside the dataset, worse everywhere
else. **Training on it damages generalization.** It should not be used for training unless the
two classes come from the same machines.

**Why the shipped TB score inverts.** On the Pakistani TB films, Fibrosis, Atelectasis and Enlarged
Cardiomediastinum score much higher than on its normals. Those are TB signs (scarring, volume loss,
hilar nodes), but the shipped head gives them *negative* weights (−0.92, −1.25, −0.84), an artifact
of fitting 18 correlated findings on two datasets. The more chronic and fibrotic the TB looks, the
lower the score. TBX11K hints at the same thing: sensitivity was 0.898 for latent/old TB against
0.942 for active TB (§4).

**Sign-constrained head** (`train-tb-head --nonnegative`: no finding may lower the TB score;
`runs/pakistan/report_nonneg.json`). It keeps three findings: Pneumothorax, Nodule, Pneumonia.

| | Shipped head | Sign-constrained |
|---|---|---|
| Montgomery → Shenzhen | 0.840 | 0.796 |
| Shenzhen → Montgomery | 0.933 | 0.923 |
| Pooled CV / specificity at 90% sensitivity | 0.904 / 0.746 | 0.880 / 0.616 |
| Pakistan (untouched, confounded) | 0.294 | 0.581 |

It no longer inverts, but it costs accuracy on Shenzhen and Montgomery. **Not adopted.** TBX11K,
with biologically confirmed active and latent TB, is the fair test (§13: it wasn't better overall).

## 13. Third Colab run: general mode, duplicates, Pakistani-set fine-tuning, constrained head

`runs/colab3/`, from `notebooks/colab_general_pk.ipynb`.

**General mode: any disease vs healthy on TBX11K** (3,800 healthy vs 4,600 TB or sick films). The
findings-based abnormality score separates diseased from healthy films at AUC
**0.822 (0.812–0.830)**. Priority shares in general mode:

| Group | Urgent | High | Not assessed | Abnormal | Routine |
|---|---|---|---|---|---|
| Healthy | 13.1% | 47.9% | 2.2% | 0.0% | 36.8% |
| Sick, not TB | 27.6% | 31.3% | 5.9% | 0.8% | 34.5% |
| TB, active | 73.2% | 16.7% | 4.6% | 0.0% | 5.6% |
| TB, latent/old | 59.7% | 28.8% | 1.4% | 0.0% | 10.1% |

TB-screening mode gave almost the same shares (for example, sick films 32.1% high and 0.0% abnormal).
**Both modes are dominated by the uncalibrated TB thresholds:** the TB score alone moves 61% of
healthy films up, and the general-mode tiers change little on top of that. This run therefore
cannot judge the tier mapping. That needs TB thresholds calibrated for the site first, which I
should have built into the check.

**Same film in two datasets?** The hash stage found 399 Shenzhen–TBX11K candidates
(167 with different labels), one Montgomery–Pakistan and one TBX11K–Pakistan. I verified the 40 saved
Shenzhen–TBX11K pairs on fine detail (edge correlation at 128 px, small shifts allowed): 0.14–0.57,
the same as different films (0.03–0.57), against 0.98–0.99 for true re-saved copies. **None is the
same film.** One Shenzhen film even "matched" two different TBX11K films. `scripts/find_cross_duplicates.py`
now runs this check on every candidate and reports confirmed duplicates. It confirmed all 18
planted copies in a test and rejected the Montgomery–Pakistan candidate (0.153). The full check
of all 399 needs TBX11K, so it runs in the next Colab session. Until then, the TBX11K results stand.

**Fine-tuning with the Pakistani set** (`finetune_lodo_pk.json`, fine-tuned 18-finding head):

| Held-out site | Frozen head, with Pakistan | Fine-tuned, with Pakistan | Fine-tuned, without Pakistan (§6) | Shipped recipe |
|---|---|---|---|---|
| Shenzhen | 0.784 (0.749–0.818) | 0.860 (0.833–0.889) | 0.857 | 0.840 (Montgomery only) |
| Montgomery | 0.893 (0.834–0.946) | 0.911 (0.865–0.954) | 0.923 | 0.933 (Shenzhen only) |
| TBX11K | 0.598 (0.580–0.616) | 0.666 (0.650–0.682) | 0.576 | **0.833** (untouched) |
| Pakistan | 0.310 (0.288–0.333) | 0.751 (0.729–0.772) | n/a | 0.294 |

Adding the Pakistani set did not help. With it, the frozen head fell from 0.838 to
0.598 on TBX11K. Fine-tuning still helps on Shenzhen only, and every
fine-tuned model is far below the shipped recipe on TBX11K. **No configuration beats the shipped
model consistently, so no fine-tuned weights were worth saving.** One side note: a network
fine-tuned on Shenzhen, Montgomery and TBX11K reached 0.751 on the Pakistani films
without inverting. It never trained on them, so it could not have learned their shortcut.

**Sign-constrained head vs shipped head on TBX11K** (`tbx11k_shipped.json`, `tbx11k_nonneg.json`):

| | Shipped | Sign-constrained |
|---|---|---|
| TB vs all others | 0.833 (0.817–0.849) | 0.808 (0.792–0.824) |
| TB vs healthy | 0.869 | **0.895** |
| TB vs sick but not TB | **0.796** | 0.718 |
| Sensitivity at HIGH, active TB | 0.942 | 0.950 |
| Sensitivity at HIGH, latent/old TB | 0.898 | **0.927** |
| Specificity at HIGH | 0.375 | 0.333 |

It is a trade-off. Because no finding can lower its score, other lung diseases raise it too. It
is better at TB vs healthy and catches more old TB, but worse at telling TB from other disease,
and its overall AUC is lower. **Not adopted for TB screening.** It might suit general mode, where
other diseases are flagged anyway, but that is untested.

## 14. What these results do not show

- **Performance on Pakistani patients and machines.** No local data was available. §4 shows
  specificity can fall sharply at a new site, so local evaluation and calibration are required,
  not optional.
- **Performance at realistic screening prevalence,** or in children or people with HIV.
- **Comparison with radiologists or with commercial CAD.**
- **Subgroup fairness** (age, sex). The public sets lack the metadata.
- **Whether any other explanation method localizes better.** Only Grad-CAM on the last DenseNet
  block was tested.
