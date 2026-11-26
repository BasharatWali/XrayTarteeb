# Is this a real problem?

Short answer: yes. The gap is not that AI for TB X-rays doesn't exist. The gap is that there's no
free, open, on-premise component that a public hospital can audit, calibrate to its own patients,
and plug into its existing PACS and hospital information systems.

Research date: November 2026. Figures are quoted from the sources at the end. Where sources
disagree, both are given.

## 1. TB burden and missed cases in Pakistan

- WHO's Global TB Report 2025 puts Pakistan at about **670,000 estimated TB cases in 2024**, about
  6.3% of the global burden [1].
- Pakistan accounts for **7.2% of the global gap** between estimated and notified cases. That puts
  it fourth worldwide, behind Indonesia, India and the Philippines. Five countries make up about 40%
  of the gap [2]. These are people with TB who were never diagnosed or reported.
- The report for 2023 put Pakistan's share of the gap near 8% [3].

## 2. Too few readers

- Estimates range from about **2 radiologists per million people** (a South Asian survey, the lowest
  in the region) [4] to roughly 2,000 registered radiologists nationally [5]. For a population near
  240 million, that is under 10 per million. The sources differ in date and method, but both point
  to a severe shortage.
- Pakistan is losing radiology faculty to overseas jobs [6].
- The result is that chest X-rays in public hospitals and screening camps wait in first-come,
  first-served queues, whatever they show.

## 3. CAD for TB is endorsed, but has to be calibrated locally

- WHO's 2021 consolidated TB screening guidelines (Module 2) make a conditional recommendation:
  computer-aided detection may be used in place of human readers to interpret digital chest X-rays
  for **screening and triage in people aged 15 and over** [7][8]. XrayTarteeb follows this scope:
  under-15s are flagged as out of scope, not scored.
- WHO publishes a CAD calibration tool because performance varies between settings even at the same
  threshold [8]. Studies set the threshold for **90% sensitivity** on local data and report the
  specificity that results. The WHO triage benchmark is at least 90% sensitivity and 70%
  specificity [9].

## 4. Existing products

- Commercial CAD tools (CAD4TB, qXR, Lunit INSIGHT CXR, InferRead) have been evaluated in Pakistan.
  They include a prospective study at Indus Hospital, Karachi, against culture [10], and a costing
  study for Pakistan's national scale-up [11].
- Costs in that study ranged from about **USD 0.19 to 2.78 per screen**. Two pricing models were
  compared: a perpetual licence (CAD4TB, InferRead) and per-scan licences (Lunit, qXR). Per-scan
  products matched the cost of a radiologist only at high volumes [11]. The two published summaries
  of these figures don't fully agree.
- These products are closed. Hospitals cannot inspect, retrain or extend them, and per-scan pricing
  limits use in low-volume district hospitals.

## 5. Models trained on public data do not transfer well

- A Shenzhen-trained network reached AUC 0.98 on Shenzhen data, but did not keep that performance on
  a different population [12].
- A 2026 multi-national external validation (preprint, not peer reviewed) found a Shenzhen-trained
  model produced a "false positive surge" on Montgomery (USA) images and a "sensitivity collapse" on
  an Indian cohort. It attributes this to differences in how images were acquired [13].
- **Design consequence:** XrayTarteeb ships a `calibrate` command and refuses to call its default
  thresholds "calibrated". `docs/results.md` measures the same effect on the public data.

## 6. Data protection and regulation in Pakistan

- Pakistan has no enacted comprehensive data protection law yet. Drafts of the Personal Data
  Protection Bill treat health data as sensitive and restrict cross-border transfer, with
  localisation for "critical" data [14][15].
- **Design consequence:** processing is entirely on-premise. There is no cloud inference and no
  telemetry, and weights are loaded from a local folder.
- Software with a diagnostic function is treated as a medical device under the DRAP Act 2012 and
  the Medical Devices Rules 2017, although the rules for software as a medical device are still
  incomplete [16][17]. XrayTarteeb is positioned as a triage and research tool. Any clinical
  deployment would need DRAP registration and local validation.

## 7. Choice of open model (checked against licence files, November 2026)

| Model | Licence of code / weights | Fits on-prem CPU? | Use here |
|---|---|---|---|
| TorchXRayVision DenseNet-121 (224 px) | Apache-2.0 code; weights trained on public sets with their own terms | Yes, about 0.1 s per image | **Default backbone** |
| TorchXRayVision ResNet-50 (512 px) | Same | Yes, slower | Compared in `docs/results.md` |
| EVA-X | Apache-2.0 | Heavier ViT | Candidate for a future backbone |
| Ark+ (Nature 2025) | ASU licence, **non-commercial only** | Heavier Swin | Not used: licence |
| RAD-DINO | Microsoft Research licence, research only | ViT-B | Not used: licence |
| MedSigLIP / CXR Foundation | Google HAI-DEF terms, gated | 400M-parameter encoder | Optional plug-in, not default |

The idea brief proposed TorchXRayVision. It remains the best default for this setting: permissive
code licence, small enough for a CPU server, and it already detects 18 general findings for the
"other abnormalities" part of triage. The `Backbone` interface keeps the door open for a stronger
foundation model once its licence and CPU cost fit.

## 8. Other public TB chest X-ray datasets (checked 20 November 2026)

| Dataset | Size | Labels | Access | Status here |
|---|---|---|---|---|
| Shenzhen, Montgomery (NLM) | 662, 138 | TB vs normal | public | used for training and LODO |
| TBX11K | 11,200 (8,400 labelled) | TB biologically confirmed; healthy; sick but not TB | CC BY 4.0 | untouched external test |
| **Pakistan, Mendeley Data** [23] | 2,494 TB, 514 normal; 256 px JPEG | TB vs normal; confirmation method not stated | CC BY 4.0 | **tested: confounded** (results §12) |
| TB Chest Radiography Database (Kaggle) [24][25] | 700 TB, 3,500 normal (public part) | TB from NIAID/Belarus/NLM; normals from RSNA/NLM | Kaggle | not used: classes come from different sources by construction, and it re-uses NLM films |
| NIAID TB Portals [25] | about 3,000 TB films | TB cases with clinical data; no normals | data-use agreement | would need your application, and controls from elsewhere |
| VinDr-CXR [26] | 18,000 films, about 479 TB-labelled [27] | 28 radiologist labels incl. TB (impression, not confirmed) | PhysioNet credentialed | best candidate to validate general mode per finding; needs your credentialing |
| DA, DB (India) [28] | 156, 150 | TB vs normal | availability unclear | not checked |

The Pakistani set is the only public one from Pakistan with enough films to matter, so it was
tested in detail (results §12). The audit and the leave-one-dataset-out run both show it can't be
used for training. Its TB and normal films can be told apart from acquisition traits alone, and
adding it to training made transfer to other sites worse.

## Sources

1. ProPakistani, "WHO names Pakistan among countries with most TB cases", 13 Nov 2025. https://propakistani.pk/2025/11/13/who-names-pakistan-among-countries-with-most-tb-cases/
2. WHO, Global Tuberculosis Report 2025, section 2.3. https://www.who.int/teams/global-programme-on-tuberculosis-and-lung-health/tb-reports/global-tuberculosis-report-2025/tb-diagnosis-and-treatment/2-3-tb-treatment-coverage-outcomes
3. Dawn editorial citing the 2024 report. https://www.dawn.com/news/amp/1899993
4. Bonik Barta, International Day of Radiology (South Asia survey). https://en.bonikbarta.com/bangladesh/qTq8vMpfWY8bukFc
5. Express Tribune, radiologists and scanners in Karachi. https://tribune.com.pk/story/1554360/karachis-20m-population-access-four-pet-scanners
6. AuntMinnie, "Pakistan losing radiologists to lucrative overseas offers". https://www.auntminnie.com/clinical-news/article/15607625/pakistan-losing-radiologists-to-lucrative-overseas-offers
7. WHO TB Knowledge Sharing Platform, Module 2 executive summary. https://tbksp.who.int/en/node/1281
8. AuntMinnie, "WHO recommends CAD with chest x-rays to fight tuberculosis", 2021. https://www.auntminnie.com/clinical-news/article/15628060/who-recommends-cad-with-chest-x-rays-to-fight-tuberculosis
9. CRP and CAD as TB triage tests, Lesotho and South Africa. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11581699/
10. qXR and CAD4TB as triage tests, Indus Hospital Karachi (prospective, culture reference). https://qure.ai/evidence/chest-x-ray-analysis-with-deep-learning-based-software-as-a-triage-test-for-pulmonary-tuberculosis-a-prospective-study-of-diagnostic-accuracy-for-culture-confirmed-disease
11. Costing of AI CAD for national TB screening in Pakistan, PLoS ONE 2022. https://doaj.org/article/38ebbe98cd2a4582a70bade8806d4f19 and https://qure.ai/evidence/cost-effective-ai-cad-for-national-tb-chest-x-ray-screening-in-south-asia
12. Dataset distribution shift limits generalisability, Heliyon 2020. https://doaj.org/article/1ef3923058f14c1ba6118c8b8a5b8f92
13. Geographic domain shift in deep-learning TB screening, medRxiv 2026 (preprint). https://www.medrxiv.org/content/10.64898/2026.01.17.26344327.full.pdf
14. DLA Piper, Data protection in Pakistan. https://www.dlapiperdataprotection.com/index.html?t=law&c=PK
15. ITIF, Pakistan's cross-border data transfer regulation, 2025. https://itif.org/publications/2025/05/16/pakistan-cross-border-data-transfer-regulation/
16. IBA, Legal and regulatory dynamics in Pakistan's digital health industry. https://www.ibanet.org/legal-and-regulatory-dynamrics-in-Pakistans-digital-health-industry
17. Courting the Law, Pakistan's legal prescription for digital health. https://courtingthelaw.com/?p=477456
18. TorchXRayVision licence. https://github.com/mlmed/torchxrayvision/blob/master/LICENSE
19. Ark+ licence (non-commercial). https://github.com/jlianglab/Ark
20. RAD-DINO model card. https://huggingface.co/microsoft/rad-dino
21. MedSigLIP model card (HAI-DEF terms). https://developers.google.com/health-ai-developer-foundations/medsiglip/model-card
22. TBX11K (CC BY 4.0). https://mmcheng.net/tb/
23. Kiran S., Jabeen I. Dataset of Tuberculosis Chest X-rays Images. Mendeley Data, V3, 2026. https://data.mendeley.com/datasets/8j2g3csprk
24. Tuberculosis (TB) Chest X-ray Database, Kaggle. https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset
25. Rahman T. et al. Reliable Tuberculosis Detection using Chest X-ray with Deep Learning, Segmentation and Visualization. IEEE Access 2020. https://arxiv.org/pdf/2007.14895
26. VinDr-CXR on PhysioNet (credentialed access). https://www.physionet.org/content/vindr-cxr/
27. Advances in deep learning for TB screening using chest X-rays: review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9568934/
28. List of TB and pneumonia datasets. https://github.com/vbookshelf/List-of-TB-and-Pneumonia-Datasets
