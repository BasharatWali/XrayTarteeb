---
title: XrayTarteeb
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
pinned: false
license: apache-2.0
short_description: Chest X-ray triage worklist for TB and other abnormalities
---

# XrayTarteeb demo

Upload chest X-rays (DICOM, PNG or JPG). Each one gets a TB score and an abnormality score,
and the batch is sorted into a reading worklist with the most urgent films first.

**This public demo is for evaluation only. Do not upload real patient images.** Hospitals should run
the open-source package on their own server, where no image leaves the building.

- Triage aid only. It reorders the queue and never makes a diagnosis.
- Runs on ZeroGPU. Each batch borrows a GPU for a few seconds, which counts toward your daily
  free GPU time on Hugging Face (more if you are logged in). Batches are capped at 50 images.
- Sample images come from the public NLM Montgomery County and Shenzhen chest X-ray sets
  (Jaeger et al., Quant Imaging Med Surg 2014).
- Model: TorchXRayVision DenseNet-121 with a linear TB head.
- Code, model card and full results: [github.com/BasharatWali/XrayTarteeb](https://github.com/BasharatWali/XrayTarteeb).
