# Run outputs

Every number in `docs/results.md`, the README and the model card comes from a file here.

| Folder | Produced by | Where |
|---|---|---|
| `runs/*.json` | `xraytarteeb train-tb-head`, `scripts/evaluate_input_check.py`, `scripts/benchmark.py` | laptop CPU, 14 Nov 2026 |
| `runs/colab/` | `notebooks/colab_training.ipynb` (TBX11K external test, three-site head, fine-tuning) | Colab T4, 14 Nov 2026 |
| `runs/colab2/` | `notebooks/colab_followup.ipynb` (balanced head, TBX11K heatmaps and occlusion) | Colab T4, 20 Nov 2026 |
| `runs/colab3/` | `notebooks/colab_general_pk.ipynb` (general mode, duplicates, Pakistani-set fine-tuning, constrained head) | Colab T4, 20 Nov 2026 |
| `runs/heatmaps/` | `scripts/evaluate_heatmaps.py` on NLM consensus boxes | laptop CPU, 19 Nov 2026 |
| `runs/occlusion/` | `scripts/occlusion_tests.py` | laptop CPU, 20 Nov 2026 |
| `runs/pakistan/` | `scripts/audit_shortcuts.py`, `xraytarteeb evaluate`, `train-tb-head`, `scripts/find_cross_duplicates.py` | laptop CPU, 20 Nov 2026 |

Images in these folders are resized films from the NLM Shenzhen and Montgomery sets, TBX11K
(CC BY 4.0) and the Pakistani Mendeley set (CC BY 4.0), with heatmaps, masks or boxes drawn on
them. See NOTICE. Cached feature files and logs are not published.
