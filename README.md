# Semantic Video Retrieval (Checkpoint 2 — Small Objects & Details)

Natural-language search over silent video archives using a two-step, disk-persisted vision–language embedding pipeline (`index` once, `search` separately in a new process).

> Original MP4 clips and dataset archives are kept outside this repository. Dataset attribution (MEVA, Kitware Inc. & IARPA, CC BY 4.0) is retained with the local clips per `CREDIT.txt`. Stage 1 baseline commit remains preserved at `0779fa7374a4ec44ea21bef406129b807daca782`.

## Setup

Tested on Python **3.12.0** (CPU, 4 cores):

```bash
pip install -r requirements.txt
```

First run downloads the configured Hugging Face weights into the local cache (`google/siglip-base-patch16-224` ~813 MB `safetensors`, or `openai/clip-vit-base-patch32` ~605 MB for the Stage 1 config); subsequent runs work offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

## Usage (Required Interface — Unchanged)

Run both commands from the repository root with any unseen videos folder and queries JSON:

```bash
python main.py index --videos path/to/videos --out index
python main.py search --index index --queries path/to/queries.json --out answers.json
```

Stage 2 defaults to `--model google/siglip-base-patch16-224 --tiling tiles_3x2 --dtype float16 --global-weight 0.5 --fps 1.0`.  
Reproduce the frozen Stage 1 baseline config via:

```bash
python main.py index --videos path/to/videos --out index_s1 \
  --model openai/clip-vit-base-patch32 --tiling none --dtype float32 --center-crop --global-weight 1.0
```

`main.py search` reads `model_id` and `default_global_weight` directly from `index/metadata.json`, so both Stage 1 and Stage 2 indexes work through the same `search` command.

### Output Format & Score Meaning

`answers.json` contains exactly one object per input query:

```json
[{"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 15.0, "score": 0.138394}]
```

- **`score`**: Multi-view fused cosine similarity in `[-1, 1]`: `global_weight * cos(query, full_frame) + (1 - global_weight) * max_tile cos(query, tile)`. Falls back to single-view cosine similarity when `--tiling none`. Note that SigLIP and CLIP cosine scores lie on different scales (do not compare raw numbers across backbones; compare ranking, margins, and visual hits).

---

## Stage 2 Investigation: Why the Frozen Baseline Missed

Before modifying code, we ran the frozen Stage 1 baseline (`0779fa7`, `openai/clip-vit-base-patch32`, `1.0 fps`, `CenterCrop`) on **`V1–V4`** and **`Q01–Q13`** (`outputs/stage2_baseline_*.json`, `outputs/stage2_baseline_contact_sheet.png`).

### Key Root-Cause Findings
1. **Default `CLIPProcessor` `CenterCrop` deletes 43.75% of every 16:9 CCTV frame:** Resizing `1920×1080` to shortest edge `224` yields `398×224`; center-cropping keeps only `[420:1500]` horizontally. Visually overlaying that box on the footage showed:
   - **`V2 @ 55s` (`Q07` small red fire hydrant):** the hydrant sits at `x ≈ 125 px` — **100% deleted** before CLIP saw it. Stage 1's `V2` hit only matched *"grass at edge of parking lot"*.
   - **`V3 @ 44s` (`Q08` silver drink dispensers & `Q12` reaching toward drinks):** the red bleachers and left edge of the drink table were sliced off at `x = 420 px`.
2. **Low patch resolution (`7×7` = `49` tokens) & blank CCTV background:** In `V3` (`1920×1080`) the dispensers occupy only a small sliver on the left edge; in `V4` (`1920×1072`) blank ceiling/walls fill ~65% of the frame. `Q08` missed to the wrong video (`V4 @ 12s`), `Q11` missed to `V1 @ 4s`, and `Q12` landed on an empty drink table (`V3 @ 8s`).

### Prediction Before Building
Replacing `CenterCrop` global encoding with **aspect-preserving overlapping `3×2` square tiling** (7 views/frame, 100% pixel coverage at ~3× linear zoom) and upgrading from `ViT-B/32` (`7×7` patches) to **`google/siglip-base-patch16-224`** (`14×14 = 196` patches, native no-crop resize, sigmoid contrastive loss) should recover **`Q07`** on the real hydrant tile, flip **`Q08`** from `V4 → V3`, move **`Q12`** onto the person approaching/reaching at the drink table, and keep `Q01–Q04` intact via `0.5/0.5` global+tile fusion — at the cost of ~5–10× CPU indexing time and a larger index (mitigated 50% with `float16` storage).

---

## Stage 2 Ablation & Cost Comparison (`V1–V4`, `Q01–Q13`, same 4-core CPU)

| Config | Model (HF SHA) | Views/Frame | Storage | Index Size | Index Time | Search Warm Median (p95) | Visually Right |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Frozen** | `CLIP ViT-B/32` (`3d74acf9`) `CC` | `1` (240) | `float32` | `519 KB` | `57.09 s` | `66.31 ms` (n/a) | `7/13` genuine (`8/13` incl. `Q07`*) |
| **Stage 2a** | `CLIP ViT-B/32` NoCrop + `3×2` (`w=0.5`) | `7` (1,680) | `float16` | `2.28 MB` | `184.23 s` | n/a (ablation) | Fixed `Q08`, **regressed `Q01`/`Q04`** |
| **Stage 2b** | `SigLIP-B/16-224` (`7fd15f06`) global | `1` (240) | `float16` | `450 KB` | `86.75 s` | `108.00 ms` (`121.90 ms`) | Fixed `Q08`, **regressed `Q06` (`V2`)** |
| **Stage 2c (Final)** | `SigLIP-B/16-224` + `3×2` (`w=0.5`) | `7` (1,680) | `float16` | **`3.14 MB`** | **`537.93 s`** | **`119.05 ms`** (`137.07 ms`) | **`10/13` full + `1` partial (`Q12`)** |

*\*On `Q07`, Stage 1 `CenterCrop` never saw the hydrant; it returned `V2` on parking-lot/grass context alone. Stage 2c's winning tile `r0c0` directly frames the hydrant.*  
*Score+fuse cost over 1,680 views (batch 13): **`10.62 ms`** median (`0.82 ms/query`). Both `CLIP` (`max_abs_diff = 2.38e-07`) and `SigLIP` (`1.79e-07`) passed batch-vs-single invariance checks.*

### Key Takeaways on Regressions & Negative Results
- **Why Stage 2a (`CLIP B/32` squished global) regressed `Q01` & `Q04`:** Squashing `16:9` → `1:1` dropped `Q01 @ V1 47s` global cosine from `0.289 → 0.231`, letting `V3` gym bleachers beat `V1` benches. Pure `max_tile` (`w=0.0`) also regressed `Q08` back to `V4` in **both** CLIP and SigLIP (`outputs/stage2_*ablation.json`), proving global context is essential for compound queries like *"drinks near gym bleachers"*.
- **Why Stage 2c (`SigLIP-B/16-224` + `tiles_3x2`, `w=0.5`) won:** Zero regressions on `Q01–Q04`, `Q06`, `Q09`, or `Q10`; fixed `Q08` (`V4 → V3`, `r0c0`), `Q07` (real hydrant in `r0c0`), `Q05` (`V2 @ 19s → 50s`, though chronology is still not verified — Stage 4), and moved `Q12` from empty `8s` to the person approaching drinks at `40s` (`r1c0`; actual reaching contact peaks at `43–46s`).
- **Remaining honest misses:**
  - **`Q11`** (*black jacket, green shoes, high bun bending over bag*): Returns `V1 @ 11s` (`r0c2`). Visual inspection of `V1 @ 11s r0c2` shows green wall art above black-jacketed people and bags — a classic **multi-person attribute-binding false positive** where separate attributes in `V1` out-score the single bending woman in `V4 @ 30s` (whose green shoes and bun are small/partially occluded).
  - **`Q13`** (*blue shirt getting up from chair*): Returns `V4 @ 0s` (still seated; she actually rises at `~10s`). Static single-frame embeddings cannot reliably distinguish *"seated"*, *"getting up"*, and *"standing"*; left for Stage 4 temporal modeling.
  - **`Q05`** (*pedestrian after bus and bicycle are gone*): SigLIP happened to pick `V2 @ 50s` visually, but still performs no temporal-order check (Stage 4).

---

## Before vs. After Visual Evidence

Focus comparison (`Q05, Q06, Q07, Q08, Q11, Q12, Q13` — green box shows the winning Stage 2 tile):

![Stage 2 Focus Comparison](outputs/stage2_focus_comparison.png)

Full 13-query comparison: [outputs/stage2_comparison_sheet.png](outputs/stage2_comparison_sheet.png)

### Saved Result Files
- **Frozen Stage 1 baseline (V1–V4, Q01–Q13):** [stage2_baseline_answers.json](outputs/stage2_baseline_answers.json) · [stage2_baseline_diagnostics.json](outputs/stage2_baseline_diagnostics.json) · [stage2_baseline_metrics.json](outputs/stage2_baseline_metrics.json) · [stage2_baseline_contact_sheet.png](outputs/stage2_baseline_contact_sheet.png)
- **Stage 2 final (`SigLIP-B/16-224` + `tiles_3x2`, FP16):** [stage2_answers.json](outputs/stage2_answers.json) · [stage2_diagnostics.json](outputs/stage2_diagnostics.json) · [stage2_siglip_tiled_metrics.json](outputs/stage2_siglip_tiled_metrics.json)
- **Ablations:** [stage2_ablation.json](outputs/stage2_ablation.json) · [stage2_siglip_ablation.json](outputs/stage2_siglip_ablation.json) · [stage2_siglip_metrics.json](outputs/stage2_siglip_metrics.json)
- **Stage 1 archive (V1–V2, Q01–Q05):** [answers.json](outputs/answers.json) · [contact_sheet.png](outputs/contact_sheet.png) · [q05_ablation.json](outputs/q05_ablation.json)

## Verification

```bash
python -m unittest discover -s tests -v
```

`8/8` tests pass, including [tests/test_stage2.py](tests/test_stage2.py):
- `test_center_crop_misses_edges_but_tiling_covers_100pct` — reproduces the exact `43.75%` width drop of default `CenterCrop` (`x=125` hydrant dropped) and asserts `tiles_3x2` covers 100% of pixels across `1920×1080`, `1920×1072` (`V4`), portrait, square, and wide frames.
- `test_multiview_fusion_rescues_small_object_miss` — reproduces a `Q08`-style case where global-only picks `V4`, while `0.5/0.5` global+tile fusion recovers `V3` and records winning tile `r0c0`.
- `test_fp16_storage_halves_size_with_tiny_cosine_error` — confirms >40% disk savings and `<1e-3` cosine error.

See [CHANGELOG.md](CHANGELOG.md) and [AGENT_LOG.md](AGENT_LOG.md).
