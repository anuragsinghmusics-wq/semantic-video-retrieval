# Changelog

## Checkpoint 2 (Stage 2 — Small Objects, Details & Backbone Upgrade)
- Ran frozen Stage 1 baseline (`0779fa7`) on `V1–V4` and `Q01–Q13` before editing code (`outputs/stage2_baseline_*`).
- Discovered via frame overlay that `CLIPProcessor`'s default `CenterCrop` deletes **43.75%** of `1920×1080` width (`x < 420` and `x >= 1500`), completely dropping `V2`'s fire hydrant (`Q07`) and slicing `V3`'s red bleachers/drink table (`Q08`, `Q12`).
- Added `src/tiling.py` (aspect-preserving overlapping `tiles_3x2`/`tiles_2x2` grids covering 100% of any frame aspect ratio) and updated `src/retrieval.py` for fused `global_weight * global + (1 - global_weight) * max_tile` scoring with winning-tile diagnostics.
- Added `float16` embedding persistence (`src/index_store.py`, ~50% smaller than `float32`) while keeping `schema_version` v1 backward compatibility.
- Upgraded `src/encoder.py` to `AutoModel`/`AutoProcessor` supporting both CLIP and SigLIP (enforcing SigLIP's required `padding="max_length"` and recording `logit_scale`/`logit_bias` for Stage 3).
- Added P95 latency reporting in `main.py` and batch-vs-single text-encoding invariance checks (`scripts/run_stage2_ablation.py`).
- Evaluated Stage 2a (`CLIP B/32` NoCrop + `3×2`), Stage 2b (`SigLIP-B/16-224` global), and Stage 2c (`SigLIP-B/16-224` + `3×2`, `w=0.5`, final default); generated side-by-side comparison sheets (`outputs/stage2_focus_comparison.png`, `outputs/stage2_comparison_sheet.png`).
- Added 3 automated Stage 2 failure/regression tests in `tests/test_stage2.py` (`8/8` tests passing).

## Checkpoint 1 (Stage 1 — Baseline)
- Added disk-persisted semantic video retrieval pipeline (`main.py` with `index` and `search` subcommands) using `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
- Implemented single-pass uniform `1.0 fps` frame sampling (`cv2.VideoCapture` `grab`/`retrieve`) with MP4 timestamp preservation (`max_pos_msec_drift_s = 0.0000 s` on `V1`/`V2`).
- Added `transformers` 4.x/5.x feature-output compatibility helper (`unwrap_feature_tensor`) after verifying `transformers 5.3.0` returns `BaseModelOutputWithPooling`.
- Generated Stage 1 outputs (`outputs/answers.json`, `outputs/diagnostics.json`, `outputs/metrics.json`, `outputs/contact_sheet.png`, `outputs/q05_ablation.json`).
- Fixed subplot title overlap discovered during visual inspection of `outputs/contact_sheet.png`.
- Added 5 unit tests covering validation, cosine ranking, index persistence/error checks, feature unwrapping, and timestamp fallback.
