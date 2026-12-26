# Agent Verification Log

## Stage 2.1 — Optimization Pass

1. **Instruction**: Profile the `SigLIP-B/16-224` pipeline on the local CPU (`i3-1115G4`, 2 physical / 4 logical cores, `8.27 GB` RAM) and evaluate ONNX Runtime FP32 vs dynamic INT8 without downgrading accuracy.
   - **Check run**: Ran component profiling + thread sweep (`1, 2, 4`), then exported text and vision towers separately and measured cosine similarity vs PyTorch FP32, batch-vs-single drift, and Top-1 agreement (`outputs/onnx_text_bench.json`, `outputs/onnx_text_pc_bench.json`, `outputs/onnx_vision_bench.json`).
   - **Decision made**: Rejected per-tensor INT8 text quantization after it dropped `min_cos` to `0.9138`, regressed `Q05` (`50s → 35s`), and slowed down **2.1×** at `t=4` (`55.58 ms → 118.07 ms`) due to hyperthread oversubscription. Kept `ONNX FP32 @ t=2` (`96.76 ms`, `cos = 1.000000`, `0.0` drift) as the zero-drift ONNX option, documented per-channel INT8 (`55.95 ms`, `13/13` same video, `batch=1` caveat), and skipped `vision_fp32.onnx` since it merely matched PyTorch oneDNN (`290.5` vs `277.9 ms/img`).

2. **Instruction**: Cut index size and indexing time via adaptive tile reuse while preserving static objects (`Q06`, `Q07`, `Q08`) and small moving subjects.
   - **Check run**: Swept `(mean_thresh, block_thresh)` over `V1–V4`, simulated deduplication on real `index_siglip_tiled` embeddings (`reused_cos_mean = 0.9933`), then ran full end-to-end `main.py index` + separate-process `main.py search` with `AdaptiveTileCache(1.5, 6.0)` and compact JSON.
   - **Decision made**: Adopted `AdaptiveTileCache(1.5, 6.0)` + `schema_version=3` `emb_row` deduplication + compact metadata JSON (`3.14 MB → 1.73 MB`, `537.93 s → 322.32 s`, `13/13` same video, `12/13` exact timestamp with `Q09` shifting `45s → 44s`). Added `tests/test_optimization.py` confirming static reuse, small-motion re-encoding, and invalid `emb_row` rejection.

## Stage 2 — Checkpoint 2

1. **Instruction**: Diagnose why frozen Stage 1 (`CLIP ViT-B/32`, `1.0 fps`) missed `Q08` (`V4` instead of `V3`) and `Q12` (`V3 @ 8s` empty table).
   - **Check run**: Printed `CLIPProcessor().image_processor` config (`do_center_crop=True`, `shortest_edge=224`) and overlaid the kept square crop onto `V1/V2/V3` `1920×1080` frames.
   - **Decision made**: Confirmed `CenterCrop` drops 43.75% of widescreen width (`x < 420 px` and `x >= 1500 px`), hiding `V2`'s fire hydrant (`Q07`) completely and slicing `V3`'s red bleachers/drink table. Built `src/tiling.py` (`tiles_3x2`) and added `test_center_crop_misses_edges_but_tiling_covers_100pct`.

2. **Instruction**: Upgrade encoder wrapper to support `google/siglip-base-patch16-224` cleanly and avoid silent tokenization/batching bugs.
   - **Check run**: Inspected `SiglipModel.get_image_features` and `get_text_features` docstrings/source in `transformers 5.3.0`, then ran batch-vs-single invariance tests across all 13 queries.
   - **Decision made**: Caught SigLIP's mandatory `padding="max_length"` (64 tokens) and wired it automatically via `model_type`. Verified zero batching drift on both CLIP (`max_abs_diff = 2.38e-07`, `min_cos = 0.99999982`) and SigLIP (`max_abs_diff = 1.79e-07`, `min_cos = 0.99999988`).

3. **Instruction**: Verify Stage 2 visually rather than trusting raw cosine scores or single ablations.
   - **Check run**: Compared Stage 2a (`CLIP B/32` NoCrop + `3×2`), Stage 2b (`SigLIP` global), and Stage 2c (`SigLIP` + `3×2`, `w=0.5`), inspected `V1 @ 11s r0c2` and `V4 @ 30s r1c1` side by side, and visually checked `outputs/stage2_focus_comparison.png`.
   - **Decision made**: Rejected Stage 2a (regressed `Q01`/`Q04`) and pure `max_tile` (`w=0.0` regressed `Q08` to `V4`). Adopted Stage 2c (`w=0.5`, `float16`) and explicitly documented `Q11` and `Q13` as honest remaining misses.

## Stage 1 — Checkpoint 1

1. **Instruction**: Build a `transformers`-based CLIP encoder wrapper on `transformers 5.3.0`.
   - **Check run**: Inspected `CLIPModel.get_image_features`/`get_text_features` source via `inspect.getsource`.
   - **Decision made**: Added `unwrap_feature_tensor()` for `BaseModelOutputWithPooling.pooler_output` (4.x/5.x compatibility).

2. **Instruction**: Generate a contact sheet for `Q01–Q05` and inspect weak/surprising results with a testable explanation.
   - **Check run**: Visually inspected `outputs/contact_sheet.png` and ran prompt ablation over saved `V2` index (`outputs/q05_ablation.json`).
   - **Decision made**: Fixed row-2 subplot title overlap in `scripts/make_contact_sheet.py` and confirmed `Q05` failed due to bag-of-nouns bias (`r = +0.6461 → −0.4896` when dropping the temporal clause).
