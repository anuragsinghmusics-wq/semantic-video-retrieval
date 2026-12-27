# Changelog

## Stage 4

Added same-video order constraints, preview-based motion scoring and repeated-search benchmarking. See REPORT.md.

## Checkpoint 3 (Stage 3 — Negative Queries & Two-Phase Verification)
- Ran frozen Stage 2.1 baseline (`8a9d5f7`) on `V1–V4` and all 20 queries (`Q01–Q20`) before editing code (`outputs/stage3_baseline_*`).
- Verified visually in footage that `Q15` (sign on left black pole in `V1`), `Q17` (light handbag beside seated person in `V1`), and `Q19` (customer in dark sunglasses exchanging across snack table at `V4@51s`) are genuine `FOUND` queries, while `Q14`, `Q16`, `Q18`, and `Q20` are absent/near-match `NOT_FOUND` negatives.
- Benchmarked raw SigLIP cosine thresholding (fails: `6/16` TP, `4/4` TN), 3-rule decomposed SigLIP verifier (`12/16` TP, `4/4` TN, `2/6` synthetic unseen negatives), strict-prompt `SmolVLM-256M` (over-skeptical negative result), and neutral-prompt `SmolVLM-256M` single-pass Yes/No log-odds verifier (`src/verifier.py`).
- Updated `main.py` to save compact `640×360` Q75 JPEG previews inside `index/previews/` (`~9.2 MB`), free Phase-1 SigLIP before loading Phase-2 `SmolVLM-256M`, output strict `{"id","status":"NOT_FOUND"}` items, and fall back cleanly to `--verifier none` on legacy indexes without `previews/`.
- Calibrated threshold strictly on `CALIB (8)` (`Q01,Q02,Q04,Q06,Q08,Q09,Q14,Q16`): optimal band `[-4.30, -3.60]`, midpoint `tau* = -3.95`. Achieved **TP `15/16` (`93.8%`), TN `3/4` (`75%`), Balanced Accuracy `0.844`** on all 20 portal queries (`4/6` on synthetic unseen negatives), keeping `Q18` (`-3.170`) honestly un-tuned.
- Added `scripts/evaluate_stage3.py`, `scripts/make_stage3_sheet.py`, and 4 unit tests in `tests/test_stage3.py` (`14/14` passing).

## Checkpoint 2.1 (CPU Profiling, Adaptive Tile Reuse & ONNX Benchmark)
- Profiled `i3-1115G4`, added `AdaptiveTileCache` + `schema_version=3` `emb_row` deduplication + compact metadata (`3.14 MB → 1.73 MB`, `537.93 s → 322.32 s`, `13/13` same video / `12/13` exact), benchmarked ONNX FP32 (`96.76 ms`) vs per-channel INT8 (`55.95 ms`) vs rejected per-tensor INT8.

## Checkpoint 2 (Stage 2 — Small Objects, Details & Backbone Upgrade)
- Diagnosed `CLIPProcessor` `CenterCrop` dropping 43.75% of 16:9 width; upgraded to `google/siglip-base-patch16-224` + overlapping `3×2` tiles (`w=0.5`) + FP16 storage (`7/13` genuine → `10/13` full + `1` partial).

## Checkpoint 1 (Stage 1 — Baseline)
- Disk-persisted `openai/clip-vit-base-patch32` baseline (`1.0 fps` sequential `grab`/`retrieve`), `transformers` 4.x/5.x compatibility, `Q05` prompt ablation, and contact-sheet fix.

