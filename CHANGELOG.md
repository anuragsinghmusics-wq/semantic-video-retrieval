# Changelog

## Checkpoint 4 (Stage 4 — Temporal Reasoning & Repeated-Search Optimization)
- Ran frozen Stage 3 (`e70d84a`) on `V1–V4` / `Q01–Q24` before modifying code (`outputs/stage4_baseline_*`), revealing `Q23`'s temporal-order failure (`V4 @ 15.0s`, 12 s *before* bending down at `27–35s`).
- Added `src/temporal.py`: generalizable English clause parser (`after`, `after_gone`, `before`, deictic `"there"` → destination NP resolution), archive-level z-scored anchor curves over pre-indexed embeddings, strict per-video ordering (`min_gap_s=1.0`), logical `min` across multiple anchors, and clipped satisfaction (`[-2.5, 1.5]`, `alpha=0.20`). Non-temporal queries (`20/24`) pass through untouched.
- Fixed `Q23` (`V4 @ 15.0s → 44.0s`, `anchor@35s`), sharpened `Q22` (`V2 @ 18.0s → 20.0s`, `anchor@34s`), verified `Q05` (`V2 @ 50.0s`, `after_gone`), answered `Q21` (`V2 @ 51.0s`) and `Q24` (`V3 @ 46.0s`, `anchor@42s`), with zero regressions on `Q01–Q20` (`20 FOUND`, `4 NOT_FOUND`).
- Profiled `SmolVLM-256M-Instruct` (`vision_model` = `86.6%` of latency). Rejected dynamic INT8 quantization (`Q14/Q16/Q20` decision flips) and implemented `VisionFeatureCache` in `src/verifier.py` (frame-keyed FP16 projected visual tokens `[1, 64, 576]`, `73.7 KB`/frame, zero query-text/answer caching).
- Added `scripts/benchmark_stage4.py`, `scripts/make_stage4_sheet.py`, `tests/test_stage4.py` (`20/20` unit tests passing), and `REPORT.md` (≤2 pages). Controlled repeated-search benchmark (`1` warm-up + `3` timed passes, `n=72`/arm): warm end-to-end **`2,262.68 ms → 389.41 ms` median (`5.81×`)**, p95 **`2,444.64 ms → 518.66 ms` (`4.71×`)**, `max_abs_logodds_diff=0.00141`, **`0/24` flips**.

## Checkpoint 3 (Stage 3 — Negative Queries & Two-Phase Verification)
- Added `src/verifier.py` (`SmolVLM-256M-Instruct` single-pass Yes/No log-odds, `640×360` Q75 previews, `tau*=-3.95` calibrated on `CALIB (8)`): `15/16` TP (`93.8%`), `3/4` TN (`75%`), `BA 0.844` on `Q01–Q20`, `4/6` on synthetic negatives.

## Checkpoint 2.1 (CPU Profiling, Adaptive Tile Reuse & ONNX Benchmark)
- Added `AdaptiveTileCache` + `schema_version=3` deduplication + compact metadata (`3.14 MB → 1.73 MB`, `537.93 s → 322.32 s`, `13/13` same video); benchmarked ONNX FP32 vs per-channel INT8 vs rejected per-tensor INT8.

## Checkpoint 2 (Stage 2 — Small Objects, Details & Backbone Upgrade)
- Upgraded to `google/siglip-base-patch16-224` + overlapping `3×2` tiles (`w=0.5`) + FP16 storage (`7/13` genuine → `10/13` full + `1` partial).

## Checkpoint 1 (Stage 1 — Baseline)
- Disk-persisted `openai/clip-vit-base-patch32` baseline (`1.0 fps` sequential `grab`/`retrieve`), `transformers` 4.x/5.x compatibility, `Q05` prompt ablation, and contact-sheet fix.
