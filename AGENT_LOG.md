# Agent Verification Log

## Stage 4 — Checkpoint 4

1. **Instruction**: Visually inspect `Q21–Q24` and run the frozen Stage 3 baseline (`e70d84a`) before changing any code.
   - **Check run**: Built `640×360` overview and zoomed crop sheets of `V2`, `V3`, and `V4`; executed `main.py search` on `all_public.json` (`Q01–Q24`).
   - **Decision made**: Confirmed `Q23` baseline failed chronologically (`V4 @ 15.0s`, 12 s *before* the `27–35s` bend), `Q22` hit the early edge (`V2 @ 18.0s` vs `20.0s` dead-center blocking the orange lift), and `Q21`/`Q24` were valid (`V2 @ 51.0s`, `V3 @ 46.0s` after light-blue arrival at `42s`). Note: initial baseline run overlapped with a background `cv2`/`matplotlib` sheet job; killed that job, switched to fast PIL preview sheets, and re-ran clean isolated timings via `scripts/benchmark_stage4.py`.

2. **Instruction**: Design generalizable temporal event-order reasoning (`src/temporal.py`) without query-, video-, or timestamp-specific rules.
   - **Check run**: Swept `alpha in {0.00, 0.15, 0.25, 0.35, 0.50}` over `Q05, Q22, Q23, Q24` using pre-indexed `SigLIP` embeddings and tested `SmolVLM-256M` on `Q23` anchor frames (including native `1920×1072` crops: `30s=−1.31` vs `15s=−1.49`, `33s=−3.80`).
   - **Decision made**: **Rejected** `alpha = 0.50` after observing `V4`'s constant blue shirt hijack `Q24` (`V4@57s` overrode `V3@46s`), and **rejected** VLM anchor gating for subtle poses like `Q23` bending. Adopted `alpha = 0.20` with clipped archive z-score satisfaction (`[-2.5, 1.5]`), strict per-video time masks (`min_gap_s = 1.0`), logical `min` across anchors, and general deictic `"there"` resolution — cleanly fixing `Q23` (`15s → 44s`), sharpening `Q22` (`18s → 20s`), and verifying `Q05` (`after_gone`).

3. **Instruction**: Pick one repeated-search bottleneck, test optimization candidates, and verify numerical/decision parity.
   - **Check run**: Profiled `SmolVLM-256M` submodules (`vision_model = 1,649.3 ms / 86.6%`, `connector = 7.2 ms`, `text_model = 204.8 ms`, `lm_head = 37.6 ms`). Tested `torch.ao.quantization.quantize_dynamic` INT8 (`text_only`, `vision_only`, `both`) on 12 queries, then tested split `image_hidden_states` LRU caching (`VisionFeatureCache`).
   - **Decision made**: **Rejected dynamic INT8** because `text_only` was slower (`2,076.1 ms` vs `1,948.4 ms`) and `both`/`text_only` flipped `Q14, Q16, Q20` (`vision_only` flipped `Q14`, only `1.15×`). Also caught `transformers 5.3.0`'s `BaseModelOutput` return from `Idefics3Model.get_image_features()` via runtime error and added `_unwrap_vision_hidden_states()`. Adopted frame-keyed FP16 visual-token caching (`1.47 MB` for 20 frames, zero query-text/answer caching): **`5.81×` end-to-end warm median speedup (`2,262.7 → 389.4 ms`)**, `max_abs_logodds_diff = 0.00141`, **`0/24` decision flips**.

## Stage 3 — Checkpoint 3

1. **Instruction**: Label `Q14–Q20` and inspect why the frozen Stage 2.1 retriever fails to separate absent/near-match queries from genuine matches.
   - **Check run**: Extracted zoomed crops of `V1` (`Q15` left-edge sign, `Q17` handbag beside seated person) and `V4@18–54s` (`Q19` customer face for dark sunglasses), and ran frozen Stage 2.1 on `Q01–Q20`.
   - **Decision made**: Confirmed `Q19` is genuinely **`FOUND`** (customer in dark sunglasses reaches across the snack table at `V4@51s`) and all four negatives (`Q14=0.1049`, `Q16=0.1002`, `Q18=0.0837`, `Q20=0.0566`) outscore genuine matches (`Q06=0.0103`, `Q19=0.0547`), proving a raw cosine threshold fails.

2. **Instruction**: Choose and calibrate a generalizable negative-query verifier without peeking at held-out examples or leaking test pixels.
   - **Check run**: Compared raw SigLIP threshold, 3-rule decomposed SigLIP verifier, strict-prompt `SmolVLM-256M`, and neutral-prompt `SmolVLM-256M` on `640×360` JPEG previews across a pre-registered `CALIB (8)` vs `HELD-OUT (12)` split plus 6 unseen synthetic negatives.
   - **Decision made**: Rejected strict-prompt `SmolVLM-256M` (over-skeptical on distant CCTV) and 3-rule SigLIP (`2/6` synthetic negatives, lost `4` positives). Adopted neutral-prompt `SmolVLM-256M` Yes/No log-odds with `tau* = -3.95` chosen strictly from `CALIB` (`[-4.30, -3.60]`), achieving `15/16` TP / `3/4` TN (`4/6` synthetic neg). Refused to shift `tau*` after seeing held-out `Q18 = -3.170`. Fixed a Windows open-handle error in `test_save_preview_preserves_aspect_ratio` (`with Image.open(...)`).

## Stage 2.1 — Optimization Pass

1. **Instruction**: Profile `SigLIP-B/16-224` on `i3-1115G4` and benchmark ONNX Runtime FP32 vs dynamic INT8.
   - **Check run**: Component/thread sweep (`1,2,4`) plus cosine/ranking drift and batch-invariance checks (`outputs/onnx_text*.json`).
   - **Decision made**: Rejected per-tensor INT8 (`min_cos=0.9138`, `Q05` regressed, 2.1× slowdown at `t=4`); kept `ONNX FP32 @ t=2` (`96.76 ms`, `cos=1.000000`) and documented per-channel INT8 (`55.95 ms`, `batch=1` caveat). Adopted `AdaptiveTileCache(1.5, 6.0)` + `schema_version=3` deduplication + compact JSON (`3.14→1.73 MB`, `537.9→322.3 s`).

## Stage 2 — Checkpoint 2

1. **Instruction**: Diagnose `Q08`/`Q12` misses in frozen Stage 1 (`CLIP ViT-B/32`).
   - **Check run**: Overlaid `CLIPProcessor` `CenterCrop` onto `V1/V2/V3` `1920×1080` frames.
   - **Decision made**: Confirmed `43.75%` width drop deleted `V2`'s hydrant (`Q07`) and sliced `V3`'s bleachers/drink table; added `src/tiling.py` (`tiles_3x2`) and upgraded to `google/siglip-base-patch16-224` (`padding="max_length"` verified in `transformers 5.3.0`).

## Stage 1 — Checkpoint 1

1. **Instruction**: Build a `transformers 5.3.0` CLIP wrapper and inspect `Q01–Q05` results.
   - **Check run**: `inspect.getsource(CLIPModel.get_image_features)` caught `BaseModelOutputWithPooling`; visual contact sheet review caught title overlap and `Q05` bag-of-nouns failure (`r = +0.6461 → -0.4896` in ablation).
   - **Decision made**: Added `unwrap_feature_tensor()`, fixed contact sheet layout, and preserved honest Stage 1 baseline.
