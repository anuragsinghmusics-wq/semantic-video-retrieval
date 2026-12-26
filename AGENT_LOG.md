# Agent Verification Log

## Stage 2 — Checkpoint 2

1. **Instruction**: Diagnose why frozen Stage 1 (`CLIP ViT-B/32`, `1.0 fps`) missed `Q08` (`V4` instead of `V3`) and `Q12` (`V3 @ 8s` empty table).
   - **Check run**: Printed `CLIPProcessor().image_processor` config (`do_center_crop=True`, `shortest_edge=224`) and overlaid the kept square crop onto `V1/V2/V3` `1920×1080` frames.
   - **Decision made**: Confirmed `CenterCrop` drops 43.75% of widescreen width (`x < 420 px` and `x >= 1500 px`), hiding `V2`'s fire hydrant (`Q07`) completely and slicing `V3`'s red bleachers/drink table. Built `src/tiling.py` (`tiles_3x2`) and added `test_center_crop_misses_edges_but_tiling_covers_100pct`.

2. **Instruction**: Upgrade encoder wrapper to support `google/siglip-base-patch16-224` cleanly and avoid silent tokenization/batching bugs.
   - **Check run**: Inspected `SiglipModel.get_image_features` and `get_text_features` docstrings/source in `transformers 5.3.0`, then ran batch-vs-single invariance tests across all 13 queries.
   - **Decision made**: Caught SigLIP's mandatory `padding="max_length"` (64 tokens) and wired it automatically via `model_type`. Verified zero batching drift on both CLIP (`max_abs_diff = 2.38e-07`, `min_cos = 0.99999982`) and SigLIP (`max_abs_diff = 1.79e-07`, `min_cos = 0.99999988`).

3. **Instruction**: Verify Stage 2 visually rather than trusting raw cosine scores or single ablations.
   - **Check run**: Compared Stage 2a (`CLIP B/32` NoCrop + `3×2`), Stage 2b (`SigLIP` global), and Stage 2c (`SigLIP` + `3×2`, `w=0.5`), inspected `V1 @ 11s r0c2` and `V4 @ 30s r1c1` side by side, and visually checked `outputs/stage2_focus_comparison.png`.
   - **Decision made**: Rejected Stage 2a (regressed `Q01`/`Q04`) and pure `max_tile` (`w=0.0` regressed `Q08` to `V4`). Adopted Stage 2c (`w=0.5`, `float16`) and explicitly documented `Q11` (attribute-binding false positive from green wall art in `V1`) and `Q13` (static pose vs rising transition) as honest remaining misses.

## Stage 1 — Checkpoint 1

1. **Instruction**: Build a `transformers`-based CLIP encoder wrapper (`get_image_features` / `get_text_features`) for the Stage 1 retrieval baseline on this machine (`transformers 5.3.0`, Python 3.12 CPU).
   - **Check run**: Inspected `CLIPModel.get_image_features` and `CLIPModel.get_text_features` source via `inspect.getsource(...)` before writing `src/encoder.py`.
   - **Decision made**: Discovered `transformers 5.3.0` returns `BaseModelOutputWithPooling` (projected vector in `.pooler_output`) instead of a raw `torch.Tensor` as in `transformers 4.x`. Added `unwrap_feature_tensor()` and a unit test (`test_unwrap_feature_tensor_handles_v4_and_v5`).

2. **Instruction**: Generate a contact sheet for `Q01`–`Q05` and inspect weak/surprising results with a testable explanation.
   - **Check run**: Visually inspected `outputs/contact_sheet.png` and overview grids of `V2`, then ran a controlled prompt ablation over the saved `V2` index (`outputs/q05_ablation.json`).
   - **Decision made**: Caught and fixed row-2 subplot title overlap in `scripts/make_contact_sheet.py` (re-verified visually). Confirmed `Q05` failed by returning `V2 @ 19.0s` (bus still visible, Pearson `r = +0.6461` vs `bus_only`); stripping `"after the bus and bicycle are gone"` moved top-1 to `V2 @ 52.0s` (`r = −0.4896` vs `bus_only`).
