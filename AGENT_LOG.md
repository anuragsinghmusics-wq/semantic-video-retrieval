# Agent Verification Log

## Stage 1 — Checkpoint 1

1. **Instruction**: Build a `transformers`-based CLIP encoder wrapper (`get_image_features` / `get_text_features`) for the Stage 1 retrieval baseline on this machine (`transformers 5.3.0`, Python 3.12 CPU).
   - **Check run**: Inspected `CLIPModel.get_image_features` and `CLIPModel.get_text_features` source via `inspect.getsource(...)` before writing `src/encoder.py`.
   - **Decision made**: Discovered `transformers 5.3.0` returns `BaseModelOutputWithPooling` (projected vector in `.pooler_output`) instead of a raw `torch.Tensor` as in `transformers 4.x`. Added `unwrap_feature_tensor()` and a unit test (`test_unwrap_feature_tensor_handles_v4_and_v5`) to prevent runtime attribute/shape crashes and keep portability across `transformers` 4.x and 5.x.

2. **Instruction**: Generate a contact sheet for `Q01`–`Q05` and inspect weak/surprising results with a testable explanation.
   - **Check run**: Visually inspected `outputs/contact_sheet.png` and overview grids of `V2`, then ran a controlled prompt ablation over the saved `V2` index (`outputs/q05_ablation.json`).
   - **Decision made**: Caught and fixed row-2 subplot title overlap in `scripts/make_contact_sheet.py` (re-verified visually). Confirmed `Q05` failed by returning `V2 @ 19.0s` (bus still visible, Pearson `r = +0.6461` vs `bus_only`); stripping `"after the bus and bicycle are gone"` moved top-1 to `V2 @ 52.0s` (pedestrian walking left, `r = −0.4896` vs `bus_only`). Kept the original `answers.json` unmodified as the honest baseline and documented the ablation results in `README.md`.
