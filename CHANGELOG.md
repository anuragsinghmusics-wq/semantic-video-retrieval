# Changelog

## Checkpoint 1 (Stage 1 — Baseline)
- Added disk-persisted semantic video retrieval pipeline (`main.py` with `index` and `search` subcommands) using `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
- Implemented single-pass uniform `1.0 fps` frame sampling (`cv2.VideoCapture` `grab`/`retrieve`) with MP4 timestamp preservation (`max_pos_msec_drift_s = 0.0000 s` on `V1`/`V2`).
- Added `transformers` 4.x/5.x feature-output compatibility helper (`unwrap_feature_tensor`) after verifying `transformers 5.3.0` returns `BaseModelOutputWithPooling`.
- Generated Stage 1 outputs (`outputs/answers.json`, `outputs/diagnostics.json`, `outputs/metrics.json`, `outputs/contact_sheet.png`, `outputs/q05_ablation.json`).
- Fixed subplot title overlap discovered during visual inspection of `outputs/contact_sheet.png`.
- Added 5 unit tests covering validation, cosine ranking, index persistence/error checks, feature unwrapping, and timestamp fallback.
