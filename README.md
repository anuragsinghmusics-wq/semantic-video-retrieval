# Semantic Video Retrieval (Checkpoint 4 — Temporal Reasoning & Repeated-Search Optimization)

Natural-language search over silent video archives using a disk-persisted **Retrieve (SigLIP-B/16-224, `3×2` tiled, adaptive cache) → Temporal Order Scorer → Verify (SmolVLM-256M Yes/No log-odds, FP16 vision-token LRU cache)** pipeline (`index` once, `search` separately in a new process).

> Original MP4 clips and dataset archives stay outside this repository. Dataset attribution (MEVA, Kitware Inc. & IARPA, CC BY 4.0) is retained with local clips per `CREDIT.txt`.  
> Earlier snapshots remain intact in git history: Stage 1 (`0779fa7`), Stage 2c (`8abbf7b`), Stage 2.1 (`8a9d5f7`), Stage 3 (`e70d84a`).  
> **Full ≤2-page Checkpoint 4 report:** [REPORT.md](REPORT.md)

## Setup

Tested on Python **3.12.0** (`11th Gen Intel Core i3-1115G4 @ 3.00GHz`, 2 physical / 4 logical cores, `8.27 GB` RAM, CPU-only):

```bash
pip install -r requirements.txt
```

First run caches `google/siglip-base-patch16-224` (~813 MB) and `HuggingFaceTB/SmolVLM-256M-Instruct` (~513 MB); subsequent runs work offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

## Usage (Required Interface — Unchanged)

```bash
python main.py index --videos path/to/videos --out index
python main.py search --index index --queries path/to/queries.json --out answers.json
```

### Output Schema
- **Match:** `{"id": "Q23", "status": "FOUND", "video_id": "V4", "time_s": 44.0, "score": 0.060911}`
- **No match:** `{"id": "Q14", "status": "NOT_FOUND"}`

`index/` stores `embeddings.npy` (FP16, `schema_version=3` deduplicated via `AdaptiveTileCache`), compact `metadata.json` (`1.73 MB` combined on `V1–V4`), and `previews/` (`240` × `640×360` Q75 JPEGs; `10,967,050 B` total). Legacy indexes without `previews/` fall back automatically to `--verifier none`.

## Stage 4 Highlights

### 1. Generalizable Temporal Reasoning (`src/temporal.py`)
Decomposes explicit `after`, `after ... are gone`, and `before` clauses (plus deictic `"there"` resolution to the event's destination NP) into `event` + `anchor` similarity curves over already-indexed embeddings, using archive-level z-scores, strict per-video ordering (`min_gap_s=1.0`), logical `min` across multiple anchors, and clipped satisfaction (`[-2.5, 1.5]`, `alpha=0.20`). Non-temporal queries (`20/24`) pass through untouched.
- **`Q23` fixed:** baseline returned **`V4 @ 15.0s`** (12 s *before* bending down); Stage 4 returns **`V4 @ 44.0s`** (`anchor@35s`, upright w/ bag on shoulder after `27–35s` bend).
- **`Q22` improved:** `V2 @ 18.0s` (front edge) → **`V2 @ 20.0s`** (`anchor@34s`, bus dead-center in front of orange lift before cyclist).
- **`Q05` verified:** `V2 @ 50.0s` (`after_gone`, `bus@19s` & `bike@31s` peaked earlier and departed).
- **`Q21` / `Q24`:** `V2 @ 51.0s` (spatial left of red SUV) and `V3 @ 46.0s` (`anchor@42s`, light-blue arrived at drinks table).
- **All 24 public queries:** `20 FOUND`, `4 NOT_FOUND` (`Q13, Q14, Q16, Q20`), zero regressions on `Q01–Q20`.

### 2. Repeated-Search Optimization (`src/verifier.py` Vision-Token LRU Cache)
Profiling showed `SmolVLM-256M`'s vision encoder accounts for **`86.6%`** (`1,649.3 / 1,904.7 ms`) of verification latency. Caching projected FP16 visual tokens `[1, 64, 576]` (`73.7 KB`/frame) keyed **strictly by `(video_id, frame_idx)`** (never query text/answers) yields:

| Metric (`Q01–Q24`, 1 warm-up + 3 timed passes, `n=72`/arm) | Baseline (cache OFF) | Final (cache ON) | Speedup |
| :--- | :---: | :---: | :---: |
| Cold subprocess wall time | `63.49 s` | `57.17 s` | `−6.07 s` proc |
| Warm verify median / p95 | `2,134.79 ms` / `2,285.57 ms` | **`272.64 ms` / `347.70 ms`** | **`7.83×` median** |
| Warm end-to-end median / p95 | `2,262.68 ms` / `2,444.64 ms` | **`389.41 ms` / `518.66 ms`** | **`5.81×` med / `4.71×` p95** |

Numerical parity: `max_abs_logodds_diff = 0.00141`, **`0 / 24` decision flips** (`1.47 MB` cached for `20` unique frames). Caching is disclosed explicitly in [REPORT.md](REPORT.md) and [outputs/stage4_benchmark.json](outputs/stage4_benchmark.json).

![Stage 4 Visual Check](outputs/stage4_contact_sheet.png)

## Key Artifacts & Tests
- **Report:** [REPORT.md](REPORT.md) · **Log:** [AGENT_LOG.md](AGENT_LOG.md) · **Changes:** [CHANGELOG.md](CHANGELOG.md)
- **Outputs:** [stage4_answers.json](outputs/stage4_answers.json) · [stage4_baseline_answers.json](outputs/stage4_baseline_answers.json) · [stage4_benchmark.json](outputs/stage4_benchmark.json) · [stage4_diagnostics.json](outputs/stage4_diagnostics.json) · [stage4_metrics.json](outputs/stage4_metrics.json)
- **Tests:** `python -m unittest discover -s tests -v` (`20/20` passing, `0.200 s`).
