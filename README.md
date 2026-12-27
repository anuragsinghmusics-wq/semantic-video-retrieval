# Semantic Video Retrieval (Checkpoint 3 — Negative Queries & Verification)

Natural-language search over silent video archives using a disk-persisted **two-phase Retrieve → Verify** pipeline (`index` once, `search` separately in a new process, rejecting absent/near-match negative queries with `{"id": ..., "status": "NOT_FOUND"}`).

> Original MP4 clips and dataset archives are kept outside this repository. Dataset attribution (MEVA, Kitware Inc. & IARPA, CC BY 4.0) is retained with the local clips per `CREDIT.txt`.  
> Earlier snapshots remain intact in git history: Stage 1 (`0779fa7`), Stage 2c (`8abbf7b`), Stage 2.1 optimized (`8a9d5f7`).

## Setup

Tested on Python **3.12.0** (`11th Gen Intel Core i3-1115G4 @ 3.00GHz`, 2 physical / 4 logical cores, `8.27 GB` RAM):

```bash
pip install -r requirements.txt
```

First run downloads `google/siglip-base-patch16-224` (~813 MB `safetensors`) and `HuggingFaceTB/SmolVLM-256M-Instruct` (~513 MB `safetensors`) into the Hugging Face cache; subsequent runs work offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

## Usage (Required Interface — Unchanged)

Run both commands from the repository root with any unseen videos folder and queries JSON:

```bash
python main.py index --videos path/to/videos --out index
python main.py search --index index --queries path/to/queries.json --out answers.json
```

### Output Schema
- **Match:** `{"id": "Q15", "status": "FOUND", "video_id": "V1", "time_s": 12.0, "score": 0.12438}`
- **No match:** `{"id": "Q14", "status": "NOT_FOUND"}`

`index/` stores `embeddings.npy` (FP16, `schema_version=3` deduplicated via `AdaptiveTileCache`), compact `metadata.json` (**`1.73 MB`** combined on `V1–V4`), and compact `previews/` (`640×360` Q75 JPEG, ~`9.2 MB` for 240 frames) so `search` verifies raw pixels without needing `--videos`. When searching legacy indexes without `previews/`, `--verifier auto` falls back cleanly to `--verifier none`.

---

## Stage 3: Negative-Query Rejection & Calibration

### 1. Why a Raw Score Threshold Fails (`outputs/stage3_baseline_*`)
Running the frozen Stage 2.1 retriever (`8a9d5f7`) on `V1–V4` and all **20** queries (`16` present, `4` hard negatives `Q14/Q16/Q18/Q20`) shows **every single negative outscores genuine matches**:
- Hard negatives: `Q14 = 0.1049` (cyclist in gym), `Q16 = 0.1002` (yellow school bus vs white coach bus), `Q18 = 0.0837` (yellow helmet in hallway), `Q20 = 0.0566` (red bicycle in waiting room).
- Genuine positives: `Q06 = 0.0103` (camo backpack), `Q19 = 0.0547` (exchange across snack table), `Q07 = 0.0767` (fire hydrant), `Q08 = 0.0794` (silver drink dispensers), `Q17 = 0.0819` (handbag on bench).

Tuning a raw SigLIP threshold on the calibration split picks `tau = 0.12`, which rejects `4/4` negatives **but destroys `10/16` genuine matches** (`37.5%` recall).

### 2. Two-Phase Architecture (`src/verifier.py`)
1. **Phase 1 (Retrieve):** `SigLIP-B/16-224` + `tiles_3x2` + `AdaptiveTileCache` finds the top-1 candidate frame from `index/` (`embeddings.npy`), then **frees SigLIP from RAM** (`gc.collect()`).
2. **Phase 2 (Verify):** `SmolVLM-256M-Instruct` (`d039ab0d4b9311b617e8ffec1d06c8464364aeb3`, `do_image_splitting=False`, `float32`) answers the neutral prompt:
   > `Is there {query_without_leading_verb} in this image? Answer Yes or No.`
   Using a **single forward pass** (no decoding loop), it computes the binary **log-odds score** `logsumexp(logit["Yes","yes"]) − logsumexp(logit["No","no"])`. Requests below `tau = -3.95` return `{"id": ..., "status": "NOT_FOUND"}`. No query IDs, video IDs, timestamps, or dataset keywords are hardcoded.

### 3. Pre-Registered Calibration vs. Held-Out Split (`outputs/stage3_evaluation.json`)
- **Calibration set (`8` queries, used to select `tau*`):** `Q01, Q02, Q04, Q06, Q08, Q09` (`POS`) + `Q14, Q16` (`NEG`). Optimal band on `640×360` previews: **`[-4.30, -3.60]`** → midpoint **`tau* = -3.95`**.
- **Held-out portal set (`12` queries, never touched during tuning):** `Q03, Q05, Q07, Q10, Q11, Q12, Q13, Q15, Q17, Q19` (`POS`) + `Q18, Q20` (`NEG`).
- **Additional synthetic unseen stress test (`6` absent queries, `outputs/stage3_vlm_syn_check.json`):** police car, skateboard in gym, golden retriever, blue bus near lockers, forklift in waiting room, green umbrella in hallway.

| Method | `CALIB (8)` | `HELD-OUT (12)` | `ALL 20` | Synthetic Neg (`6`) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (no rejection)** | TP `6/6`, TN `0/2` (`BA 0.50`) | TP `10/10`, TN `0/2` (`BA 0.50`) | TP `16/16`, TN `0/4` (`BA 0.50`) | TN `0/6` |
| **Raw SigLIP threshold** (`tau = 0.12`) | TP `3/6`, TN `2/2` (`BA 0.75`) | TP `3/10`, TN `2/2` (`BA 0.65`) | TP `6/16`, TN `4/4` (`BA 0.688`) | — |
| **3-rule decomposed SigLIP** *(ablation)* | TP `4/6`, TN `2/2` (`BA 0.83`) | TP `8/10`, TN `2/2` (`BA 0.90`) | TP `12/16`, TN `4/4` | TN `2/6` |
| **`SmolVLM-256M` log-odds (`tau* = -3.95`)** | **TP `6/6`, TN `2/2` (`BA 1.00`)** | **TP `9/10` (`7/7` aligned*), TN `1/2` (`BA 0.70`)** | **TP `15/16` (`93.8%`), TN `3/4` (`75%`), `BA 0.844`** | **TN `4/6` (`66.7%`)** |

*\*On the 3 held-out Stage-2-misaligned frames (`Q11`: `V1@11s` wrong video, `Q12`: `V3@40s` approaching vs reaching, `Q13`: `V4@0s` seated vs rising), the verifier correctly rejected `Q13` (`-5.091`) — counted honestly above as a query-level FN (`15/16`). `Q18` (`-3.170`, yellow motorcycle helmet in hallway) slipped past `tau* = -3.95` because the helmet/head region is tiny inside a `640×360` full frame; we intentionally did **not** move `tau*` after viewing held-out results.*

### 4. Visual Decision Sheet & Ablation Notes
- **Decision sheet (green = `FOUND`, red = `NOT_FOUND`):** ![Stage 3 Contact Sheet](outputs/stage3_contact_sheet.png)
- **Negative result documented:** An earlier strict prompt (*"Check carefully ... every object, color, clothing detail, and action"*) biased `SmolVLM-256M` heavily toward `"No"` (`Q06 = -3.26`, `Q08 = -5.06` vs `Q18 = -0.31`, `outputs/stage3_vlm_probe.json`). Switching to the neutral question flipped separation cleanly (`Q15 = +5.95`, `Q03 = +6.82`, `Q17 = +2.84`, `Q16 = -5.43`, `Q20 = -5.80`, `Q14 = -4.32`).
- **Saved artifacts:** [stage3_baseline_answers.json](outputs/stage3_baseline_answers.json) · [stage3_answers.json](outputs/stage3_answers.json) · [stage3_diagnostics.json](outputs/stage3_diagnostics.json) · [stage3_evaluation.json](outputs/stage3_evaluation.json) · [stage3_metrics.json](outputs/stage3_metrics.json) · [stage3_vlm_syn_check.json](outputs/stage3_vlm_syn_check.json)

## Cost & Verification
- **Storage:** `1.73 MB` vector index + `9.24 MB` JPEG previews (`10.97 MB` total `index_stage3/`).
- **Latency:** Retrieval remains fast (`SigLIP`); `SmolVLM-256M` verification adds `~2.0 s/query` on 2-core CPU (`i3-1115G4`).
- **Unit tests:** `python -m unittest discover -s tests -v` (`14/14` passing, including [tests/test_stage3.py](tests/test_stage3.py)).

See [CHANGELOG.md](CHANGELOG.md) and [AGENT_LOG.md](AGENT_LOG.md).
