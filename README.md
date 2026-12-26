# Semantic Video Retrieval (Stage 1 Baseline)

Natural-language search over silent video archives using a two-step, disk-persisted CLIP embedding pipeline (`index` once, `search` separately in a new process).

> Original MP4 clips and dataset archives are kept outside this repository. Dataset attribution (MEVA, Kitware Inc. & IARPA, CC BY 4.0) is retained with the local clips per `CREDIT.txt`.

## Setup

Tested on Python **3.12.0** (CPU, 4 cores):

```bash
pip install -r requirements.txt
```

First run downloads `openai/clip-vit-base-patch32` (~605 MB) from Hugging Face into the standard cache; subsequent runs work offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).

## Usage (Required Interface)

Run both commands from the repository root (paths can be replaced with any unseen videos folder and queries JSON):

```bash
python main.py index --videos path/to/videos --out index
python main.py search --index index --queries path/to/queries.json --out answers.json
```

Optional flags used to capture Stage 1 diagnostics and warm-latency benchmarks:

```bash
python main.py index --videos path/to/videos --out index --fps 1.0 --batch-size 16 --metrics-out outputs/metrics.json
python main.py search --index index --queries path/to/queries.json --out outputs/answers.json \
  --diagnostics-out outputs/diagnostics.json --metrics-out outputs/metrics.json --benchmark-repeats 10
python scripts/make_contact_sheet.py --videos path/to/videos --queries path/to/queries.json \
  --answers outputs/answers.json --out outputs/contact_sheet.png
python scripts/analyze_results.py --diagnostics outputs/diagnostics.json
```

### Output Format & Score Meaning

`answers.json` contains exactly one object per input query:

```json
[{"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 47.0, "score": 0.28875}]
```

- **`video_id`**: filename stem of the matched video (e.g., `V1.mp4` → `"V1"`).
- **`time_s`**: timestamp in seconds from the start of the MP4 (`CAP_PROP_POS_MSEC / 1000` when valid and monotonic, else `frame_idx / native_fps`).
- **`score`**: **cosine similarity** (dot product of L2-normalized CLIP text and frame embeddings) in `[-1, 1]`. Note that CLIP zero-shot cosine scores typically occupy a narrow band around `0.15–0.35` due to the modality gap; higher indicates stronger global image–text alignment.

## Sampling Strategy & Index Design

- **Sampling**: Uniform **1.0 fps** sampling via a single forward sequential `cv2.VideoCapture` pass using `grab()` on skipped frames and `retrieve()` only on sampled frames (no random seeking). Frames are yielded in mini-batches so memory stays bounded on longer archives.
- **Justification**: Both Stage 1 clips are 60 s, 30 fps, `1920×1080` H.264 (1,800 frames each). Sampling at 1.0 fps produces 60 frames/clip (**120 total**, a **30× reduction** in compute and storage) while reliably capturing scene-level and multi-second events. Measured `max_pos_msec_drift_s` vs `frame_idx / native_fps` was **`0.0000 s`** on both videos.
- **Known trade-offs**: Uniform 1.0 fps introduces up to `±0.5 s` timestamp quantization and can miss brief (<1 s) actions or transitions. Global resizing from `1920×1080` to `224×224` (`ViT-B/32`, `7×7` patches) reduces pixel area by **~41×**, weakening sensitivity to small objects and fine attributes.
- **Disk index (`index/`)**: Stores `embeddings.npy` (`float32`, shape `[120, 512]`, L2-normalized) and `metadata.json` (`model_id`, `model_revision`, `embedding_dim`, `sampling`, per-video metadata, and frame rows). `main.py search` loads the saved index in a separate process without re-decoding or re-encoding any videos. Exact numpy dot product is used because 120 vectors take `0.039 ms` to score; ANN indexing (e.g., FAISS) only becomes worthwhile at much larger frame counts.

## Stage 1 Metrics

Recorded in [outputs/metrics.json](outputs/metrics.json) from two separate offline processes (`HF_HUB_OFFLINE=1`):

| Metric | Value |
| :--- | :--- |
| Model / weight ID | `openai/clip-vit-base-patch32` |
| Weight revision (HF SHA) | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Embedding dim / dtype | `512` / `float32` (L2-normalized) |
| Device | `cpu` (4 logical cores, PyTorch `2.10.0+cpu`, transformers `5.3.0`, OpenCV `5.1.0`) |
| Videos & native specs | `V1.mp4`, `V2.mp4` (`1920×1080`, `30.0 fps`, `60.0 s`, `1,800` frames each) |
| Frames processed / indexed | `3,600` decoded → **`120`** sampled & indexed (`60` per video, `1.0 fps`) |
| Max timestamp drift (`pos_msec` vs `idx/fps`) | `0.0000 s` (`V1`), `0.0000 s` (`V2`) |
| Index size on disk (`embeddings.npy` + `metadata.json`) | **`260,194` bytes** (`254.1 KB`) |
| Indexing time (total / excl. model load) | **`25.81 s`** / **`23.47 s`** (`9.52 s` decode + `13.70 s` encode + `2.34 s` load) |
| Search process cold total | `1.41 s` (`0.019 s` index load + `1.23 s` model load + `164.3 ms` first batch) |
| Warm single-query latency (median, 10× repeats) | **`47.32 ms`** (mean `46.29 ms`) |
| Warm batch-5 latency (median, 10× repeats) | **`66.02 ms`** (mean `67.37 ms`) |
| Warm matmul-only batch-5 latency (median) | **`0.0391 ms`** |

## Results & Contact Sheet

![Stage 1 Contact Sheet](outputs/contact_sheet.png)

Outputs: [outputs/answers.json](outputs/answers.json) · [outputs/diagnostics.json](outputs/diagnostics.json)

| ID | Query | Top-1 | Cosine | Top1–Top2 Margin | Visual Check |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Q01` | Indoor waiting area with rows of benches | `V1 @ 47.0s` | `0.2888` | `0.0002` | Match |
| `Q02` | Large white bus passing through foreground | `V2 @ 20.0s` | `0.2942` | `0.0010` | Match |
| `Q03` | Someone riding a bicycle between parked cars | `V2 @ 34.0s` | `0.2863` | `0.0025` | Match |
| `Q04` | Person seated on a pink or red bench near a window | `V1 @ 11.0s` | `0.2609` | `0.0001` | Match (tiny margin across static camera) |
| `Q05` | Pedestrian walking left after bus and bicycle are gone | `V2 @ 19.0s` | `0.2220` | `0.0016` | **Failure** — bus is still in foreground, before bicycle (~34 s) |

### Error Analysis: Why `Q05` Fails (Testable Explanation)

Visual inspection of `V2` shows three non-overlapping foreground events: the **white bus** passes (~`12–23 s`), the **cyclist** crosses (~`28–36 s`), and the **pedestrian walks left** across the open foreground after both have left (`~48–58 s`, clearest around `50–56 s`).

**Hypothesis**: Single-frame CLIP behaves like a bag-of-nouns matcher with no negation or temporal-order representation. Mentioning `"bus"` and `"bicycle"` inside the negative temporal clause (`"after the bus and bicycle are gone"`) pulls the text embedding toward frames where the **bus is physically present** (`V2 @ 19.0 s`), overriding the target event (`"pedestrian walking left"`).

**Test run on the saved `V2` index (no re-indexing)** — recorded in [outputs/q05_ablation.json](outputs/q05_ablation.json):

| Prompt Variant | Top-1 | Score | Pearson `r` vs `bus_only` | `r` vs `no_neg_clause` | Mean `bus` (`14–22s`) | Mean `ped` (`48–58s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original `Q05` | `V2 @ 19.0s` | `0.2220` | **`+0.6461`** | `+0.2033` | **`0.2083`** | `0.1972` |
| Strip clause (`"Show a pedestrian walking left across the foreground."`) | **`V2 @ 52.0s`** | `0.2027` | **`−0.4896`** | `1.0000` | `0.1780` | **`0.1966`** |
| Simple target (`"A person walking in a parking lot."`) | **`V2 @ 52.0s`** | `0.3061` | **`−0.5495`** | `+0.8552` | `0.2583` | **`0.2878`** |
| Distractor (`"A large white bus in a parking lot."`) | `V2 @ 18.0s` | `0.3212` | `1.0000` | `−0.4896` | `0.2997` | `0.2564` |
| Distractor (`"Someone riding a bicycle in a parking lot."`) | `V2 @ 34.0s` | `0.3094` | `−0.3821` | `+0.6961` | `0.2464` | `0.2689` |

Removing the `"after the bus and bicycle are gone"` clause immediately shifts top-1 from the bus (`V2 @ 19.0s`) to the pedestrian walking left (`V2 @ 52.0s`) and flips correlation with `"bus_only"` from `+0.6461` to `−0.4896`, directly confirming the hypothesis. (Note also that `bike_only` correlates `+0.6961` with `no_neg_clause`, foreshadowing how low-resolution global `ViT-B/32` features conflate small moving people in the same lane.)

## Verification

Run unit tests (no model download required):

```bash
python -m unittest discover -s tests -v
```

Covers query validation, L2 normalization and cosine ranking, index save/load round-trip and mismatch failure detection, `transformers` 4.x/5.x feature unwrapping, and monotonic timestamp fallback logic.

## Attribution & Notes

- Pretrained model: [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) (Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021).
- No source annotations, file hashes, or hardcoded query/video mappings are used.
- See [CHANGELOG.md](CHANGELOG.md) and [AGENT_LOG.md](AGENT_LOG.md).
