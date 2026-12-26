"""Controlled Stage 2 ablation: CenterCrop vs NoCrop vs 3x2 tiling fusion weights.

Also verifies batch-vs-single CLIP text-encoding invariance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import ClipEncoder
from src.index_store import load_index
from src.retrieval import rank_queries, validate_queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-index", required=True)
    parser.add_argument("--stage2-index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    queries = validate_queries(json.loads(Path(args.queries).read_text(encoding="utf-8")))
    texts = [q["text"] for q in queries]
    b_base = load_index(Path(args.baseline_index))
    b_s2 = load_index(Path(args.stage2_index))
    enc = ClipEncoder(b_s2.metadata["model_id"], device="cpu")

    # 1. Batch vs single text-encoding invariance check
    q_batch = enc.encode_texts(texts, batch_size=32)
    q_single = np.concatenate([enc.encode_texts([t], batch_size=1) for t in texts], axis=0)
    max_diff = float(np.max(np.abs(q_batch - q_single)))
    min_cos = float(np.min(np.sum(q_batch * q_single, axis=1)))
    print(f"[INVARIANCE] batch-{len(texts)} vs single: max_abs_diff={max_diff:.2e}, min_cos={min_cos:.8f}")

    # 2. Controlled ablation across Stage 1 baseline and Stage 2 fusion weights
    ans_base, _ = rank_queries(queries, q_batch, b_base.embeddings, b_base.metadata["frames"], global_weight=1.0)
    weights = [1.0, 0.7, 0.5, 0.35, 0.2, 0.0]
    runs: dict[str, list[dict]] = {"stage1_centercrop": ans_base}
    win_tiles: dict[str, dict[str, str]] = {}
    for w in weights:
        ans, diag = rank_queries(queries, q_batch, b_s2.embeddings, b_s2.metadata["frames"], global_weight=w)
        key = f"s2_w{w}"
        runs[key] = ans
        win_tiles[key] = {d["id"]: d["best"]["best_tile_id"] for d in diag}

    keys = ["stage1_centercrop"] + [f"s2_w{w}" for w in weights]
    header = "ID  | " + " | ".join(f"{k:<15}" for k in keys)
    print("\n" + header)
    print("-" * len(header))
    for i, q in enumerate(queries):
        cells = []
        for k in keys:
            a = runs[k][i]
            cells.append(f"{a['video_id']}@{a['time_s']:4.1f}({a['score']:.3f})")
        print(f"{q['id']} | " + " | ".join(f"{c:<15}" for c in cells))

    print("\nWinning tile at w=0.5 / w=0.0:")
    for q in queries:
        qid = q["id"]
        print(f"  {qid}: w=0.5->{win_tiles['s2_w0.5'][qid]}  w=0.0->{win_tiles['s2_w0.0'][qid]}")

    payload = {
        "batch_vs_single_invariance": {
            "num_queries": len(texts),
            "max_abs_diff": max_diff,
            "min_cosine": min_cos,
        },
        "index_sizes_bytes": {
            "stage1_baseline_f32": b_base.size_bytes,
            "stage2_tiles3x2_f16": b_s2.size_bytes,
        },
        "runs": {
            k: [
                {"id": a["id"], "video_id": a["video_id"], "time_s": a["time_s"], "score": a["score"]}
                for a in v
            ]
            for k, v in runs.items()
        },
        "winning_tiles_w05": win_tiles["s2_w0.5"],
        "winning_tiles_w00": win_tiles["s2_w0.0"],
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[ablation] Saved {args.out}")


if __name__ == "__main__":
    main()
