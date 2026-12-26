"""Reproducible CPU benchmark comparing PyTorch FP32, ONNX FP32, and ONNX INT8.

Compares SigLIP-B/16-224 text encoding across thread counts (1, 2, 4), checking:
  - End-to-end warm single-query median & P95 latency (tokenize + encode + score/fuse)
  - Cosine fidelity vs PyTorch FP32
  - Batch-vs-single invariance
  - Exact Top-1 and video-level agreement on an existing index
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import ClipEncoder
from src.index_store import load_index
from src.retrieval import group_views_by_frame, l2_normalize, rank_queries, score_frames_multiview, validate_queries


def _make_session(path: Path, num_threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SigLIP ONNX FP32 vs INT8 vs PyTorch.")
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--onnx-dir", default=".onnx_cache/siglip-base-patch16-224")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir)
    fp32_path = onnx_dir / "text_fp32.onnx"
    int8_path = onnx_dir / "text_int8.onnx"
    int8_pc_path = onnx_dir / "text_int8_pc.onnx"

    if not fp32_path.exists():
        raise FileNotFoundError(
            f"{fp32_path} not found. Run: python scripts/export_siglip_onnx.py --tower text"
        )
    if not int8_pc_path.exists():
        quantize_dynamic(
            str(fp32_path),
            str(int8_pc_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul"],
        )

    queries = validate_queries(json.loads(Path(args.queries).read_text(encoding="utf-8")))
    texts = [q["text"] for q in queries]
    bundle = load_index(Path(args.index))
    fgs = group_views_by_frame(bundle.metadata["frames"])

    enc = ClipEncoder(bundle.metadata["model_id"], device="cpu")
    pt_embs = enc.encode_texts(texts)
    ans_pt, _ = rank_queries(queries, pt_embs, bundle.embeddings, bundle.metadata["frames"], global_weight=0.5)
    proc = enc.processor
    del enc.model, enc
    gc.collect()

    def encode_ort(sess: ort.InferenceSession, batch: list[str]) -> np.ndarray:
        ids = proc(
            text=batch,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="np",
        )["input_ids"].astype(np.int64)
        return l2_normalize(sess.run(None, {"input_ids": ids})[0])

    candidates = [("onnx_fp32", fp32_path), ("onnx_int8_per_tensor", int8_path), ("onnx_int8_per_channel", int8_pc_path)]
    results: dict = {}
    for label, path in candidates:
        if not path.exists():
            continue
        results[label] = {"size_mb": round(path.stat().st_size / 1e6, 1), "threads": {}}
        for nt in (1, 2, 4):
            sess = _make_session(path, nt)
            q_batch = encode_ort(sess, texts)
            q_single = np.concatenate([encode_ort(sess, [t]) for t in texts], axis=0)
            b_diff = float(np.max(np.abs(q_batch - q_single)))
            cos_vs_pt = np.sum(pt_embs * q_batch, axis=1)
            ans_ort, _ = rank_queries(queries, q_batch, bundle.embeddings, bundle.metadata["frames"], global_weight=0.5)
            diffs = [
                f"{a['id']}:{a['video_id']}@{a['time_s']}->{c['video_id']}@{c['time_s']}"
                for a, c in zip(ans_pt, ans_ort)
                if (a["video_id"], a["time_s"]) != (c["video_id"], c["time_s"])
            ]
            s_ms = []
            for _ in range(args.repeats):
                for t in texts[:5]:
                    t0 = time.perf_counter()
                    qv = encode_ort(sess, [t])
                    _ = score_frames_multiview(qv @ bundle.embeddings.T, bundle.metadata["frames"], fgs, 0.5)
                    s_ms.append((time.perf_counter() - t0) * 1000.0)
            entry = {
                "single_e2e_med_ms": round(statistics.median(s_ms), 2),
                "single_e2e_p95_ms": round(float(np.percentile(s_ms, 95)), 2),
                "min_cos_vs_pt": round(float(cos_vs_pt.min()), 6),
                "mean_cos_vs_pt": round(float(cos_vs_pt.mean()), 6),
                "batch_vs_single_max_diff": float(f"{b_diff:.2e}"),
                "same_vid": sum(1 for a, c in zip(ans_pt, ans_ort) if a["video_id"] == c["video_id"]),
                "exact_top1": sum(
                    1 for a, c in zip(ans_pt, ans_ort) if a["video_id"] == c["video_id"] and a["time_s"] == c["time_s"]
                ),
                "diffs": diffs,
            }
            results[label]["threads"][str(nt)] = entry
            print(f"{label} t={nt}: {entry}")
            del sess
            gc.collect()

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
