"""CLI entry point for semantic video retrieval (Stage 1 baseline).

Required commands:
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers

from src.encoder import DEFAULT_MODEL_ID, ClipEncoder
from src.index_store import INDEX_SCHEMA_VERSION, load_index, save_index
from src.retrieval import rank_queries, validate_queries
from src.video_io import FrameRecord, iter_sampled_frames, list_videos


def cmd_index(args: argparse.Namespace) -> None:
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)
    video_paths = list_videos(videos_dir)

    t_total_start = time.perf_counter()

    t_model_start = time.perf_counter()
    encoder = ClipEncoder(model_id=args.model, device=args.device)
    model_load_time_s = time.perf_counter() - t_model_start

    all_embeddings: list[np.ndarray] = []
    frame_records: list[dict] = []
    video_infos: list[dict] = []

    decode_time_s = 0.0
    encode_time_s = 0.0

    batch_records: list[FrameRecord] = []
    batch_images = []

    def flush_batch() -> None:
        nonlocal encode_time_s
        if not batch_images:
            return
        t_enc = time.perf_counter()
        embs = encoder.encode_images(batch_images, batch_size=args.batch_size)
        encode_time_s += time.perf_counter() - t_enc
        all_embeddings.append(embs)
        for rec in batch_records:
            frame_records.append(rec.to_dict(row=len(frame_records)))
        batch_records.clear()
        batch_images.clear()

    for vp in video_paths:
        frame_iter, vinfo = iter_sampled_frames(vp, target_fps=args.fps)
        t_dec_start = time.perf_counter()
        for rec, pil_img in frame_iter:
            decode_time_s += time.perf_counter() - t_dec_start
            batch_records.append(rec)
            batch_images.append(pil_img)
            if len(batch_images) >= args.batch_size:
                flush_batch()
            t_dec_start = time.perf_counter()
        decode_time_s += time.perf_counter() - t_dec_start
        video_infos.append(vinfo.to_dict())
        print(
            f"[index] {vinfo.video_id}: sampled {vinfo.frames_sampled} frames "
            f"({vinfo.frames_decoded} decoded, {vinfo.native_fps:.3f} fps, "
            f"{vinfo.width}x{vinfo.height}, duration={vinfo.duration_s:.2f}s, "
            f"max_ts_drift={vinfo.max_pos_msec_drift_s:.4f}s)"
        )

    flush_batch()
    if not all_embeddings:
        raise RuntimeError("No frames were extracted from any input video")

    emb_matrix = np.concatenate(all_embeddings, axis=0).astype(np.float32, copy=False)
    total_index_time_s = time.perf_counter() - t_total_start

    metadata = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "model_id": encoder.model_id,
        "model_revision": encoder.revision,
        "embedding_dim": encoder.embedding_dim,
        "similarity_metric": "cosine",
        "score_meaning": (
            "Cosine similarity (dot product of L2-normalized CLIP text and frame "
            "embeddings) in [-1, 1]; higher indicates stronger visual-text match."
        ),
        "sampling": {
            "strategy": "uniform_fps",
            "target_fps": args.fps,
            "method": "single-pass sequential cv2.VideoCapture grab/retrieve",
            "timestamp_source": "CAP_PROP_POS_MSEC when valid and monotonic; else frame_idx / native_fps",
        },
        "environment": {
            "device": str(encoder.device),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "opencv_version": cv2.__version__,
        },
        "stats": {
            "num_videos": len(video_infos),
            "total_frames_sampled": int(emb_matrix.shape[0]),
            "model_load_time_s": round(model_load_time_s, 4),
            "decode_time_s": round(decode_time_s, 4),
            "encode_time_s": round(encode_time_s, 4),
            "index_time_s": round(total_index_time_s, 4),
            "index_time_excl_model_load_s": round(total_index_time_s - model_load_time_s, 4),
        },
        "videos": video_infos,
        "frames": frame_records,
    }

    size_bytes = save_index(out_dir, emb_matrix, metadata)
    print(
        f"[index] Saved {emb_matrix.shape[0]} x {emb_matrix.shape[1]} embeddings to {out_dir} "
        f"({size_bytes:,} bytes, {total_index_time_s:.2f}s total, "
        f"{total_index_time_s - model_load_time_s:.2f}s excl. model load)"
    )

    if args.metrics_out:
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if metrics_path.exists():
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        existing["index"] = {
            **metadata["stats"],
            "index_size_bytes": size_bytes,
            "model_id": encoder.model_id,
            "model_revision": encoder.revision,
            "embedding_dim": encoder.embedding_dim,
            "device": str(encoder.device),
            "target_fps": args.fps,
            "videos": video_infos,
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def cmd_search(args: argparse.Namespace) -> None:
    index_dir = Path(args.index)
    queries_path = Path(args.queries)
    out_path = Path(args.out)

    t_total_start = time.perf_counter()

    t_load_idx = time.perf_counter()
    bundle = load_index(index_dir)
    index_load_time_s = time.perf_counter() - t_load_idx

    raw_queries = json.loads(queries_path.read_text(encoding="utf-8"))
    queries = validate_queries(raw_queries)
    texts = [q["text"] for q in queries]

    model_id = args.model or bundle.metadata.get("model_id", DEFAULT_MODEL_ID)
    t_model_start = time.perf_counter()
    encoder = ClipEncoder(model_id=model_id, device=args.device)
    model_load_time_s = time.perf_counter() - t_model_start

    if encoder.embedding_dim != bundle.embeddings.shape[1]:
        raise ValueError(
            f"Model '{model_id}' dim ({encoder.embedding_dim}) does not match "
            f"index dim ({bundle.embeddings.shape[1]})"
        )

    t_query = time.perf_counter()
    query_embs = encoder.encode_texts(texts)
    answers, diagnostics = rank_queries(
        queries=queries,
        query_embeddings=query_embs,
        frame_embeddings=bundle.embeddings,
        frames=bundle.metadata["frames"],
        top_k=args.top_k,
    )
    query_time_ms = (time.perf_counter() - t_query) * 1000.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")

    total_time_s = time.perf_counter() - t_total_start
    print(
        f"[search] Answered {len(answers)} queries over {bundle.embeddings.shape[0]} frames "
        f"-> {out_path} (query={query_time_ms:.1f}ms, total={total_time_s:.2f}s)"
    )

    if args.diagnostics_out:
        diag_path = Path(args.diagnostics_out)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    warm_stats: dict | None = None
    if args.benchmark_repeats > 0:
        # Warm-up pass (not included in measurements).
        _ = encoder.encode_texts(texts)
        batch_latencies_ms: list[float] = []
        single_latencies_ms: list[float] = []
        matmul_latencies_ms: list[float] = []

        for _ in range(args.benchmark_repeats):
            t0 = time.perf_counter()
            q_vec = encoder.encode_texts(texts)
            t1 = time.perf_counter()
            _ = q_vec @ bundle.embeddings.T
            t2 = time.perf_counter()
            batch_latencies_ms.append((t2 - t0) * 1000.0)
            matmul_latencies_ms.append((t2 - t1) * 1000.0)

        for _ in range(args.benchmark_repeats):
            for txt in texts:
                t0 = time.perf_counter()
                q_vec = encoder.encode_texts([txt])
                _ = q_vec @ bundle.embeddings.T
                single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        warm_stats = {
            "repeats": args.benchmark_repeats,
            "num_queries": len(texts),
            "batch_median_ms": round(statistics.median(batch_latencies_ms), 3),
            "batch_mean_ms": round(statistics.mean(batch_latencies_ms), 3),
            "per_query_median_ms": round(statistics.median(single_latencies_ms), 3),
            "per_query_mean_ms": round(statistics.mean(single_latencies_ms), 3),
            "matmul_only_batch_median_ms": round(statistics.median(matmul_latencies_ms), 4),
        }
        print(
            f"[search] Warm latency: single-query median={warm_stats['per_query_median_ms']:.2f}ms, "
            f"batch({len(texts)}) median={warm_stats['batch_median_ms']:.2f}ms, "
            f"matmul-only={warm_stats['matmul_only_batch_median_ms']:.4f}ms"
        )

    if args.metrics_out:
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if metrics_path.exists():
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        existing["search"] = {
            "model_id": encoder.model_id,
            "model_revision": encoder.revision,
            "device": str(encoder.device),
            "index_size_bytes": bundle.size_bytes,
            "frames_searched": int(bundle.embeddings.shape[0]),
            "num_queries": len(answers),
            "index_load_time_s": round(index_load_time_s, 4),
            "model_load_time_s": round(model_load_time_s, 4),
            "first_pass_query_ms": round(query_time_ms, 3),
            "total_search_process_s": round(total_time_s, 4),
            "warm_latency": warm_stats,
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Semantic video retrieval CLI (index once, search separately)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Sample frames from videos and persist CLIP embeddings.")
    p_idx.add_argument("--videos", required=True, help="Directory containing input video files.")
    p_idx.add_argument("--out", required=True, help="Output directory for index files.")
    p_idx.add_argument("--fps", type=float, default=1.0, help="Uniform sampling rate (default: 1.0).")
    p_idx.add_argument("--batch-size", type=int, default=16, help="Image encoding batch size.")
    p_idx.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face CLIP model ID.")
    p_idx.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, mps.")
    p_idx.add_argument("--metrics-out", default=None, help="Optional JSON file to record metrics.")
    p_idx.set_defaults(func=cmd_index)

    p_srch = sub.add_parser("search", help="Search a persisted index using queries.json.")
    p_srch.add_argument("--index", required=True, help="Directory containing saved index files.")
    p_srch.add_argument("--queries", required=True, help="Path to queries.json.")
    p_srch.add_argument("--out", required=True, help="Path to output answers.json.")
    p_srch.add_argument("--model", default=None, help="Override model ID (defaults to index metadata).")
    p_srch.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, mps.")
    p_srch.add_argument("--top-k", type=int, default=5, help="Top-K hits stored in diagnostics.")
    p_srch.add_argument("--diagnostics-out", default=None, help="Optional JSON for top-K diagnostics.")
    p_srch.add_argument("--metrics-out", default=None, help="Optional JSON file to record metrics.")
    p_srch.add_argument(
        "--benchmark-repeats",
        type=int,
        default=0,
        help="Optional warm query latency benchmark repeats (default: 0).",
    )
    p_srch.set_defaults(func=cmd_search)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
