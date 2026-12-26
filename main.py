"""CLI entry point for semantic video retrieval (Stage 2 multi-scale tiled).

Required commands (unchanged from Checkpoint 1):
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
from PIL import Image

from src.encoder import DEFAULT_MODEL_ID, ClipEncoder
from src.index_store import INDEX_SCHEMA_VERSION, load_index, save_index
from src.retrieval import group_views_by_frame, rank_queries, score_frames_multiview, validate_queries
from src.tiling import SUPPORTED_TILING_MODES, crop_frame_views
from src.video_io import iter_sampled_frames, list_videos


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def cmd_index(args: argparse.Namespace) -> None:
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)
    video_paths = list_videos(videos_dir)

    t_total_start = time.perf_counter()

    t_model_start = time.perf_counter()
    encoder = ClipEncoder(model_id=args.model, device=args.device)
    model_load_time_s = time.perf_counter() - t_model_start

    all_embeddings: list[np.ndarray] = []
    view_records: list[dict] = []
    video_infos: list[dict] = []

    decode_time_s = 0.0
    encode_time_s = 0.0
    unique_frames_sampled = 0

    global_batch_meta: list[dict] = []
    global_batch_imgs: list[Image.Image] = []
    tile_batch_meta: list[dict] = []
    tile_batch_imgs: list[Image.Image] = []

    disable_global_crop = not args.center_crop

    def flush_views(
        metas: list[dict],
        imgs: list[Image.Image],
        no_crop: bool,
    ) -> None:
        nonlocal encode_time_s
        if not imgs:
            return
        t_enc = time.perf_counter()
        embs = encoder.encode_images(
            imgs,
            batch_size=args.batch_size,
            disable_center_crop=no_crop,
        )
        encode_time_s += time.perf_counter() - t_enc
        all_embeddings.append(embs)
        for m in metas:
            view_records.append({"row": len(view_records), **m})
        metas.clear()
        imgs.clear()

    for vp in video_paths:
        frame_iter, vinfo = iter_sampled_frames(vp, target_fps=args.fps)
        t_dec_start = time.perf_counter()
        for rec, pil_img in frame_iter:
            decode_time_s += time.perf_counter() - t_dec_start
            unique_frames_sampled += 1
            views = crop_frame_views(pil_img, mode=args.tiling)
            base_meta = {
                "video_id": rec.video_id,
                "frame_idx": rec.frame_idx,
                "time_s": round(rec.time_s, 4),
            }
            for spec, view_img in views:
                meta = {**base_meta, **spec.to_dict()}
                if spec.scale == "global":
                    global_batch_meta.append(meta)
                    global_batch_imgs.append(view_img)
                    if len(global_batch_imgs) >= args.batch_size:
                        flush_views(global_batch_meta, global_batch_imgs, no_crop=disable_global_crop)
                else:
                    tile_batch_meta.append(meta)
                    tile_batch_imgs.append(view_img)
                    if len(tile_batch_imgs) >= args.batch_size:
                        flush_views(tile_batch_meta, tile_batch_imgs, no_crop=False)
            t_dec_start = time.perf_counter()
        decode_time_s += time.perf_counter() - t_dec_start
        video_infos.append(vinfo.to_dict())
        print(
            f"[index] {vinfo.video_id}: sampled {vinfo.frames_sampled} frames "
            f"({vinfo.frames_decoded} decoded, {vinfo.native_fps:.3f} fps, "
            f"{vinfo.width}x{vinfo.height}, duration={vinfo.duration_s:.2f}s, "
            f"max_ts_drift={vinfo.max_pos_msec_drift_s:.4f}s)"
        )

    flush_views(global_batch_meta, global_batch_imgs, no_crop=disable_global_crop)
    flush_views(tile_batch_meta, tile_batch_imgs, no_crop=False)

    if not all_embeddings:
        raise RuntimeError("No frames were extracted from any input video")

    emb_matrix = np.concatenate(all_embeddings, axis=0).astype(np.float32, copy=False)
    total_index_time_s = time.perf_counter() - t_total_start

    metadata = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "model_id": encoder.model_id,
        "model_revision": encoder.revision,
        "model_type": encoder.model_type,
        "embedding_dim": encoder.embedding_dim,
        "logit_scale": encoder.logit_scale,
        "logit_bias": encoder.logit_bias,
        "similarity_metric": "cosine",
        "score_meaning": (
            "Multi-view fused cosine similarity in [-1, 1]: "
            "global_weight * cos(query, full_frame) + (1 - global_weight) * max_tile cos(query, tile). "
            "Falls back to single-view cosine similarity when tiling is disabled."
        ),
        "default_global_weight": args.global_weight,
        "sampling": {
            "strategy": "uniform_fps",
            "target_fps": args.fps,
            "tiling_mode": args.tiling,
            "global_no_center_crop": disable_global_crop,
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
            "unique_frames_sampled": unique_frames_sampled,
            "total_views_indexed": int(emb_matrix.shape[0]),
            "views_per_frame_avg": round(emb_matrix.shape[0] / max(1, unique_frames_sampled), 2),
            "storage_dtype": args.dtype,
            "model_load_time_s": round(model_load_time_s, 4),
            "decode_time_s": round(decode_time_s, 4),
            "encode_time_s": round(encode_time_s, 4),
            "index_time_s": round(total_index_time_s, 4),
            "index_time_excl_model_load_s": round(total_index_time_s - model_load_time_s, 4),
        },
        "videos": video_infos,
        "frames": view_records,
    }

    size_bytes = save_index(out_dir, emb_matrix, metadata, dtype=args.dtype)
    print(
        f"[index] Saved {emb_matrix.shape[0]} views ({unique_frames_sampled} frames, "
        f"tiling={args.tiling}, dtype={args.dtype}, no_crop={disable_global_crop}) "
        f"x {emb_matrix.shape[1]} to {out_dir} ({size_bytes:,} bytes, "
        f"{total_index_time_s:.2f}s total, {total_index_time_s - model_load_time_s:.2f}s excl. load)"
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
            "tiling_mode": args.tiling,
            "global_no_center_crop": disable_global_crop,
            "default_global_weight": args.global_weight,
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
    global_weight = (
        args.global_weight
        if args.global_weight is not None
        else float(bundle.metadata.get("default_global_weight", 0.5))
    )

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
        global_weight=global_weight,
    )
    query_time_ms = (time.perf_counter() - t_query) * 1000.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")

    frame_groups = group_views_by_frame(bundle.metadata["frames"])
    total_time_s = time.perf_counter() - t_total_start
    print(
        f"[search] Answered {len(answers)} queries over {len(frame_groups)} frames "
        f"({bundle.embeddings.shape[0]} views, dtype={bundle.storage_dtype}, "
        f"global_weight={global_weight}) -> {out_path} "
        f"(query={query_time_ms:.1f}ms, total={total_time_s:.2f}s)"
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
        score_latencies_ms: list[float] = []

        for _ in range(args.benchmark_repeats):
            t0 = time.perf_counter()
            q_vec = encoder.encode_texts(texts)
            t1 = time.perf_counter()
            sim = q_vec @ bundle.embeddings.T
            _ = score_frames_multiview(
                sim,
                bundle.metadata["frames"],
                frame_groups,
                global_weight=global_weight,
            )
            t2 = time.perf_counter()
            batch_latencies_ms.append((t2 - t0) * 1000.0)
            score_latencies_ms.append((t2 - t1) * 1000.0)

        for _ in range(args.benchmark_repeats):
            for txt in texts:
                t0 = time.perf_counter()
                q_vec = encoder.encode_texts([txt])
                sim = q_vec @ bundle.embeddings.T
                _ = score_frames_multiview(
                    sim,
                    bundle.metadata["frames"],
                    frame_groups,
                    global_weight=global_weight,
                )
                single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        warm_stats = {
            "repeats": args.benchmark_repeats,
            "num_queries": len(texts),
            "batch_median_ms": round(statistics.median(batch_latencies_ms), 3),
            "batch_mean_ms": round(statistics.mean(batch_latencies_ms), 3),
            "batch_p95_ms": round(_percentile(batch_latencies_ms, 95), 3),
            "per_query_median_ms": round(statistics.median(single_latencies_ms), 3),
            "per_query_mean_ms": round(statistics.mean(single_latencies_ms), 3),
            "per_query_p95_ms": round(_percentile(single_latencies_ms, 95), 3),
            "score_and_fuse_batch_median_ms": round(statistics.median(score_latencies_ms), 4),
        }
        print(
            f"[search] Warm latency: single median={warm_stats['per_query_median_ms']:.2f}ms "
            f"(p95={warm_stats['per_query_p95_ms']:.2f}ms), "
            f"batch({len(texts)}) median={warm_stats['batch_median_ms']:.2f}ms "
            f"(score+fuse={warm_stats['score_and_fuse_batch_median_ms']:.4f}ms)"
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
            "storage_dtype": bundle.storage_dtype,
            "global_weight": global_weight,
            "index_size_bytes": bundle.size_bytes,
            "frames_searched": len(frame_groups),
            "views_searched": int(bundle.embeddings.shape[0]),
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

    p_idx = sub.add_parser("index", help="Sample frames/tiles and persist CLIP embeddings.")
    p_idx.add_argument("--videos", required=True, help="Directory containing input video files.")
    p_idx.add_argument("--out", required=True, help="Output directory for index files.")
    p_idx.add_argument("--fps", type=float, default=1.0, help="Uniform sampling rate (default: 1.0).")
    p_idx.add_argument("--batch-size", type=int, default=16, help="Image encoding batch size.")
    p_idx.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face CLIP model ID.")
    p_idx.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, mps.")
    p_idx.add_argument(
        "--tiling",
        default="tiles_3x2",
        choices=SUPPORTED_TILING_MODES,
        help="Multi-scale spatial tiling mode (default: tiles_3x2).",
    )
    p_idx.add_argument(
        "--dtype",
        default="float16",
        choices=("float16", "float32"),
        help="Embedding storage dtype on disk (default: float16).",
    )
    p_idx.add_argument(
        "--center-crop",
        action="store_true",
        help="Use CLIP's default CenterCrop on the global view (Stage 1 behavior).",
    )
    p_idx.add_argument(
        "--global-weight",
        type=float,
        default=0.5,
        help="Default fusion weight for global view vs max tile (default: 0.5).",
    )
    p_idx.add_argument("--metrics-out", default=None, help="Optional JSON file to record metrics.")
    p_idx.set_defaults(func=cmd_index)

    p_srch = sub.add_parser("search", help="Search a persisted index using queries.json.")
    p_srch.add_argument("--index", required=True, help="Directory containing saved index files.")
    p_srch.add_argument("--queries", required=True, help="Path to queries.json.")
    p_srch.add_argument("--out", required=True, help="Path to output answers.json.")
    p_srch.add_argument("--model", default=None, help="Override model ID (defaults to index metadata).")
    p_srch.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, mps.")
    p_srch.add_argument(
        "--global-weight",
        type=float,
        default=None,
        help="Override global vs max-tile fusion weight (0..1).",
    )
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
