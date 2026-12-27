"""CLI entry point for semantic video retrieval (Stage 4: Temporal + Verified + Optimized).

Required commands (unchanged from Checkpoint 1):
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import transformers
from PIL import Image

from src.adaptive_cache import AdaptiveTileCache
from src.encoder import DEFAULT_MODEL_ID, ClipEncoder
from src.index_store import INDEX_SCHEMA_VERSION, load_index, save_index
from src.retrieval import group_views_by_frame, rank_queries, score_frames_multiview, validate_queries
from src.temporal import group_frame_indices_by_video, parse_temporal_query, score_temporal_query
from src.tiling import SUPPORTED_TILING_MODES, crop_frame_views
from src.verifier import (
    DEFAULT_VLM_ID,
    PREVIEWS_DIRNAME,
    SmolVLMVerifier,
    decide_status,
    format_answer_item,
    preview_filename,
    save_preview_image,
)
from src.video_io import iter_sampled_frames, list_videos

# Default calibrated threshold on 640x360 Q75 JPEG previews (selected strictly on Stage 3 CALIB split).
DEFAULT_VLM_THRESHOLD = -3.95
DEFAULT_TEMPORAL_ALPHA = 0.20
DEFAULT_TEMPORAL_MIN_GAP_S = 1.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _default_physical_threads() -> int:
    phys = psutil.cpu_count(logical=False)
    if phys and phys >= 1:
        return int(phys)
    return max(1, (psutil.cpu_count(logical=True) or 2) // 2)


def _configure_threads(requested: int | None) -> int:
    nt = requested if (requested is not None and requested > 0) else _default_physical_threads()
    torch.set_num_threads(nt)
    return nt


def cmd_index(args: argparse.Namespace) -> None:
    videos_dir = Path(args.videos)
    out_dir = Path(args.out)
    previews_dir = out_dir / PREVIEWS_DIRNAME
    video_paths = list_videos(videos_dir)
    num_threads = _configure_threads(args.threads)

    t_total_start = time.perf_counter()

    t_model_start = time.perf_counter()
    encoder = ClipEncoder(model_id=args.model, device=args.device)
    model_load_time_s = time.perf_counter() - t_model_start

    cache = (
        AdaptiveTileCache(
            mean_thresh=args.cache_mean_thresh,
            block_thresh=args.cache_block_thresh,
        )
        if args.adaptive_cache
        else None
    )

    unique_embeddings: list[np.ndarray] = []
    next_emb_row = 0
    view_records: list[dict] = []
    video_infos: list[dict] = []

    decode_time_s = 0.0
    encode_time_s = 0.0
    cache_check_time_s = 0.0
    preview_time_s = 0.0
    unique_frames_sampled = 0
    previews_saved = 0

    global_batch_items: list[tuple[int, str, str, object, Image.Image]] = []
    tile_batch_items: list[tuple[int, str, str, object, Image.Image]] = []
    disable_global_crop = not args.center_crop

    def flush_items(
        items: list[tuple[int, str, str, object, Image.Image]],
        no_crop: bool,
    ) -> None:
        nonlocal encode_time_s
        if not items:
            return
        imgs = [it[4] for it in items]
        t_enc = time.perf_counter()
        embs = encoder.encode_images(
            imgs,
            batch_size=args.batch_size,
            disable_center_crop=no_crop,
        )
        encode_time_s += time.perf_counter() - t_enc
        for (assigned_row, _, _, _, _), vec in zip(items, embs):
            unique_embeddings[assigned_row] = vec
        items.clear()

    for vp in video_paths:
        frame_iter, vinfo = iter_sampled_frames(vp, target_fps=args.fps)
        t_dec_start = time.perf_counter()
        for rec, pil_img in frame_iter:
            decode_time_s += time.perf_counter() - t_dec_start
            unique_frames_sampled += 1

            if args.save_previews:
                t_p = time.perf_counter()
                save_preview_image(
                    pil_img,
                    previews_dir=previews_dir,
                    video_id=rec.video_id,
                    frame_idx=rec.frame_idx,
                    max_width=args.preview_width,
                    quality=75,
                )
                preview_time_s += time.perf_counter() - t_p
                previews_saved += 1

            views = crop_frame_views(pil_img, mode=args.tiling)
            base_meta = {
                "video_id": rec.video_id,
                "frame_idx": rec.frame_idx,
                "time_s": round(rec.time_s, 4),
            }
            for spec, view_img in views:
                reused_row = None
                thumb = None
                if cache is not None:
                    t_c = time.perf_counter()
                    reused_row, thumb = cache.check(rec.video_id, spec.tile_id, view_img)
                    cache_check_time_s += time.perf_counter() - t_c

                if reused_row is not None:
                    emb_row = reused_row
                else:
                    emb_row = next_emb_row
                    next_emb_row += 1
                    unique_embeddings.append(np.empty(encoder.embedding_dim, dtype=np.float32))
                    if cache is not None and thumb is not None:
                        cache.update(rec.video_id, spec.tile_id, thumb, emb_row)
                    entry = (emb_row, rec.video_id, spec.tile_id, thumb, view_img)
                    if spec.scale == "global":
                        global_batch_items.append(entry)
                        if len(global_batch_items) >= args.batch_size:
                            flush_items(global_batch_items, no_crop=disable_global_crop)
                    else:
                        tile_batch_items.append(entry)
                        if len(tile_batch_items) >= args.batch_size:
                            flush_items(tile_batch_items, no_crop=False)

                view_records.append(
                    {
                        "row": len(view_records),
                        "emb_row": emb_row,
                        **base_meta,
                        **spec.to_dict(),
                    }
                )
            t_dec_start = time.perf_counter()
        decode_time_s += time.perf_counter() - t_dec_start
        video_infos.append(vinfo.to_dict())
        print(
            f"[index] {vinfo.video_id}: sampled {vinfo.frames_sampled} frames "
            f"({vinfo.frames_decoded} decoded, {vinfo.native_fps:.3f} fps, "
            f"{vinfo.width}x{vinfo.height}, duration={vinfo.duration_s:.2f}s, "
            f"max_ts_drift={vinfo.max_pos_msec_drift_s:.4f}s)"
        )

    flush_items(global_batch_items, no_crop=disable_global_crop)
    flush_items(tile_batch_items, no_crop=False)

    if not unique_embeddings:
        raise RuntimeError("No frames were extracted from any input video")

    emb_matrix = np.stack(unique_embeddings, axis=0).astype(np.float32, copy=False)
    total_index_time_s = time.perf_counter() - t_total_start
    cache_stats = cache.stats.to_dict() if cache is not None else None
    peak_rss_mb = round(psutil.Process().memory_info().rss / 1e6, 1)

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
        "previews": {
            "enabled": bool(args.save_previews),
            "dir": PREVIEWS_DIRNAME if args.save_previews else None,
            "count": previews_saved,
            "max_width": args.preview_width if args.save_previews else None,
            "jpeg_quality": 75 if args.save_previews else None,
        },
        "sampling": {
            "strategy": "uniform_fps",
            "target_fps": args.fps,
            "tiling_mode": args.tiling,
            "global_no_center_crop": disable_global_crop,
            "adaptive_cache": (
                {
                    "enabled": True,
                    "mean_thresh": args.cache_mean_thresh,
                    "block_thresh": args.cache_block_thresh,
                    **cache_stats,
                }
                if cache_stats is not None
                else {"enabled": False}
            ),
            "method": "single-pass sequential cv2.VideoCapture grab/retrieve",
            "timestamp_source": "CAP_PROP_POS_MSEC when valid and monotonic; else frame_idx / native_fps",
        },
        "environment": {
            "device": str(encoder.device),
            "num_threads": num_threads,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "opencv_version": cv2.__version__,
        },
        "stats": {
            "num_videos": len(video_infos),
            "unique_frames_sampled": unique_frames_sampled,
            "total_views_mapped": len(view_records),
            "unique_embeddings_encoded": int(emb_matrix.shape[0]),
            "views_per_frame_avg": round(len(view_records) / max(1, unique_frames_sampled), 2),
            "storage_dtype": args.dtype,
            "model_load_time_s": round(model_load_time_s, 4),
            "decode_time_s": round(decode_time_s, 4),
            "preview_time_s": round(preview_time_s, 4),
            "cache_check_time_s": round(cache_check_time_s, 4),
            "encode_time_s": round(encode_time_s, 4),
            "index_time_s": round(total_index_time_s, 4),
            "index_time_excl_model_load_s": round(total_index_time_s - model_load_time_s, 4),
            "rss_end_mb": peak_rss_mb,
        },
        "videos": video_infos,
        "frames": view_records,
    }

    size_bytes = save_index(out_dir, emb_matrix, metadata, dtype=args.dtype)
    emb_meta_bytes = (out_dir / "embeddings.npy").stat().st_size + (out_dir / "metadata.json").stat().st_size
    reuse_msg = f", reused={cache_stats['reused_views']} ({cache_stats['reuse_ratio']*100:.1f}%)" if cache_stats else ""
    print(
        f"[index] Saved {emb_matrix.shape[0]} unique / {len(view_records)} mapped views "
        f"({unique_frames_sampled} frames, previews={previews_saved}, tiling={args.tiling}, "
        f"dtype={args.dtype}, threads={num_threads}{reuse_msg}) to {out_dir} "
        f"(vectors+meta={emb_meta_bytes:,} B, total={size_bytes:,} B, {total_index_time_s:.2f}s)"
    )

    if args.metrics_out:
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        existing["index"] = {
            **metadata["stats"],
            "adaptive_cache": cache_stats,
            "vector_plus_meta_bytes": emb_meta_bytes,
            "index_size_bytes": size_bytes,
            "previews_saved": previews_saved,
            "model_id": encoder.model_id,
            "model_revision": encoder.revision,
            "embedding_dim": encoder.embedding_dim,
            "device": str(encoder.device),
            "num_threads": num_threads,
            "target_fps": args.fps,
            "tiling_mode": args.tiling,
            "global_no_center_crop": disable_global_crop,
            "default_global_weight": args.global_weight,
            "videos": video_infos,
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def _retrieve_all_queries(
    queries: list[dict[str, str]],
    encoder: ClipEncoder,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    frame_groups: list[dict],
    by_video: dict[str, list[int]],
    top_k: int,
    global_weight: float,
    use_temporal: bool,
    temporal_alpha: float,
    temporal_min_gap_s: float,
) -> tuple[list[dict], list[dict], list[float]]:
    """Run Phase-1 retrieval for every query, returning per-query retrieval timings (ms)."""
    texts = [q["text"] for q in queries]
    raw_answers, diagnostics = rank_queries(
        queries=queries,
        query_embeddings=encoder.encode_texts(texts),
        frame_embeddings=frame_embeddings,
        frames=frames,
        top_k=top_k,
        global_weight=global_weight,
    )
    # Approximate batch share per query for non-temporal queries; exact timed for temporal overrides.
    per_query_ms: list[float] = [0.0] * len(queries)

    if use_temporal:
        for idx, q in enumerate(queries):
            spec = parse_temporal_query(q["text"])
            if spec.relation == "none":
                continue
            t0 = time.perf_counter()
            t_ans, t_diag = score_temporal_query(
                spec=spec,
                encoder=encoder,
                frame_embeddings=frame_embeddings,
                frames=frames,
                frame_groups=frame_groups,
                by_video=by_video,
                global_weight=global_weight,
                alpha=temporal_alpha,
                min_gap_s=temporal_min_gap_s,
                top_k=top_k,
            )
            per_query_ms[idx] = (time.perf_counter() - t0) * 1000.0
            t_ans["id"] = q["id"]
            t_diag["id"] = q["id"]
            t_diag["text"] = q["text"]
            t_diag["best"]["id"] = q["id"]
            raw_answers[idx] = t_ans
            diagnostics[idx] = t_diag

    return raw_answers, diagnostics, per_query_ms


def _retrieve_single_query_timed(
    q: dict[str, str],
    encoder: ClipEncoder,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    frame_groups: list[dict],
    by_video: dict[str, list[int]],
    top_k: int,
    global_weight: float,
    use_temporal: bool,
    temporal_alpha: float,
    temporal_min_gap_s: float,
) -> tuple[dict, dict, float]:
    """Run and time Phase-1 retrieval for one query individually (no text/result cache)."""
    t0 = time.perf_counter()
    spec = parse_temporal_query(q["text"]) if use_temporal else None
    if spec is not None and spec.relation != "none":
        ans, diag = score_temporal_query(
            spec=spec,
            encoder=encoder,
            frame_embeddings=frame_embeddings,
            frames=frames,
            frame_groups=frame_groups,
            by_video=by_video,
            global_weight=global_weight,
            alpha=temporal_alpha,
            min_gap_s=temporal_min_gap_s,
            top_k=top_k,
        )
        ans["id"] = q["id"]
        diag["id"] = q["id"]
        diag["text"] = q["text"]
        diag["best"]["id"] = q["id"]
    else:
        q_vec = encoder.encode_texts([q["text"]])
        ans_list, diag_list = rank_queries(
            queries=[q],
            query_embeddings=q_vec,
            frame_embeddings=frame_embeddings,
            frames=frames,
            top_k=top_k,
            global_weight=global_weight,
        )
        ans, diag = ans_list[0], diag_list[0]
    return ans, diag, (time.perf_counter() - t0) * 1000.0


def cmd_search(args: argparse.Namespace) -> None:
    index_dir = Path(args.index)
    queries_path = Path(args.queries)
    out_path = Path(args.out)
    num_threads = _configure_threads(args.threads)

    t_total_start = time.perf_counter()

    t_load_idx = time.perf_counter()
    bundle = load_index(index_dir)
    index_load_time_s = time.perf_counter() - t_load_idx

    raw_queries = json.loads(queries_path.read_text(encoding="utf-8"))
    queries = validate_queries(raw_queries)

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

    frames = bundle.metadata["frames"]
    frame_groups = group_views_by_frame(frames)
    by_video = group_frame_indices_by_video(frame_groups)

    t_query = time.perf_counter()
    raw_answers, diagnostics, _ = _retrieve_all_queries(
        queries=queries,
        encoder=encoder,
        frame_embeddings=bundle.embeddings,
        frames=frames,
        frame_groups=frame_groups,
        by_video=by_video,
        top_k=args.top_k,
        global_weight=global_weight,
        use_temporal=args.temporal,
        temporal_alpha=args.temporal_alpha,
        temporal_min_gap_s=args.temporal_min_gap,
    )
    query_time_ms = (time.perf_counter() - t_query) * 1000.0
    temporal_count = sum(1 for d in diagnostics if "temporal" in d)

    # Phase 2: Optional pixel-level negative-query verification (SmolVLM-256M Yes/No log-odds).
    previews_dir = index_dir / PREVIEWS_DIRNAME
    use_verifier = args.verifier
    if use_verifier == "auto":
        use_verifier = "vlm" if (previews_dir.exists() and any(previews_dir.glob("*.jpg"))) else "none"
        if use_verifier == "none":
            print(
                f"[search] Note: no '{PREVIEWS_DIRNAME}/' in {index_dir}; "
                "falling back to --verifier none (legacy index compatibility)."
            )

    verify_stats: dict | None = None
    final_answers = raw_answers
    vlm_load_s = 0.0
    if use_verifier == "vlm":
        if not previews_dir.exists():
            raise FileNotFoundError(
                f"--verifier vlm requires preview JPEGs in {previews_dir}. "
                "Re-run 'python main.py index' (default saves previews) or pass --verifier none."
            )
        # Free Phase-1 retrieval model before loading VLM to keep peak RAM low.
        del encoder.model, encoder
        gc.collect()

        t_vlm_load = time.perf_counter()
        verifier = SmolVLMVerifier(
            model_id=args.vlm_model,
            device=args.device,
            enable_vision_cache=args.vlm_vision_cache,
            vision_cache_max_items=args.vlm_cache_max_items,
        )
        vlm_load_s = time.perf_counter() - t_vlm_load

        vlm_latencies_ms: list[float] = []
        final_answers = []
        rejected = 0
        for q, raw_a, diag in zip(queries, raw_answers, diagnostics):
            frame_idx = int(diag["top_k"][0]["frame_idx"])
            prev_path = previews_dir / preview_filename(raw_a["video_id"], frame_idx)
            if not prev_path.exists():
                raise FileNotFoundError(f"Missing preview frame for verification: {prev_path}")
            with Image.open(prev_path) as raw_im:
                img = raw_im.convert("RGB")
            cache_key = (raw_a["video_id"], frame_idx)
            t_v0 = time.perf_counter()
            logodds = verifier.score_match(img, q["text"], cache_key=cache_key)
            dt_ms = (time.perf_counter() - t_v0) * 1000.0
            vlm_latencies_ms.append(dt_ms)

            status = decide_status(logodds, args.vlm_threshold)
            if status == "NOT_FOUND":
                rejected += 1
            final_answers.append(
                format_answer_item(
                    query_id=q["id"],
                    status=status,
                    video_id=raw_a["video_id"],
                    time_s=raw_a["time_s"],
                    score=raw_a["score"],
                )
            )
            diag["verification"] = {
                "method": "smolvlm_yesno_logodds",
                "vlm_model": verifier.model_id,
                "vlm_revision": verifier.revision,
                "threshold": args.vlm_threshold,
                "logodds": round(logodds, 4),
                "decision": status,
                "verify_ms": round(dt_ms, 1),
            }

        cache_info = verifier.vision_cache.stats()
        verify_stats = {
            "method": "smolvlm_yesno_logodds",
            "vlm_model": verifier.model_id,
            "vlm_revision": verifier.revision,
            "threshold": args.vlm_threshold,
            "vlm_load_time_s": round(vlm_load_s, 4),
            "per_query_verify_median_ms": round(statistics.median(vlm_latencies_ms), 2),
            "per_query_verify_p95_ms": round(_percentile(vlm_latencies_ms, 95), 2),
            "total_verify_s": round(sum(vlm_latencies_ms) / 1000.0, 4),
            "vision_cache": cache_info,
            "found_count": len(final_answers) - rejected,
            "rejected_count": rejected,
        }
        print(
            f"[verify] SmolVLM-256M threshold={args.vlm_threshold} "
            f"(vision_cache={args.vlm_vision_cache}, hits={cache_info['hits']}, misses={cache_info['misses']}): "
            f"{verify_stats['found_count']} FOUND, {rejected} NOT_FOUND "
            f"(median={verify_stats['per_query_verify_median_ms']:.0f}ms/query, "
            f"total={verify_stats['total_verify_s']:.2f}s)"
        )
    else:
        verify_stats = {"method": "none", "found_count": len(final_answers), "rejected_count": 0}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_answers, indent=2), encoding="utf-8")

    total_time_s = time.perf_counter() - t_total_start
    print(
        f"[search] Answered {len(final_answers)} queries ({temporal_count} temporal) over "
        f"{len(frame_groups)} frames ({bundle.embeddings.shape[0]} unique / {len(frames)} mapped views, "
        f"verifier={use_verifier}) -> {out_path} (retrieval={query_time_ms:.1f}ms, total={total_time_s:.2f}s)"
    )

    if args.diagnostics_out:
        diag_path = Path(args.diagnostics_out)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    if args.metrics_out:
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        existing["search"] = {
            "model_id": model_id,
            "device": str(args.device),
            "num_threads": num_threads,
            "storage_dtype": bundle.storage_dtype,
            "global_weight": global_weight,
            "temporal_enabled": bool(args.temporal),
            "temporal_alpha": args.temporal_alpha,
            "temporal_min_gap_s": args.temporal_min_gap,
            "temporal_queries_parsed": temporal_count,
            "index_size_bytes": bundle.size_bytes,
            "frames_searched": len(frame_groups),
            "unique_embeddings_searched": int(bundle.embeddings.shape[0]),
            "views_mapped": len(frames),
            "num_queries": len(final_answers),
            "index_load_time_s": round(index_load_time_s, 4),
            "model_load_time_s": round(model_load_time_s, 4),
            "first_pass_retrieval_ms": round(query_time_ms, 3),
            "total_search_process_s": round(total_time_s, 4),
            "verification": verify_stats,
            "peak_rss_mb": round(psutil.Process().memory_info().rss / 1e6, 1),
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Semantic video retrieval CLI (index once, search separately)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Sample frames/tiles and persist embeddings + previews.")
    p_idx.add_argument("--videos", required=True, help="Directory containing input video files.")
    p_idx.add_argument("--out", required=True, help="Output directory for index files.")
    p_idx.add_argument("--fps", type=float, default=1.0, help="Uniform sampling rate (default: 1.0).")
    p_idx.add_argument("--batch-size", type=int, default=16, help="Image encoding batch size.")
    p_idx.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID.")
    p_idx.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, mps.")
    p_idx.add_argument("--threads", type=int, default=None, help="CPU threads (default: physical core count).")
    p_idx.add_argument("--tiling", default="tiles_3x2", choices=SUPPORTED_TILING_MODES)
    p_idx.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    p_idx.add_argument("--center-crop", action="store_true")
    p_idx.add_argument("--global-weight", type=float, default=0.5)
    p_idx.add_argument("--no-adaptive-cache", dest="adaptive_cache", action="store_false")
    p_idx.set_defaults(adaptive_cache=True)
    p_idx.add_argument("--cache-mean-thresh", type=float, default=1.5)
    p_idx.add_argument("--cache-block-thresh", type=float, default=6.0)
    p_idx.add_argument("--no-previews", dest="save_previews", action="store_false")
    p_idx.set_defaults(save_previews=True)
    p_idx.add_argument("--preview-width", type=int, default=640)
    p_idx.add_argument("--metrics-out", default=None)
    p_idx.set_defaults(func=cmd_index)

    p_srch = sub.add_parser("search", help="Search a persisted index, verify, and handle temporal order.")
    p_srch.add_argument("--index", required=True)
    p_srch.add_argument("--queries", required=True)
    p_srch.add_argument("--out", required=True)
    p_srch.add_argument("--model", default=None)
    p_srch.add_argument("--device", default="auto")
    p_srch.add_argument("--threads", type=int, default=None)
    p_srch.add_argument("--global-weight", type=float, default=None)
    p_srch.add_argument("--top-k", type=int, default=5)
    p_srch.add_argument("--no-temporal", dest="temporal", action="store_false")
    p_srch.set_defaults(temporal=True)
    p_srch.add_argument("--temporal-alpha", type=float, default=DEFAULT_TEMPORAL_ALPHA)
    p_srch.add_argument("--temporal-min-gap", type=float, default=DEFAULT_TEMPORAL_MIN_GAP_S)
    p_srch.add_argument("--verifier", default="auto", choices=("auto", "vlm", "none"))
    p_srch.add_argument("--vlm-model", default=DEFAULT_VLM_ID)
    p_srch.add_argument("--vlm-threshold", type=float, default=DEFAULT_VLM_THRESHOLD)
    p_srch.add_argument("--no-vlm-vision-cache", dest="vlm_vision_cache", action="store_false")
    p_srch.set_defaults(vlm_vision_cache=True)
    p_srch.add_argument("--vlm-cache-max-items", type=int, default=256)
    p_srch.add_argument("--diagnostics-out", default=None)
    p_srch.add_argument("--metrics-out", default=None)
    p_srch.add_argument("--benchmark-repeats", type=int, default=0)
    p_srch.set_defaults(func=cmd_search)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
