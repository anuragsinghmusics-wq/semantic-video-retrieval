"""CLI entry point for semantic video retrieval (Stage 4 repeated search).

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

# Default calibrated threshold on 640x360 Q75 JPEG previews (selected strictly on CALIB split: band [-4.30, -3.60]).
DEFAULT_VLM_THRESHOLD = -3.95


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


def legacy_search(args: argparse.Namespace) -> None:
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
    raw_answers, diagnostics = rank_queries(
        queries=queries,
        query_embeddings=query_embs,
        frame_embeddings=bundle.embeddings,
        frames=bundle.metadata["frames"],
        top_k=args.top_k,
        global_weight=global_weight,
    )
    query_time_ms = (time.perf_counter() - t_query) * 1000.0
    frame_groups = group_views_by_frame(bundle.metadata["frames"])

    warm_stats: dict | None = None
    if args.benchmark_repeats > 0:
        _ = encoder.encode_texts(texts)
        batch_latencies_ms: list[float] = []
        single_latencies_ms: list[float] = []
        score_latencies_ms: list[float] = []
        for _ in range(args.benchmark_repeats):
            t0 = time.perf_counter()
            q_vec = encoder.encode_texts(texts)
            t1 = time.perf_counter()
            sim = q_vec @ bundle.embeddings.T
            _ = score_frames_multiview(sim, bundle.metadata["frames"], frame_groups, global_weight)
            t2 = time.perf_counter()
            batch_latencies_ms.append((t2 - t0) * 1000.0)
            score_latencies_ms.append((t2 - t1) * 1000.0)
        for _ in range(args.benchmark_repeats):
            for txt in texts:
                t0 = time.perf_counter()
                q_vec = encoder.encode_texts([txt])
                sim = q_vec @ bundle.embeddings.T
                _ = score_frames_multiview(sim, bundle.metadata["frames"], frame_groups, global_weight)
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
        verifier = SmolVLMVerifier(model_id=args.vlm_model, device=args.device)
        vlm_load_s = time.perf_counter() - t_vlm_load

        vlm_latencies_ms: list[float] = []
        final_answers = []
        rejected = 0
        for q, raw_a, diag in zip(queries, raw_answers, diagnostics):
            frame_idx = int(diag["top_k"][0]["frame_idx"])
            prev_path = previews_dir / preview_filename(raw_a["video_id"], frame_idx)
            if not prev_path.exists():
                raise FileNotFoundError(f"Missing preview frame for verification: {prev_path}")
            img = Image.open(prev_path).convert("RGB")
            t_v0 = time.perf_counter()
            logodds = verifier.score_match(img, q["text"])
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

        verify_stats = {
            "method": "smolvlm_yesno_logodds",
            "vlm_model": verifier.model_id,
            "vlm_revision": verifier.revision,
            "threshold": args.vlm_threshold,
            "vlm_load_time_s": round(vlm_load_s, 4),
            "per_query_verify_median_ms": round(statistics.median(vlm_latencies_ms), 2),
            "per_query_verify_p95_ms": round(_percentile(vlm_latencies_ms, 95), 2),
            "total_verify_s": round(sum(vlm_latencies_ms) / 1000.0, 4),
            "found_count": len(final_answers) - rejected,
            "rejected_count": rejected,
        }
        print(
            f"[verify] SmolVLM-256M threshold={args.vlm_threshold}: "
            f"{verify_stats['found_count']} FOUND, {rejected} NOT_FOUND "
            f"(median={verify_stats['per_query_verify_median_ms']:.0f}ms/query, "
            f"total={verify_stats['total_verify_s']:.2f}s)"
        )
    else:
        model_rev = encoder.revision
        dev_str = str(encoder.device)
        verify_stats = {"method": "none", "found_count": len(final_answers), "rejected_count": 0}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_answers, indent=2), encoding="utf-8")

    total_time_s = time.perf_counter() - t_total_start
    print(
        f"[search] Answered {len(final_answers)} queries over {len(frame_groups)} frames "
        f"({bundle.embeddings.shape[0]} unique / {len(bundle.metadata['frames'])} mapped views, "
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
            "index_size_bytes": bundle.size_bytes,
            "frames_searched": len(frame_groups),
            "unique_embeddings_searched": int(bundle.embeddings.shape[0]),
            "views_mapped": len(bundle.metadata["frames"]),
            "num_queries": len(final_answers),
            "index_load_time_s": round(index_load_time_s, 4),
            "model_load_time_s": round(model_load_time_s, 4),
            "first_pass_retrieval_ms": round(query_time_ms, 3),
            "total_search_process_s": round(total_time_s, 4),
            "warm_retrieval_latency": warm_stats,
            "verification": verify_stats,
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def cmd_search(args):
    if args.verifier in ("vlm", "none"):
        return legacy_search(args)
    from src.temporal import Search
    start = time.perf_counter()
    nt = _configure_threads(args.threads)
    queries = validate_queries(json.loads(Path(args.queries).read_text(encoding="utf-8-sig")))
    bundle = load_index(Path(args.index))
    encoder = ClipEncoder(args.model or bundle.metadata["model_id"], args.device)
    engine = Search(bundle, encoder, args.global_weight, not args.no_text_cache)

    def sync():
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        elif encoder.device.type == "mps":
            torch.mps.synchronize()

    sync()
    ready = time.perf_counter()
    timings, answers, details = [], [], []
    for p in range(1 + args.benchmark_repeats):
        for i, q in enumerate(queries):
            sync()
            t = time.perf_counter()
            answer, trace = engine.query(q)
            sync()
            end = time.perf_counter()
            if p == 0:
                if i == 0:
                    cold = end - start
                answers.append(answer)
                details.append(trace)
            else:
                if answer != answers[i]:
                    raise RuntimeError("Repeated answer changed for " + q["id"])
                timings.append(round((end-t)*1000, 5))
    metrics = dict(device=str(encoder.device), threads=nt, index_bytes=bundle.size_bytes,
                   frames=len(engine.frames), cold_to_first_s=cold, setup_s=ready-start,
                   text_cache=engine.encode.cache_info()._asdict(), warmup_passes=1,
                   passes=args.benchmark_repeats, query_order=[q["id"] for q in queries],
                   individual_ms=timings, torch=torch.__version__, platform=platform.platform())
    if timings:
        metrics.update(median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings,95)))
    for path, data in [(args.out, answers), (args.metrics_out, metrics), (args.diagnostics_out, details)]:
        if path:
            Path(path).parent.mkdir(exist_ok=True, parents=True)
            Path(path).write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print(len(answers), "answers", metrics.get("median_ms"), metrics.get("p95_ms"))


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

    p_srch = sub.add_parser("search", help="Search a persisted index and reject absent queries.")
    p_srch.add_argument("--index", required=True)
    p_srch.add_argument("--queries", required=True)
    p_srch.add_argument("--out", required=True)
    p_srch.add_argument("--model", default=None)
    p_srch.add_argument("--device", default="auto")
    p_srch.add_argument("--threads", type=int, default=None)
    p_srch.add_argument("--global-weight", type=float, default=None)
    p_srch.add_argument("--top-k", type=int, default=5)
    p_srch.add_argument("--verifier", default="auto", choices=("auto", "vlm", "none"))
    p_srch.add_argument("--vlm-model", default=DEFAULT_VLM_ID)
    p_srch.add_argument("--vlm-threshold", type=float, default=DEFAULT_VLM_THRESHOLD)
    p_srch.add_argument("--diagnostics-out", default=None)
    p_srch.add_argument("--metrics-out", default=None)
    p_srch.add_argument("--benchmark-repeats", type=int, default=0)
    p_srch.add_argument("--no-text-cache", action="store_true")
    p_srch.set_defaults(func=cmd_search)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

