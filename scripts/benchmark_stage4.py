"""Controlled Stage 4 repeated-search benchmark: baseline (no vision cache) vs final (vision cache).

Measures identically on the same machine, threads, index, preview resolution, and Q01-Q24 query list:
  - Cold start (separate fresh subprocess of `main.py search`, pass 0 from scratch).
  - Phase-1 retrieval (SigLIP text encode + cosine matmul + temporal scoring, fresh every pass).
  - Phase-2 verification (SmolVLM-256M Yes/No log-odds, fresh LM pass every query).
  - 1 warm-up pass followed by 3 timed warm passes (72 individual query timings per arm).
  - Parity audit: max |logodds_final - logodds_baseline| and decision flips across all 24 queries.

Caching disclosure:
  - Final arm caches ONLY frame-keyed SmolVLM projected visual tokens `(video_id, frame_idx)`
    as FP16 `[1, 64, 576]` (73.7 KB/frame). Query text embeddings, cosine scoring, temporal
    scoring, and SmolVLM language-model forward passes are NEVER cached.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.encoder import ClipEncoder
from src.index_store import load_index
from src.retrieval import group_views_by_frame, rank_queries, validate_queries
from src.temporal import group_frame_indices_by_video, parse_temporal_query, score_temporal_query
from src.verifier import (
    DEFAULT_VLM_ID,
    PREVIEWS_DIRNAME,
    SmolVLMVerifier,
    decide_status,
    preview_filename,
)


def _pct(vals: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p)) if vals else 0.0


def _stats(vals: list[float]) -> dict:
    return {
        "n": len(vals),
        "median_ms": round(statistics.median(vals), 2),
        "mean_ms": round(statistics.mean(vals), 2),
        "p95_ms": round(_pct(vals, 95), 2),
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


def _run_cold_subprocess(
    index_dir: Path,
    queries_path: Path,
    out_answers: Path,
    out_metrics: Path,
    out_diag: Path,
    extra_flags: list[str],
    threads: int,
) -> dict:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "main.py"),
        "search",
        "--index",
        str(index_dir),
        "--queries",
        str(queries_path),
        "--out",
        str(out_answers),
        "--diagnostics-out",
        str(out_diag),
        "--metrics-out",
        str(out_metrics),
        "--threads",
        str(threads),
        *extra_flags,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    metrics = json.loads(out_metrics.read_text(encoding="utf-8"))["search"]
    metrics["subprocess_wall_s"] = round(wall_s, 4)
    print(f"  [cold subprocess] wall={wall_s:.2f}s | {proc.stdout.strip().splitlines()[-1]}")
    return metrics


def _benchmark_warm_retrieval(
    index_dir: Path,
    queries: list[dict[str, str]],
    threads: int,
    warm_passes: int,
    temporal: bool,
    temporal_alpha: float,
    temporal_min_gap: float,
) -> tuple[list[dict], list[dict], list[list[float]]]:
    torch.set_num_threads(threads)
    bundle = load_index(index_dir)
    frames = bundle.metadata["frames"]
    fgs = group_views_by_frame(frames)
    by_vid = group_frame_indices_by_video(fgs)
    gw = float(bundle.metadata.get("default_global_weight", 0.5))
    enc = ClipEncoder(model_id=bundle.metadata["model_id"], device="cpu")

    def run_pass() -> tuple[list[dict], list[dict], list[float]]:
        ans_out: list[dict] = []
        diag_out: list[dict] = []
        times_ms: list[float] = []
        for q in queries:
            t0 = time.perf_counter()
            spec = parse_temporal_query(q["text"]) if temporal else None
            if spec is not None and spec.relation != "none":
                a, d = score_temporal_query(
                    spec=spec,
                    encoder=enc,
                    frame_embeddings=bundle.embeddings,
                    frames=frames,
                    frame_groups=fgs,
                    by_video=by_vid,
                    global_weight=gw,
                    alpha=temporal_alpha,
                    min_gap_s=temporal_min_gap,
                    top_k=5,
                )
                a["id"] = q["id"]
                d["id"] = q["id"]
                d["text"] = q["text"]
                d["best"]["id"] = q["id"]
            else:
                qv = enc.encode_texts([q["text"]])
                al, dl = rank_queries(
                    queries=[q],
                    query_embeddings=qv,
                    frame_embeddings=bundle.embeddings,
                    frames=frames,
                    top_k=5,
                    global_weight=gw,
                )
                a, d = al[0], dl[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            ans_out.append(a)
            diag_out.append(d)
        return ans_out, diag_out, times_ms

    # 1 warm-up pass (populates OS/torch buffers, discarded from warm stats)
    final_ans, final_diag, _ = run_pass()
    pass_times: list[list[float]] = []
    for p in range(warm_passes):
        _, _, tms = run_pass()
        pass_times.append(tms)
        print(f"  [retrieval warm pass {p + 1}/{warm_passes}] sum={sum(tms)/1000:.2f}s median={statistics.median(tms):.1f}ms")

    del enc.model, enc
    gc.collect()
    return final_ans, final_diag, pass_times


def _benchmark_warm_verify(
    index_dir: Path,
    queries: list[dict[str, str]],
    diagnostics: list[dict],
    threads: int,
    warm_passes: int,
    enable_vision_cache: bool,
    threshold: float,
) -> tuple[dict[str, float], list[list[float]], dict, float]:
    torch.set_num_threads(threads)
    previews_dir = index_dir / PREVIEWS_DIRNAME
    vlm = SmolVLMVerifier(
        model_id=DEFAULT_VLM_ID,
        device="cpu",
        enable_vision_cache=enable_vision_cache,
        vision_cache_max_items=256,
    )

    def run_pass() -> tuple[dict[str, float], list[float]]:
        scores: dict[str, float] = {}
        times_ms: list[float] = []
        for q, d in zip(queries, diagnostics):
            vid = d["top_k"][0]["video_id"]
            fidx = int(d["top_k"][0]["frame_idx"])
            prev_path = previews_dir / preview_filename(vid, fidx)
            with Image.open(prev_path) as raw_im:
                img = raw_im.convert("RGB")
            t0 = time.perf_counter()
            lo = vlm.score_match(img, q["text"], cache_key=(vid, fidx))
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            scores[q["id"]] = lo
        return scores, times_ms

    # 1 warm-up pass (for cached arm, populates frame visual-token cache honestly disclosed)
    last_scores, warmup_ms = run_pass()
    print(
        f"  [verify warm-up cache={enable_vision_cache}] "
        f"sum={sum(warmup_ms)/1000:.2f}s median={statistics.median(warmup_ms):.1f}ms "
        f"cache={vlm.vision_cache.stats()}"
    )

    # Reset counters? Keep cumulative so we report warm-pass hits explicitly by delta!
    stats_before = vlm.vision_cache.stats()
    pass_times: list[list[float]] = []
    for p in range(warm_passes):
        last_scores, tms = run_pass()
        pass_times.append(tms)
        print(
            f"  [verify warm pass {p + 1}/{warm_passes} cache={enable_vision_cache}] "
            f"sum={sum(tms)/1000:.2f}s median={statistics.median(tms):.1f}ms"
        )
    stats_after = vlm.vision_cache.stats()
    warm_cache_delta = {
        "enabled": enable_vision_cache,
        "entries": stats_after["entries"],
        "bytes_cached": stats_after["bytes_cached"],
        "warmup_hits": stats_before["hits"],
        "warmup_misses": stats_before["misses"],
        "warm_passes_hits": stats_after["hits"] - stats_before["hits"],
        "warm_passes_misses": stats_after["misses"] - stats_before["misses"],
    }
    rss_mb = round(psutil.Process().memory_info().rss / 1e6, 1)
    del vlm.model, vlm
    gc.collect()
    return last_scores, pass_times, warm_cache_delta, rss_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warm-passes", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=-3.95)
    parser.add_argument("--temporal-alpha", type=float, default=0.20)
    parser.add_argument("--temporal-min-gap", type=float, default=1.0)
    args = parser.parse_args()

    index_dir = Path(args.index)
    queries_path = Path(args.queries)
    out_json = Path(args.out_json)
    tmp_dir = out_json.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    queries = validate_queries(json.loads(queries_path.read_text(encoding="utf-8")))

    print("=== 1) Cold Start Subprocess: Baseline (--no-vlm-vision-cache) ===")
    cold_base = _run_cold_subprocess(
        index_dir, queries_path,
        tmp_dir / "stage4_bench_base_answers.json",
        tmp_dir / "stage4_bench_base_metrics.json",
        tmp_dir / "stage4_bench_base_diag.json",
        extra_flags=["--no-vlm-vision-cache", "--temporal-alpha", str(args.temporal_alpha), "--temporal-min-gap", str(args.temporal_min_gap)],
        threads=args.threads,
    )

    print("\n=== 2) Cold Start Subprocess: Final (default vision cache ON) ===")
    cold_final = _run_cold_subprocess(
        index_dir, queries_path,
        tmp_dir / "stage4_answers.json",
        tmp_dir / "stage4_metrics.json",
        tmp_dir / "stage4_diagnostics.json",
        extra_flags=["--temporal-alpha", str(args.temporal_alpha), "--temporal-min-gap", str(args.temporal_min_gap)],
        threads=args.threads,
    )

    print("\n=== 3) Warm Retrieval (shared identical Phase 1: 1 warm-up + 3 timed passes) ===")
    _, diags, ret_passes = _benchmark_warm_retrieval(
        index_dir, queries, args.threads, args.warm_passes,
        temporal=True, temporal_alpha=args.temporal_alpha, temporal_min_gap=args.temporal_min_gap,
    )
    flat_ret = [x for p in ret_passes for x in p]

    print("\n=== 4) Warm Verify: Baseline (vision cache OFF, 1 warm-up + 3 timed passes) ===")
    base_scores, base_v_passes, base_cache, base_rss = _benchmark_warm_verify(
        index_dir, queries, diags, args.threads, args.warm_passes,
        enable_vision_cache=False, threshold=args.threshold,
    )

    print("\n=== 5) Warm Verify: Final (vision cache ON, 1 warm-up + 3 timed passes) ===")
    final_scores, final_v_passes, final_cache, final_rss = _benchmark_warm_verify(
        index_dir, queries, diags, args.threads, args.warm_passes,
        enable_vision_cache=True, threshold=args.threshold,
    )

    flat_base_v = [x for p in base_v_passes for x in p]
    flat_final_v = [x for p in final_v_passes for x in p]
    flat_base_e2e = [r + v for rp, vp in zip(ret_passes, base_v_passes) for r, v in zip(rp, vp)]
    flat_final_e2e = [r + v for rp, vp in zip(ret_passes, final_v_passes) for r, v in zip(rp, vp)]

    diffs = {qid: abs(final_scores[qid] - base_scores[qid]) for qid in base_scores}
    flips = [
        {
            "id": qid,
            "baseline_logodds": round(base_scores[qid], 4),
            "final_logodds": round(final_scores[qid], 4),
            "baseline_status": decide_status(base_scores[qid], args.threshold),
            "final_status": decide_status(final_scores[qid], args.threshold),
        }
        for qid in base_scores
        if decide_status(base_scores[qid], args.threshold) != decide_status(final_scores[qid], args.threshold)
    ]

    result = {
        "config": {
            "device": "cpu",
            "threads": args.threads,
            "index_dir": index_dir.name,
            "num_queries": len(queries),
            "warm_passes": args.warm_passes,
            "warmup_passes": 1,
            "threshold": args.threshold,
            "temporal_alpha": args.temporal_alpha,
            "temporal_min_gap_s": args.temporal_min_gap,
            "caching_disclosure": (
                "Final arm caches ONLY frame-keyed SmolVLM projected visual tokens "
                "(video_id, frame_idx) -> FP16 [1, 64, 576] (73.7 KB/frame). "
                "Query text embeddings, cosine similarity, temporal scoring, and "
                "SmolVLM language-model forward passes are computed fresh on every query."
            ),
        },
        "cold_subprocess": {
            "baseline_no_cache": cold_base,
            "final_vision_cache": cold_final,
        },
        "warm_individual_queries": {
            "retrieval_shared": _stats(flat_ret),
            "baseline_verify": _stats(flat_base_v),
            "final_verify": _stats(flat_final_v),
            "baseline_end_to_end": _stats(flat_base_e2e),
            "final_end_to_end": _stats(flat_final_e2e),
            "verify_speedup_median_x": round(statistics.median(flat_base_v) / statistics.median(flat_final_v), 2),
            "end_to_end_speedup_median_x": round(statistics.median(flat_base_e2e) / statistics.median(flat_final_e2e), 2),
            "end_to_end_speedup_p95_x": round(_pct(flat_base_e2e, 95) / _pct(flat_final_e2e, 95), 2),
            "pass_totals_s": {
                "retrieval": [round(sum(p) / 1000.0, 3) for p in ret_passes],
                "baseline_verify": [round(sum(p) / 1000.0, 3) for p in base_v_passes],
                "final_verify": [round(sum(p) / 1000.0, 3) for p in final_v_passes],
            },
        },
        "vision_cache_stats": {
            "baseline": base_cache,
            "final": final_cache,
        },
        "rss_mb": {
            "baseline_verify_end": base_rss,
            "final_verify_end": final_rss,
        },
        "parity": {
            "max_abs_logodds_diff": round(max(diffs.values()), 6),
            "mean_abs_logodds_diff": round(statistics.mean(diffs.values()), 6),
            "decision_flips": flips,
        },
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(result["warm_individual_queries"], indent=2))
    print("parity:", json.dumps(result["parity"]))
    print("Saved ->", out_json)


if __name__ == "__main__":
    main()
