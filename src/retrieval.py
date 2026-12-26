"""Query validation and exact cosine-similarity retrieval."""

from __future__ import annotations

from typing import Any

import numpy as np


def validate_queries(raw_queries: Any) -> list[dict[str, str]]:
    """Validate queries.json structure: non-empty list of {id, text} with unique IDs."""
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("queries.json must be a non-empty JSON array")

    validated: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            raise ValueError(f"Query at index {idx} must be a JSON object")
        qid = item.get("id")
        text = item.get("text")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Query at index {idx} missing non-empty string 'id'")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Query '{qid}' missing non-empty string 'text'")
        if qid in seen_ids:
            raise ValueError(f"Duplicate query id '{qid}' in queries.json")
        seen_ids.add(qid)
        validated.append({"id": qid, "text": text})
    return validated


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array in float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for normalization, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Cannot L2-normalize zero-norm embedding vector")
    return arr / norms


def rank_queries(
    queries: list[dict[str, str]],
    query_embeddings: np.ndarray,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    top_k: int = 5,
) -> tuple[list[dict], list[dict]]:
    """Compute exact cosine similarity between queries and indexed frames.

    Returns:
        answers: Required assessment output format (one FOUND item per query).
        diagnostics: Detailed top-K matches, per-video bests, and score distributions.
    """
    q_embs = l2_normalize(query_embeddings)
    f_embs = l2_normalize(frame_embeddings)
    if q_embs.shape[0] != len(queries):
        raise ValueError("Query count does not match query embedding rows")
    if f_embs.shape[0] != len(frames):
        raise ValueError("Frame count does not match frame embedding rows")
    if q_embs.shape[1] != f_embs.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query={q_embs.shape[1]}, frame={f_embs.shape[1]}"
        )

    sim_matrix = q_embs @ f_embs.T  # Cosine similarity in [-1, 1], shape [Q, N]
    k = min(max(1, top_k), sim_matrix.shape[1])

    answers: list[dict] = []
    diagnostics: list[dict] = []

    for q_idx, query in enumerate(queries):
        row_scores = sim_matrix[q_idx]
        order = np.argsort(-row_scores, kind="stable")
        best_idx = int(order[0])
        best_frame = frames[best_idx]
        best_score = float(row_scores[best_idx])

        answers.append(
            {
                "id": query["id"],
                "status": "FOUND",
                "video_id": best_frame["video_id"],
                "time_s": round(float(best_frame["time_s"]), 3),
                "score": round(best_score, 6),
            }
        )

        top_hits = [
            {
                "rank": rank + 1,
                "video_id": frames[int(fi)]["video_id"],
                "frame_idx": int(frames[int(fi)]["frame_idx"]),
                "time_s": round(float(frames[int(fi)]["time_s"]), 3),
                "score": round(float(row_scores[int(fi)]), 6),
            }
            for rank, fi in enumerate(order[:k])
        ]

        per_video_best: dict[str, dict] = {}
        for fi in order:
            fmeta = frames[int(fi)]
            vid = fmeta["video_id"]
            if vid not in per_video_best:
                per_video_best[vid] = {
                    "video_id": vid,
                    "time_s": round(float(fmeta["time_s"]), 3),
                    "score": round(float(row_scores[int(fi)]), 6),
                }

        margin_top1_top2 = (
            float(row_scores[int(order[0])] - row_scores[int(order[1])])
            if sim_matrix.shape[1] >= 2
            else 0.0
        )

        diagnostics.append(
            {
                "id": query["id"],
                "text": query["text"],
                "best": answers[-1],
                "margin_top1_top2": round(margin_top1_top2, 6),
                "score_stats": {
                    "min": round(float(row_scores.min()), 6),
                    "mean": round(float(row_scores.mean()), 6),
                    "std": round(float(row_scores.std()), 6),
                    "max": round(best_score, 6),
                },
                "per_video_best": per_video_best,
                "top_k": top_hits,
            }
        )

    return answers, diagnostics
