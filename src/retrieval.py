"""Query validation and exact cosine-similarity retrieval (single-, multi-view, deduped)."""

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


def group_views_by_frame(frames: list[dict]) -> list[dict]:
    """Group view entries sharing (video_id, frame_idx), mapping each to its embedding row.

    Works seamlessly for:
      - Schema v1 (1 view/frame, no 'emb_row')
      - Schema v2 (multi-view, 1:1 row mapping)
      - Schema v3 (multi-view with deduplicated 'emb_row' pointers)
    """
    groups: dict[tuple[str, int], dict] = {}
    ordered_keys: list[tuple[str, int]] = []
    for meta_idx, meta in enumerate(frames):
        key = (meta["video_id"], int(meta["frame_idx"]))
        if key not in groups:
            groups[key] = {
                "video_id": meta["video_id"],
                "frame_idx": int(meta["frame_idx"]),
                "time_s": float(meta["time_s"]),
                "global_emb_row": None,
                "tile_refs": [],  # list of (meta_idx, emb_row)
                "all_refs": [],
            }
            ordered_keys.append(key)
        entry = groups[key]
        emb_row = int(meta.get("emb_row", meta_idx))
        entry["all_refs"].append((meta_idx, emb_row))
        scale = meta.get("scale", "global")
        if scale == "global":
            entry["global_emb_row"] = emb_row
        else:
            entry["tile_refs"].append((meta_idx, emb_row))

    return [groups[k] for k in ordered_keys]


def score_frames_multiview(
    sim_matrix: np.ndarray,
    frames: list[dict],
    frame_groups: list[dict],
    global_weight: float = 0.5,
) -> tuple[np.ndarray, list[list[dict]]]:
    """Aggregate embedding cosine similarities [Q, N_unique_embs] to frame scores [Q, N_frames].

    For each query and frame:
        score = global_weight * global_sim + (1 - global_weight) * max_tile_sim
    When a frame has only one view (no tiles), score equals that view's similarity.
    """
    if not (0.0 <= global_weight <= 1.0):
        raise ValueError(f"global_weight must be in [0, 1], got {global_weight}")

    num_q = sim_matrix.shape[0]
    num_frames = len(frame_groups)
    frame_scores = np.empty((num_q, num_frames), dtype=np.float32)
    evidence: list[list[dict]] = [[] for _ in range(num_q)]

    for fg_idx, grp in enumerate(frame_groups):
        g_row = grp["global_emb_row"]
        t_refs = grp["tile_refs"]

        if t_refs and g_row is not None:
            g_scores = sim_matrix[:, g_row]
            t_emb_rows = [er for _, er in t_refs]
            t_mat = sim_matrix[:, t_emb_rows]
            best_t_pos = np.argmax(t_mat, axis=1)
            best_t_scores = t_mat[np.arange(num_q), best_t_pos]
            frame_scores[:, fg_idx] = global_weight * g_scores + (1.0 - global_weight) * best_t_scores
            for q_idx in range(num_q):
                win_meta_idx = t_refs[int(best_t_pos[q_idx])][0]
                win_meta = frames[win_meta_idx]
                evidence[q_idx].append(
                    {
                        "global_score": round(float(g_scores[q_idx]), 6),
                        "best_tile_score": round(float(best_t_scores[q_idx]), 6),
                        "best_tile_id": win_meta.get("tile_id", "tile"),
                        "best_tile_box_norm": win_meta.get("box_norm"),
                    }
                )
        elif t_refs:
            t_emb_rows = [er for _, er in t_refs]
            t_mat = sim_matrix[:, t_emb_rows]
            best_t_pos = np.argmax(t_mat, axis=1)
            best_t_scores = t_mat[np.arange(num_q), best_t_pos]
            frame_scores[:, fg_idx] = best_t_scores
            for q_idx in range(num_q):
                win_meta_idx = t_refs[int(best_t_pos[q_idx])][0]
                win_meta = frames[win_meta_idx]
                evidence[q_idx].append(
                    {
                        "global_score": None,
                        "best_tile_score": round(float(best_t_scores[q_idx]), 6),
                        "best_tile_id": win_meta.get("tile_id", "tile"),
                        "best_tile_box_norm": win_meta.get("box_norm"),
                    }
                )
        else:
            meta_idx, emb_row = grp["all_refs"][0]
            r_scores = sim_matrix[:, emb_row]
            frame_scores[:, fg_idx] = r_scores
            for q_idx in range(num_q):
                evidence[q_idx].append(
                    {
                        "global_score": round(float(r_scores[q_idx]), 6),
                        "best_tile_score": None,
                        "best_tile_id": frames[meta_idx].get("tile_id", "global"),
                        "best_tile_box_norm": frames[meta_idx].get("box_norm", [0.0, 0.0, 1.0, 1.0]),
                    }
                )

    return frame_scores, evidence


def rank_queries(
    queries: list[dict[str, str]],
    query_embeddings: np.ndarray,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    top_k: int = 5,
    global_weight: float = 0.5,
) -> tuple[list[dict], list[dict]]:
    """Compute exact cosine similarity between queries and indexed frames/views."""
    q_embs = l2_normalize(query_embeddings)
    f_embs = l2_normalize(frame_embeddings)
    if q_embs.shape[0] != len(queries):
        raise ValueError("Query count does not match query embedding rows")
    if q_embs.shape[1] != f_embs.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query={q_embs.shape[1]}, frame={f_embs.shape[1]}"
        )

    sim_matrix = q_embs @ f_embs.T  # Cosine similarity in [-1, 1], shape [Q, N_unique_embs]
    frame_groups = group_views_by_frame(frames)
    frame_scores, evidence = score_frames_multiview(
        sim_matrix=sim_matrix,
        frames=frames,
        frame_groups=frame_groups,
        global_weight=global_weight,
    )
    k = min(max(1, top_k), frame_scores.shape[1])

    answers: list[dict] = []
    diagnostics: list[dict] = []

    for q_idx, query in enumerate(queries):
        row_scores = frame_scores[q_idx]
        order = np.argsort(-row_scores, kind="stable")
        best_idx = int(order[0])
        best_grp = frame_groups[best_idx]
        best_score = float(row_scores[best_idx])

        answers.append(
            {
                "id": query["id"],
                "status": "FOUND",
                "video_id": best_grp["video_id"],
                "time_s": round(float(best_grp["time_s"]), 3),
                "score": round(best_score, 6),
            }
        )

        top_hits = [
            {
                "rank": rank + 1,
                "video_id": frame_groups[int(fi)]["video_id"],
                "frame_idx": int(frame_groups[int(fi)]["frame_idx"]),
                "time_s": round(float(frame_groups[int(fi)]["time_s"]), 3),
                "score": round(float(row_scores[int(fi)]), 6),
                **evidence[q_idx][int(fi)],
            }
            for rank, fi in enumerate(order[:k])
        ]

        per_video_best: dict[str, dict] = {}
        for fi in order:
            grp = frame_groups[int(fi)]
            vid = grp["video_id"]
            if vid not in per_video_best:
                per_video_best[vid] = {
                    "video_id": vid,
                    "time_s": round(float(grp["time_s"]), 3),
                    "score": round(float(row_scores[int(fi)]), 6),
                    **evidence[q_idx][int(fi)],
                }

        margin_top1_top2 = (
            float(row_scores[int(order[0])] - row_scores[int(order[1])])
            if frame_scores.shape[1] >= 2
            else 0.0
        )

        diagnostics.append(
            {
                "id": query["id"],
                "text": query["text"],
                "global_weight": global_weight,
                "best": {**answers[-1], **evidence[q_idx][best_idx]},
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
