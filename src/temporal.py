"""Generalizable English temporal-clause parsing and multi-frame event-order scoring.

Operates entirely on pre-indexed multi-view embeddings (no extra video decoding and
no query-, video-, or dataset-specific rules). Queries without explicit temporal
ordering markers fall straight through to single-frame cosine retrieval unchanged.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from src.retrieval import l2_normalize, score_frames_multiview

_LEAD_VERB_RE = re.compile(r"^(?:find|show|locate|get|give\s+me)\s+", re.I)
_LOC_ANY_RE = re.compile(
    r"\b(?:toward|towards|at|to|near|by|into|onto)\s+"
    r"((?:the|a|an)\s+[a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,3})",
    re.I,
)
_LEADING_CLAUSE_RE = re.compile(r"^(after|before)\s+(.+?),\s*(.+)$", re.I)
_TRAILING_AFTER_GONE_RE = re.compile(
    r"^(.+?),?\s+after\s+(.+?)\s+(?:is|are|has|have)\s+"
    r"(?:gone|left|disappeared|exited|passed)\s*$",
    re.I,
)
_TRAILING_AFTER_RE = re.compile(r"^(.+?),?\s+after\s+(.+)$", re.I)
_TRAILING_BEFORE_RE = re.compile(r"^(.+?),?\s+before\s+(.+)$", re.I)
_TRAILING_APPEAR_VERB_RE = re.compile(
    r"\s+(?:appears|appeared|arrives|arrived|enters|entered|starts|begins)\s*$",
    re.I,
)
_ARRIVED_THERE_RE = re.compile(
    r"\b(?:has|have)\s+(?:arrived|reached|gotten)\s+there\s*$",
    re.I,
)
_TRAIL_THERE_RE = re.compile(r"\bthere\s*$", re.I)


@dataclass(frozen=True)
class TemporalSpec:
    """Structured temporal decomposition for a natural-language query."""

    relation: str  # "none" | "after" | "after_gone" | "before"
    event_text: str
    anchor_texts: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["anchor_texts"] = list(self.anchor_texts)
        return d


def _strip_lead_verb(text: str) -> str:
    return _LEAD_VERB_RE.sub("", text.strip().rstrip("."))


def _resolve_there(anchor: str, event_text: str) -> str:
    """Resolve a trailing deictic 'there' in an anchor clause to the event's destination NP."""
    if not _TRAIL_THERE_RE.search(anchor):
        return anchor
    matches = _LOC_ANY_RE.findall(event_text)
    if not matches:
        return anchor
    location_np = matches[-1].strip()
    resolved = _ARRIVED_THERE_RE.sub(f"at {location_np}", anchor)
    if resolved == anchor:
        resolved = _TRAIL_THERE_RE.sub(location_np, anchor)
    return resolved


def parse_temporal_query(text: str) -> TemporalSpec:
    """Parse explicit before/after event-ordering clauses using general English syntax."""
    cleaned = text.strip().rstrip(".")

    m = _LEADING_CLAUSE_RE.match(cleaned)
    if m:
        rel = m.group(1).lower()
        anchor = m.group(2).strip()
        event = _strip_lead_verb(m.group(3))
        if anchor and event:
            return TemporalSpec(relation=rel, event_text=event, anchor_texts=(anchor,))

    m = _TRAILING_AFTER_GONE_RE.match(cleaned)
    if m:
        event = _strip_lead_verb(m.group(1))
        raw_anchors = m.group(2).strip()
        anchors = tuple(
            p.strip() for p in re.split(r"\s+and\s+", raw_anchors, flags=re.I) if p.strip()
        )
        if event and anchors:
            return TemporalSpec(relation="after_gone", event_text=event, anchor_texts=anchors)

    m = _TRAILING_AFTER_RE.match(cleaned)
    if m:
        event = _strip_lead_verb(m.group(1))
        anchor = _resolve_there(m.group(2).strip(), event)
        if event and anchor:
            return TemporalSpec(relation="after", event_text=event, anchor_texts=(anchor,))

    m = _TRAILING_BEFORE_RE.match(cleaned)
    if m:
        event = _strip_lead_verb(m.group(1))
        anchor = _TRAILING_APPEAR_VERB_RE.sub("", m.group(2).strip()).strip()
        if event and anchor:
            return TemporalSpec(relation="before", event_text=event, anchor_texts=(anchor,))

    return TemporalSpec(relation="none", event_text=text.strip(), anchor_texts=())


def group_frame_indices_by_video(frame_groups: list[dict]) -> dict[str, list[int]]:
    """Map each video_id to frame-group indices sorted strictly by ascending time_s."""
    by_video: dict[str, list[int]] = {}
    for fg_idx, grp in enumerate(frame_groups):
        by_video.setdefault(grp["video_id"], []).append(fg_idx)
    for vid in by_video:
        by_video[vid].sort(key=lambda i: float(frame_groups[i]["time_s"]))
    return by_video


def compute_temporal_satisfaction(
    relation: str,
    anchor_curves: list[np.ndarray],
    frame_groups: list[dict],
    by_video: dict[str, list[int]] | None = None,
    min_gap_s: float = 1.0,
    sat_clip: tuple[float, float] = (-2.5, 1.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame anchor satisfaction scores (logical AND via min across anchors).

    Uses archive-level z-scores so videos that never contain the anchor stay low rather
    than inflating noise to artificial peaks.
    """
    num_frames = len(frame_groups)
    if relation == "none" or not anchor_curves:
        return np.zeros(num_frames, dtype=np.float32), np.full(num_frames, -1.0, dtype=np.float32)

    if by_video is None:
        by_video = group_frame_indices_by_video(frame_groups)

    sat = np.full(num_frames, np.inf, dtype=np.float32)
    limiting_anchor_t = np.full(num_frames, -1.0, dtype=np.float32)

    for raw_curve in anchor_curves:
        arr = np.asarray(raw_curve, dtype=np.float32)
        if arr.shape[0] != num_frames:
            raise ValueError(f"Anchor curve length {arr.shape[0]} != num_frames {num_frames}")
        mu = float(arr.mean())
        sd = max(float(arr.std()), 1e-4)
        z = np.clip((arr - mu) / sd, -3.0, 4.0)

        sat_k = np.full(num_frames, -3.0, dtype=np.float32)
        anc_t_k = np.full(num_frames, -1.0, dtype=np.float32)

        for idxs in by_video.values():
            times = np.asarray([float(frame_groups[i]["time_s"]) for i in idxs], dtype=np.float32)
            vals = z[idxs]
            for pos, gi in enumerate(idxs):
                t_i = times[pos]
                if relation in ("after", "after_gone"):
                    mask = times <= t_i - min_gap_s
                    if np.any(mask):
                        c_vals = vals[mask]
                        c_times = times[mask]
                        p_idx = int(np.argmax(c_vals))
                        prior = float(c_vals[p_idx])
                        anc_t_k[gi] = float(c_times[p_idx])
                        if relation == "after_gone":
                            # Reward anchor having peaked earlier AND dropped off by t_i.
                            sat_k[gi] = prior - 0.5 * float(vals[pos])
                        else:
                            sat_k[gi] = prior
                elif relation == "before":
                    mask = times >= t_i + min_gap_s
                    if np.any(mask):
                        c_vals = vals[mask]
                        c_times = times[mask]
                        p_idx = int(np.argmax(c_vals))
                        future = float(c_vals[p_idx])
                        anc_t_k[gi] = float(c_times[p_idx])
                        # Slight penalty if anchor already overlaps frame t_i.
                        sat_k[gi] = future - 0.25 * max(0.0, float(vals[pos]))
                else:
                    raise ValueError(f"Unsupported temporal relation: {relation!r}")

        is_limiting = sat_k < sat
        sat = np.where(is_limiting, sat_k, sat)
        limiting_anchor_t = np.where(is_limiting, anc_t_k, limiting_anchor_t)

    sat = np.clip(sat, sat_clip[0], sat_clip[1]).astype(np.float32, copy=False)
    return sat, limiting_anchor_t


def combine_event_and_temporal(
    event_scores: np.ndarray,
    sat_scores: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    """Scale dimensionless anchor satisfaction by std(event_scores) and fuse linearly."""
    ev = np.asarray(event_scores, dtype=np.float32)
    ev_std = max(float(ev.std()), 1e-4)
    return (ev + float(alpha) * np.asarray(sat_scores, dtype=np.float32) * ev_std).astype(
        np.float32, copy=False
    )


def score_temporal_query(
    spec: TemporalSpec,
    encoder: object,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    frame_groups: list[dict],
    by_video: dict[str, list[int]],
    global_weight: float = 0.5,
    alpha: float = 0.20,
    min_gap_s: float = 1.0,
    top_k: int = 5,
) -> tuple[dict, dict]:
    """Score one temporal query using event + anchor curves over indexed embeddings."""
    texts = [spec.event_text, *spec.anchor_texts]
    t_embs = l2_normalize(encoder.encode_texts(texts))
    f_embs = l2_normalize(frame_embeddings)
    sim = t_embs @ f_embs.T
    frame_scores, evidence = score_frames_multiview(sim, frames, frame_groups, global_weight)

    ev_scores = frame_scores[0]
    anchor_curves = [frame_scores[i] for i in range(1, frame_scores.shape[0])]
    sat, anc_times = compute_temporal_satisfaction(
        relation=spec.relation,
        anchor_curves=anchor_curves,
        frame_groups=frame_groups,
        by_video=by_video,
        min_gap_s=min_gap_s,
    )
    combined = combine_event_and_temporal(ev_scores, sat, alpha=alpha)
    order = np.argsort(-combined, kind="stable")
    best_idx = int(order[0])
    best_grp = frame_groups[best_idx]
    k = min(max(1, top_k), combined.shape[0])

    # Keep 'score' on the standard cosine scale (event similarity) while recording temporal metadata.
    answer = {
        "id": "",  # populated by caller
        "status": "FOUND",
        "video_id": best_grp["video_id"],
        "time_s": round(float(best_grp["time_s"]), 3),
        "score": round(float(ev_scores[best_idx]), 6),
    }

    top_hits = [
        {
            "rank": rank + 1,
            "video_id": frame_groups[int(fi)]["video_id"],
            "frame_idx": int(frame_groups[int(fi)]["frame_idx"]),
            "time_s": round(float(frame_groups[int(fi)]["time_s"]), 3),
            "score": round(float(ev_scores[int(fi)]), 6),
            "combined_score": round(float(combined[int(fi)]), 6),
            "temporal_sat": round(float(sat[int(fi)]), 4),
            "anchor_time_s": round(float(anc_times[int(fi)]), 3),
            **evidence[0][int(fi)],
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
                "score": round(float(ev_scores[int(fi)]), 6),
                "combined_score": round(float(combined[int(fi)]), 6),
                "temporal_sat": round(float(sat[int(fi)]), 4),
                "anchor_time_s": round(float(anc_times[int(fi)]), 3),
                **evidence[0][int(fi)],
            }

    margin = float(combined[int(order[0])] - combined[int(order[1])]) if combined.shape[0] >= 2 else 0.0
    diag = {
        "global_weight": global_weight,
        "best": {**answer, **evidence[0][best_idx]},
        "margin_top1_top2": round(margin, 6),
        "score_stats": {
            "min": round(float(ev_scores.min()), 6),
            "mean": round(float(ev_scores.mean()), 6),
            "std": round(float(ev_scores.std()), 6),
            "max": round(float(ev_scores.max()), 6),
        },
        "temporal": {
            **spec.to_dict(),
            "alpha": alpha,
            "min_gap_s": min_gap_s,
            "best_event_score": round(float(ev_scores[best_idx]), 6),
            "best_combined_score": round(float(combined[best_idx]), 6),
            "best_temporal_sat": round(float(sat[best_idx]), 4),
            "best_anchor_time_s": round(float(anc_times[best_idx]), 3),
        },
        "per_video_best": per_video_best,
        "top_k": top_hits,
    }
    return answer, diag
