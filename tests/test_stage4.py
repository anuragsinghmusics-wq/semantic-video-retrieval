"""Unit tests for Stage 4 temporal event-order reasoning and VLM vision-feature caching."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.temporal import (
    combine_event_and_temporal,
    compute_temporal_satisfaction,
    group_frame_indices_by_video,
    parse_temporal_query,
)
from src.verifier import VisionFeatureCache, expand_single_image_prompt


class _DummyProcessor:
    image_token = "<image>"
    fake_image_token = "<fake>"
    global_image_tag = "<global>"
    image_seq_len = 4


class TestStage4TemporalAndCache(unittest.TestCase):
    def test_parse_temporal_patterns_and_non_temporal_passthrough(self) -> None:
        s_lead = parse_temporal_query(
            "After bending down over a black bag, show the customer upright with the bag."
        )
        self.assertEqual(s_lead.relation, "after")
        self.assertEqual(s_lead.anchor_texts, ("bending down over a black bag",))
        self.assertEqual(s_lead.event_text, "the customer upright with the bag")

        s_gone = parse_temporal_query(
            "Show a pedestrian walking left after the bus and bicycle are gone."
        )
        self.assertEqual(s_gone.relation, "after_gone")
        self.assertEqual(s_gone.anchor_texts, ("the bus", "bicycle"))
        self.assertEqual(s_gone.event_text, "a pedestrian walking left")

        s_before = parse_temporal_query(
            "Show the truck passing the gate, before the runner appears."
        )
        self.assertEqual(s_before.relation, "before")
        self.assertEqual(s_before.anchor_texts, ("the runner",))

        s_there = parse_temporal_query(
            "Show someone walking toward the counter after a clerk has arrived there."
        )
        self.assertEqual(s_there.relation, "after")
        self.assertEqual(s_there.anchor_texts, ("a clerk at the counter",))

        s_none = parse_temporal_query("Find a small red fire hydrant on grass.")
        self.assertEqual(s_none.relation, "none")
        self.assertEqual(s_none.anchor_texts, ())

    def test_after_prefers_post_anchor_frame_over_earlier_match(self) -> None:
        fgs = [
            {"video_id": "V1", "frame_idx": i * 30, "time_s": float(i * 5)}
            for i in range(6)  # 0, 5, 10, 15, 20, 25
        ]
        # Event slightly higher at t=5 (pre-anchor) than t=20 (post-anchor).
        ev = np.array([0.02, 0.102, 0.01, 0.01, 0.100, 0.01], dtype=np.float32)
        # Anchor peaks strongly at t=15.
        anc = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        sat, anc_t = compute_temporal_satisfaction("after", [anc], fgs, min_gap_s=1.0)
        comb = combine_event_and_temporal(ev, sat, alpha=0.20)
        best = int(np.argmax(comb))
        self.assertEqual(fgs[best]["time_s"], 20.0)
        self.assertEqual(float(anc_t[best]), 15.0)

    def test_after_gone_rejects_anchor_still_present(self) -> None:
        fgs = [
            {"video_id": "V1", "frame_idx": i * 30, "time_s": float(i * 5)}
            for i in range(6)  # 0, 5, 10, 15, 20, 25
        ]
        ev = np.array([0.01, 0.01, 0.10, 0.10, 0.10, 0.01], dtype=np.float32)
        # Anchor present at t=5 and t=10, gone by t=15 and t=20.
        anc = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        sat, _ = compute_temporal_satisfaction("after_gone", [anc], fgs, min_gap_s=1.0)
        self.assertGreater(float(sat[3]), float(sat[2]))  # t=15 beats t=10 (still present)
        self.assertGreater(float(sat[3]), float(sat[1]))  # t=15 beats t=5

    def test_before_prefers_frame_preceding_anchor(self) -> None:
        fgs = [
            {"video_id": "V1", "frame_idx": i * 30, "time_s": float(i * 5)}
            for i in range(6)
        ]
        ev = np.array([0.01, 0.10, 0.01, 0.01, 0.10, 0.01], dtype=np.float32)
        anc = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # peaks at t=10
        sat, anc_t = compute_temporal_satisfaction("before", [anc], fgs, min_gap_s=1.0)
        comb = combine_event_and_temporal(ev, sat, alpha=0.20)
        best = int(np.argmax(comb))
        self.assertEqual(fgs[best]["time_s"], 5.0)
        self.assertEqual(float(anc_t[best]), 10.0)

    def test_cross_video_anchor_does_not_leak(self) -> None:
        fgs = [
            {"video_id": "V1", "frame_idx": 0, "time_s": 0.0},
            {"video_id": "V1", "frame_idx": 300, "time_s": 10.0},
            {"video_id": "V2", "frame_idx": 0, "time_s": 0.0},
            {"video_id": "V2", "frame_idx": 300, "time_s": 10.0},
        ]
        ev = np.array([0.02, 0.10, 0.02, 0.10], dtype=np.float32)
        anc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # anchor ONLY in V1
        by_v = group_frame_indices_by_video(fgs)
        sat, _ = compute_temporal_satisfaction("after", [anc], fgs, by_video=by_v, min_gap_s=1.0)
        comb = combine_event_and_temporal(ev, sat, alpha=0.20)
        self.assertEqual(fgs[int(np.argmax(comb))]["video_id"], "V1")

    def test_expand_single_image_prompt_and_lru_cache(self) -> None:
        expanded = expand_single_image_prompt(_DummyProcessor(), "A <image> B")
        self.assertEqual(expanded, "A <fake><global><image><image><image><image><fake> B")
        with self.assertRaises(ValueError):
            expand_single_image_prompt(_DummyProcessor(), "No token here")

        cache = VisionFeatureCache(max_items=2)
        t1 = torch.ones((1, 4, 4), dtype=torch.float32)
        t2 = torch.full((1, 4, 4), 2.0, dtype=torch.float32)
        t3 = torch.full((1, 4, 4), 3.0, dtype=torch.float32)
        self.assertIsNone(cache.get(("V1", 0)))
        cache.put(("V1", 0), t1)
        cache.put(("V1", 30), t2)
        hit = cache.get(("V1", 0))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.dtype, torch.float16)
        cache.put(("V2", 0), t3)  # evicts ("V1", 30), keeping ("V1", 0)
        self.assertIsNotNone(cache.get(("V1", 0)))
        self.assertIsNone(cache.get(("V1", 30)))
        st = cache.stats()
        self.assertEqual(st["entries"], 2)
        self.assertEqual(st["hits"], 2)
        self.assertEqual(st["misses"], 2)


if __name__ == "__main__":
    unittest.main()
