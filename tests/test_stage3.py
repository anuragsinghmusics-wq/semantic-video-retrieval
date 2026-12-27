"""Unit tests for Stage 3 negative-query verification and output schema."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.verifier import (
    build_verification_prompt,
    compute_yesno_logodds,
    decide_status,
    format_answer_item,
    preview_filename,
    save_preview_image,
)


class TestStage3Verifier(unittest.TestCase):
    def test_answer_schema_strictly_matches_checkpoint3(self) -> None:
        nf = format_answer_item("Q14", "NOT_FOUND", video_id="V3", time_s=46.0, score=0.105)
        self.assertEqual(nf, {"id": "Q14", "status": "NOT_FOUND"})
        self.assertEqual(set(nf.keys()), {"id", "status"})

        fd = format_answer_item("Q15", "FOUND", video_id="V1", time_s=12.0, score=0.12438)
        self.assertEqual(
            fd,
            {"id": "Q15", "status": "FOUND", "video_id": "V1", "time_s": 12.0, "score": 0.12438},
        )

    def test_build_verification_prompt_preserves_attributes_and_clauses(self) -> None:
        q = "Find a bright yellow school bus driving past the parked cars."
        p = build_verification_prompt(q)
        self.assertIn("bright yellow school bus driving past the parked cars", p)
        self.assertFalse(p.lower().startswith("find "))
        self.assertTrue(p.endswith("Answer Yes or No."))

        q_temp = "Show a pedestrian walking left after the bus and bicycle are gone."
        p_temp = build_verification_prompt(q_temp)
        self.assertIn("after the bus and bicycle are gone", p_temp)

    def test_yesno_logodds_and_threshold_decision(self) -> None:
        logits = torch.zeros(20)
        logits[3] = 4.0  # Yes
        logits[5] = 1.0  # No
        lo = compute_yesno_logodds(logits, yes_token_ids=[3], no_token_ids=[5])
        self.assertAlmostEqual(lo, 3.0, places=5)
        self.assertEqual(decide_status(lo, threshold=0.0), "FOUND")
        self.assertEqual(decide_status(lo, threshold=3.5), "NOT_FOUND")

    def test_save_preview_preserves_aspect_ratio(self) -> None:
        img = Image.new("RGB", (1920, 1080), (50, 100, 150))
        with tempfile.TemporaryDirectory() as tmp:
            path = save_preview_image(img, Path(tmp), "V1", 450, max_width=640, quality=75)
            self.assertEqual(path.name, preview_filename("V1", 450))
            with Image.open(path) as loaded:
                self.assertEqual(loaded.size, (640, 360))


if __name__ == "__main__":
    unittest.main()
