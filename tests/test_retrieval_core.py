"""Unit tests for core Stage 1 retrieval, index persistence, and timestamp logic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.encoder import unwrap_feature_tensor
from src.index_store import load_index, save_index
from src.retrieval import l2_normalize, rank_queries, validate_queries
from src.video_io import _resolve_timestamp_s


class TestRetrievalCore(unittest.TestCase):
    def test_validate_queries_accepts_valid_and_rejects_duplicates(self) -> None:
        valid = validate_queries([{"id": "Q01", "text": "a bus"}, {"id": "Q02", "text": "a bike"}])
        self.assertEqual(len(valid), 2)

        with self.assertRaises(ValueError):
            validate_queries([{"id": "Q01", "text": "a"}, {"id": "Q01", "text": "b"}])
        with self.assertRaises(ValueError):
            validate_queries([])
        with self.assertRaises(ValueError):
            validate_queries([{"id": "", "text": "missing id"}])

    def test_l2_normalize_and_rank_queries(self) -> None:
        frames = [
            {"row": 0, "video_id": "V1", "frame_idx": 0, "time_s": 0.0},
            {"row": 1, "video_id": "V1", "frame_idx": 30, "time_s": 1.0},
            {"row": 2, "video_id": "V2", "frame_idx": 60, "time_s": 2.0},
        ]
        f_embs = l2_normalize(np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], dtype=np.float32))
        q_embs = np.array([[0.0, 1.0], [1.0, 0.9]], dtype=np.float32)
        queries = [{"id": "Q1", "text": "axis y"}, {"id": "Q2", "text": "diagonal"}]

        answers, diags = rank_queries(queries, q_embs, f_embs, frames, top_k=2)
        self.assertEqual(len(answers), 2)
        self.assertEqual(answers[0]["video_id"], "V1")
        self.assertEqual(answers[0]["time_s"], 1.0)
        self.assertEqual(answers[0]["status"], "FOUND")
        self.assertAlmostEqual(answers[0]["score"], 1.0, places=5)
        self.assertEqual(answers[1]["video_id"], "V2")
        self.assertEqual(answers[1]["time_s"], 2.0)
        self.assertEqual(len(diags[0]["top_k"]), 2)
        self.assertIn("V2", diags[0]["per_video_best"])

    def test_save_and_load_index_roundtrip(self) -> None:
        embs = l2_normalize(np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32))
        metadata = {
            "schema_version": 1,
            "model_id": "dummy",
            "embedding_dim": 2,
            "frames": [
                {"row": 0, "video_id": "V1", "frame_idx": 0, "time_s": 0.0},
                {"row": 1, "video_id": "V2", "frame_idx": 30, "time_s": 1.0},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "index"
            size = save_index(idx_dir, embs, metadata, dtype="float32")
            self.assertGreater(size, 0)
            loaded = load_index(idx_dir)
            np.testing.assert_allclose(loaded.embeddings, embs, atol=1e-6)
            self.assertEqual(loaded.metadata["embedding_dim"], 2)

            # Corrupt metadata frame count and verify load fails loudly.
            bad_meta = {**metadata, "frames": metadata["frames"][:1]}
            (idx_dir / "metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_index(idx_dir)

    def test_unwrap_feature_tensor_handles_v4_and_v5(self) -> None:
        t = torch.ones((2, 4))
        self.assertIs(unwrap_feature_tensor(t), t)
        v5_obj = SimpleNamespace(pooler_output=t, last_hidden_state=torch.zeros((2, 5, 4)))
        self.assertIs(unwrap_feature_tensor(v5_obj), t)
        with self.assertRaises(TypeError):
            unwrap_feature_tensor({"unexpected": 1})

    def test_resolve_timestamp_monotonic_and_fallback(self) -> None:
        t0, _, _ = _resolve_timestamp_s(0, 30.0, 0.0, -1.0)
        self.assertEqual(t0, 0.0)
        t1, _, drift1 = _resolve_timestamp_s(30, 30.0, 1000.0, t0)
        self.assertAlmostEqual(t1, 1.0, places=4)
        self.assertAlmostEqual(drift1, 0.0, places=4)
        # Non-monotonic or invalid pos_msec falls back to frame_idx / native_fps.
        t2, _, _ = _resolve_timestamp_s(60, 30.0, float("nan"), t1)
        self.assertAlmostEqual(t2, 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
