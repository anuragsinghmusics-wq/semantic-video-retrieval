"""Automated tests for adaptive tile caching and deduplicated schema-v3 indexes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.adaptive_cache import AdaptiveTileCache
from src.index_store import load_index, save_index
from src.retrieval import l2_normalize, rank_queries


class TestOptimization(unittest.TestCase):
    def test_adaptive_cache_preserves_static_and_triggers_on_small_motion(self) -> None:
        base = Image.new("RGB", (240, 240), (120, 120, 120))
        cache = AdaptiveTileCache(mean_thresh=1.5, block_thresh=6.0)

        # Frame 0 always encodes (preserves static objects like backpack/hydrant/dispensers).
        r0, t0 = cache.check("V1", "r0c0", base)
        self.assertIsNone(r0)
        cache.update("V1", "r0c0", t0, emb_row=0)

        # Identical static frame reuses emb_row=0.
        r1, _ = cache.check("V1", "r0c0", base.copy())
        self.assertEqual(r1, 0)

        # Tiny localized moving object (high contrast square occupying ~4% of tile) MUST re-encode!
        moved = base.copy()
        ImageDraw.Draw(moved).rectangle([10, 10, 58, 58], fill=(255, 255, 255))
        r2, t2 = cache.check("V1", "r0c0", moved)
        self.assertIsNone(r2, "Small high-contrast motion must trigger re-encoding via max_block_diff")
        cache.update("V1", "r0c0", t2, emb_row=1)
        self.assertEqual(cache.stats.encoded_views, 2)
        self.assertEqual(cache.stats.reused_views, 1)

    def test_deduped_schema_v3_roundtrip_and_invalid_pointer_rejection(self) -> None:
        embs = l2_normalize(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
        frames = [
            {"row": 0, "emb_row": 0, "video_id": "V1", "frame_idx": 0, "time_s": 0.0, "scale": "global", "tile_id": "global"},
            {"row": 1, "emb_row": 1, "video_id": "V1", "frame_idx": 0, "time_s": 0.0, "scale": "tile", "tile_id": "r0c0", "box_norm": [0, 0, 0.5, 0.5]},
            # Frame 1 reuses both emb_row=0 and emb_row=1 without storing duplicates!
            {"row": 2, "emb_row": 0, "video_id": "V1", "frame_idx": 30, "time_s": 1.0, "scale": "global", "tile_id": "global"},
            {"row": 3, "emb_row": 1, "video_id": "V1", "frame_idx": 30, "time_s": 1.0, "scale": "tile", "tile_id": "r0c0", "box_norm": [0, 0, 0.5, 0.5]},
        ]
        meta = {"schema_version": 3, "model_id": "dummy", "embedding_dim": 3, "frames": frames}
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx"
            save_index(idx_dir, embs, meta, dtype="float16")
            bundle = load_index(idx_dir)
            self.assertEqual(bundle.embeddings.shape, (2, 3))
            q = l2_normalize(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
            ans, diag = rank_queries([{"id": "Q1", "text": "tile"}], q, bundle.embeddings, bundle.metadata["frames"], global_weight=0.5)
            self.assertEqual(ans[0]["video_id"], "V1")
            self.assertEqual(diag[0]["best"]["best_tile_id"], "r0c0")

            # Out-of-range emb_row pointer must fail loudly on load.
            bad_frames = [{**frames[0], "emb_row": 99}, *frames[1:]]
            (idx_dir / "metadata.json").write_text(json.dumps({**meta, "frames": bad_frames}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_index(idx_dir)


if __name__ == "__main__":
    unittest.main()
