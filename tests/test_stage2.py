"""Automated tests for Stage 2 small-object tiling, fusion, and FP16 storage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.index_store import load_index, save_index
from src.retrieval import l2_normalize, rank_queries
from src.tiling import center_crop_box_px, generate_tile_specs


def _pixel_coverage_mask(width: int, height: int, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


class TestStage2Improvements(unittest.TestCase):
    def test_center_crop_misses_edges_but_tiling_covers_100pct(self) -> None:
        # Reproduce the failure discovered on V2 (fire hydrant at x~125) and V3 (drink table left edge).
        w, h = 1920, 1080
        cc_x0, cc_y0, cc_x1, cc_y1 = center_crop_box_px(w, h)
        cc_fraction = ((cc_x1 - cc_x0) * (cc_y1 - cc_y0)) / (w * h)
        self.assertAlmostEqual(cc_fraction, 0.5625, places=4)  # 43.75% width dropped!
        self.assertFalse(cc_x0 <= 125 < cc_x1, "Default CenterCrop drops V2 hydrant x=125")

        for fw, fh in [(1920, 1080), (1920, 1072), (1080, 1920), (800, 800), (640, 240)]:
            specs = generate_tile_specs(fw, fh, mode="tiles_3x2")
            tile_specs = [s for s in specs if s.scale == "tile"]
            self.assertGreaterEqual(len(tile_specs), 6)
            for s in tile_specs:
                x0, y0, x1, y1 = s.box_px
                self.assertTrue(0 <= x0 < x1 <= fw)
                self.assertTrue(0 <= y0 < y1 <= fh)
            cov = _pixel_coverage_mask(fw, fh, [s.box_px for s in tile_specs])
            self.assertTrue(bool(cov.all()), f"tiles_3x2 left uncovered pixels on {fw}x{fh}")

    def test_multiview_fusion_rescues_small_object_miss(self) -> None:
        # Distractor V4 beats V3 globally (0.26 vs 0.23), mimicking Q08,
        # while V3 has a strong localized object tile (0.34 vs 0.24).
        q = l2_normalize(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        f = np.array(
            [
                # V4 global = 0.26, tile = 0.24
                [0.26, np.sqrt(1 - 0.26**2), 0.0],
                [0.24, np.sqrt(1 - 0.24**2), 0.0],
                # V3 global = 0.23, left tile = 0.34
                [0.23, 0.0, np.sqrt(1 - 0.23**2)],
                [0.34, 0.0, np.sqrt(1 - 0.34**2)],
            ],
            dtype=np.float32,
        )
        frames = [
            {"row": 0, "video_id": "V4", "frame_idx": 0, "time_s": 0.0, "scale": "global", "tile_id": "global"},
            {"row": 1, "video_id": "V4", "frame_idx": 0, "time_s": 0.0, "scale": "tile", "tile_id": "r0c1", "box_norm": [0.3, 0.0, 0.7, 0.6]},
            {"row": 2, "video_id": "V3", "frame_idx": 30, "time_s": 1.0, "scale": "global", "tile_id": "global"},
            {"row": 3, "video_id": "V3", "frame_idx": 30, "time_s": 1.0, "scale": "tile", "tile_id": "r0c0", "box_norm": [0.0, 0.0, 0.37, 0.65]},
        ]
        # Global-only reproduces baseline miss (V4).
        ans_g, _ = rank_queries([{"id": "Q08", "text": "drinks"}], q, f, frames, global_weight=1.0)
        self.assertEqual(ans_g[0]["video_id"], "V4")

        # Fused global + max_tile recovers V3 and records winning tile r0c0.
        ans_f, diag_f = rank_queries([{"id": "Q08", "text": "drinks"}], q, f, frames, global_weight=0.5)
        self.assertEqual(ans_f[0]["video_id"], "V3")
        self.assertEqual(ans_f[0]["time_s"], 1.0)
        self.assertEqual(diag_f[0]["best"]["best_tile_id"], "r0c0")

    def test_fp16_storage_halves_size_with_tiny_cosine_error(self) -> None:
        rng = np.random.default_rng(42)
        embs = l2_normalize(rng.standard_normal((120, 512)).astype(np.float32))
        q = l2_normalize(rng.standard_normal((5, 512)).astype(np.float32))
        meta = {
            "schema_version": 2,
            "model_id": "dummy",
            "embedding_dim": 512,
            "frames": [
                {"row": i, "video_id": "V1", "frame_idx": i * 30, "time_s": float(i), "scale": "global"}
                for i in range(120)
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            s32 = save_index(Path(tmp) / "f32", embs, meta, dtype="float32")
            s16 = save_index(Path(tmp) / "f16", embs, meta, dtype="float16")
            self.assertLess(s16, s32 * 0.6)
            b16 = load_index(Path(tmp) / "f16")
            self.assertEqual(b16.storage_dtype, "float16")
            err = float(np.max(np.abs((q @ b16.embeddings.T) - (q @ embs.T))))
            self.assertLess(err, 1e-3)


if __name__ == "__main__":
    unittest.main()
