"""Reference-thumbnail adaptive tile reuse & embedding deduplication for video indexing.

On fixed/semi-static cameras, many spatial tiles remain visually unchanged across
consecutive seconds. Comparing each tile against the *last encoded* reference
thumbnail (rather than frame t-1) avoids gradual drift while skipping redundant
neural-network encodes and deduplicating identical vectors on disk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


def compute_thumbnail(image: Image.Image, size: int = 48) -> np.ndarray:
    """Return a compact grayscale thumbnail [size, size] as float32 in [0, 255]."""
    gray = image.convert("L").resize((size, size), resample=Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def thumbnail_diff_metrics(
    thumb: np.ndarray,
    ref_thumb: np.ndarray,
    block_size: int = 8,
) -> tuple[float, float]:
    """Return (mean_abs_diff, max_block_mean_abs_diff) in pixel intensity units [0, 255].

    Using max 8x8 block diff ensures small moving objects (e.g., a distant cyclist
    or reaching hand occupying <5% of a tile) still trigger re-encoding.
    """
    diff = np.abs(thumb - ref_thumb)
    mean_diff = float(diff.mean())
    h, w = diff.shape
    bh = max(1, h // block_size)
    bw = max(1, w // block_size)
    blocks = diff[: bh * block_size, : bw * block_size].reshape(bh, block_size, bw, block_size)
    max_block_diff = float(blocks.mean(axis=(1, 3)).max())
    return mean_diff, max_block_diff


@dataclass
class CacheStats:
    total_views: int = 0
    encoded_views: int = 0
    reused_views: int = 0

    @property
    def reuse_ratio(self) -> float:
        return self.reused_views / self.total_views if self.total_views else 0.0

    def to_dict(self) -> dict:
        return {
            "total_views": self.total_views,
            "encoded_views": self.encoded_views,
            "reused_views": self.reused_views,
            "reuse_ratio": round(self.reuse_ratio, 4),
        }


class AdaptiveTileCache:
    """Decides per-(video_id, tile_id) whether to re-encode or reuse an existing embedding row."""

    def __init__(
        self,
        mean_thresh: float = 1.5,
        block_thresh: float = 6.0,
        thumb_size: int = 48,
        block_size: int = 8,
    ) -> None:
        self.mean_thresh = mean_thresh
        self.block_thresh = block_thresh
        self.thumb_size = thumb_size
        self.block_size = block_size
        self._refs: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        self.stats = CacheStats()

    def check(self, video_id: str, tile_id: str, image: Image.Image) -> tuple[int | None, np.ndarray]:
        """Return (reused_emb_row_or_None, thumbnail). Always encodes first frame of each tile."""
        self.stats.total_views += 1
        thumb = compute_thumbnail(image, size=self.thumb_size)
        key = (video_id, tile_id)
        ref = self._refs.get(key)
        if ref is not None:
            ref_thumb, emb_row = ref
            mean_d, block_d = thumbnail_diff_metrics(thumb, ref_thumb, block_size=self.block_size)
            if mean_d < self.mean_thresh and block_d < self.block_thresh:
                self.stats.reused_views += 1
                return emb_row, thumb
        self.stats.encoded_views += 1
        return None, thumb

    def update(self, video_id: str, tile_id: str, thumb: np.ndarray, emb_row: int) -> None:
        """Record newly encoded embedding row and its reference thumbnail."""
        self._refs[(video_id, tile_id)] = (thumb, emb_row)
