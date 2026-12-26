"""Aspect-preserving multi-scale spatial tiling for wide-angle video frames."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from PIL import Image

SUPPORTED_TILING_MODES = ("none", "tiles_2x2", "tiles_3x2")


@dataclass(frozen=True)
class TileSpec:
    """One view (global or zoomed square tile) extracted from a frame."""

    tile_id: str
    scale: str  # "global" or "tile"
    box_px: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    box_norm: tuple[float, float, float, float]  # normalized [0, 1]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box_px"] = list(self.box_px)
        d["box_norm"] = [round(v, 4) for v in self.box_norm]
        return d


def _axis_starts(total: int, tile_size: int, count: int) -> list[int]:
    """Compute evenly spaced crop start offsets covering [0, total] completely."""
    if count <= 1 or tile_size >= total:
        return [0]
    span = total - tile_size
    return [int(round(i * span / (count - 1))) for i in range(count)]


def generate_tile_specs(width: int, height: int, mode: str = "tiles_3x2") -> list[TileSpec]:
    """Generate deterministic view coordinates covering 100% of any frame aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {width}x{height}")
    if mode not in SUPPORTED_TILING_MODES:
        raise ValueError(f"Unsupported tiling mode '{mode}'. Choose from {SUPPORTED_TILING_MODES}")

    specs: list[TileSpec] = [
        TileSpec(
            tile_id="global",
            scale="global",
            box_px=(0, 0, width, height),
            box_norm=(0.0, 0.0, 1.0, 1.0),
        )
    ]
    if mode == "none":
        return specs

    short_side = min(width, height)
    long_side = max(width, height)

    if mode == "tiles_2x2":
        nx, ny = 2, 2
        tile_side = min(short_side, max(math.ceil(short_side * 0.65), math.ceil(long_side / 2)))
    else:  # tiles_3x2 (landscape) or tiles_2x3 (portrait)
        if width >= height:
            nx, ny = 3, 2
        else:
            nx, ny = 2, 3
        tile_side = min(short_side, max(math.ceil(short_side * 0.65), math.ceil(long_side / 3)))

    # Ensure grid covers both axes even for unusual extreme aspect ratios.
    while nx * tile_side < width:
        nx += 1
    while ny * tile_side < height:
        ny += 1

    xs = _axis_starts(width, tile_side, nx)
    ys = _axis_starts(height, tile_side, ny)
    for row_i, y0 in enumerate(ys):
        y1 = min(height, y0 + tile_side)
        for col_i, x0 in enumerate(xs):
            x1 = min(width, x0 + tile_side)
            specs.append(
                TileSpec(
                    tile_id=f"r{row_i}c{col_i}",
                    scale="tile",
                    box_px=(x0, y0, x1, y1),
                    box_norm=(x0 / width, y0 / height, x1 / width, y1 / height),
                )
            )
    return specs


def crop_frame_views(image: Image.Image, mode: str = "tiles_3x2") -> list[tuple[TileSpec, Image.Image]]:
    """Return (TileSpec, PIL crop) pairs for one RGB frame."""
    width, height = image.size
    specs = generate_tile_specs(width, height, mode=mode)
    views: list[tuple[TileSpec, Image.Image]] = []
    for spec in specs:
        if spec.scale == "global":
            views.append((spec, image))
        else:
            views.append((spec, image.crop(spec.box_px)))
    return views


def center_crop_box_px(width: int, height: int) -> tuple[int, int, int, int]:
    """Return the exact pixel box kept by resize(shortest_edge=S) + CenterCrop(S)."""
    if width >= height:
        x0 = (width - height) // 2
        return (x0, 0, x0 + height, height)
    y0 = (height - width) // 2
    return (0, y0, width, y0 + width)
