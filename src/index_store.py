"""Disk-backed embedding index persistence with optional row deduplication (float16/float32)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"
INDEX_SCHEMA_VERSION = 3

SUPPORTED_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
}


@dataclass
class IndexBundle:
    """Loaded unique embedding matrix (cast to float32 for scoring) and view metadata."""

    embeddings: np.ndarray
    metadata: dict
    index_dir: Path
    size_bytes: int
    storage_dtype: str


def directory_size_bytes(path: Path) -> int:
    """Sum file sizes directly inside a directory."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _validate_frame_emb_rows(frames: list[dict], num_embs: int) -> None:
    """Validate frame/view metadata references into the embedding matrix.

    Supports both legacy 1:1 indexes (no 'emb_row' key, requiring len(frames) == num_embs)
    and deduplicated schema v3 indexes (every row specifies 0 <= emb_row < num_embs).
    """
    if not frames:
        raise ValueError("Metadata 'frames' must be non-empty")
    has_emb_row = any("emb_row" in f for f in frames)
    if has_emb_row:
        for i, f in enumerate(frames):
            if "emb_row" not in f:
                raise ValueError(f"Mixed emb_row metadata at view index {i}")
            er = int(f["emb_row"])
            if not (0 <= er < num_embs):
                raise ValueError(
                    f"View {i} references out-of-range emb_row={er} (num_embs={num_embs})"
                )
    elif len(frames) != num_embs:
        raise ValueError(
            f"Metadata frame/view count ({len(frames)}) != embedding rows ({num_embs})"
        )


def save_index(
    out_dir: Path,
    embeddings: np.ndarray,
    metadata: dict,
    dtype: str = "float16",
) -> int:
    """Save L2-normalized embeddings (float16 or float32) and metadata JSON."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported storage dtype '{dtype}'. Choose from {sorted(SUPPORTED_DTYPES)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    emb_f32 = np.asarray(embeddings, dtype=np.float32)
    if emb_f32.ndim != 2 or emb_f32.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings array, got shape {emb_f32.shape}")
    if not np.isfinite(emb_f32).all():
        raise ValueError("Embeddings contain NaN or Inf values")

    frames = metadata.get("frames", [])
    _validate_frame_emb_rows(frames, emb_f32.shape[0])

    emb_out = emb_f32.astype(SUPPORTED_DTYPES[dtype])
    meta_out = {**metadata, "storage_dtype": dtype, "unique_embeddings": int(emb_f32.shape[0])}

    emb_path = out_dir / EMBEDDINGS_FILENAME
    meta_path = out_dir / METADATA_FILENAME
    np.save(emb_path, emb_out)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, separators=(",", ":"))

    return directory_size_bytes(out_dir)


def load_index(index_dir: Path) -> IndexBundle:
    """Load and validate an index saved by save_index() (supports schemas v1, v2, v3)."""
    if not index_dir.exists() or not index_dir.is_dir():
        raise FileNotFoundError(f"Index directory not found: {index_dir}")

    emb_path = index_dir / EMBEDDINGS_FILENAME
    meta_path = index_dir / METADATA_FILENAME
    if not emb_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Incomplete index in {index_dir}: expected {EMBEDDINGS_FILENAME} and {METADATA_FILENAME}"
        )

    raw_emb = np.load(emb_path, allow_pickle=False)
    storage_dtype = str(raw_emb.dtype)
    embeddings = raw_emb.astype(np.float32, copy=False)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(f"Invalid embeddings shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Loaded embeddings contain NaN or Inf values")

    frames = metadata.get("frames", [])
    _validate_frame_emb_rows(frames, embeddings.shape[0])

    expected_dim = metadata.get("embedding_dim")
    if expected_dim is not None and embeddings.shape[1] != expected_dim:
        raise ValueError(
            f"Embedding dim mismatch: metadata={expected_dim}, array={embeddings.shape[1]}"
        )

    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms < 1e-6):
        raise ValueError("Loaded embeddings contain zero-norm vectors")
    if not np.allclose(norms, 1.0, atol=1e-2):
        embeddings = embeddings / norms[:, None]

    return IndexBundle(
        embeddings=embeddings,
        metadata=metadata,
        index_dir=index_dir,
        size_bytes=directory_size_bytes(index_dir),
        storage_dtype=storage_dtype,
    )
