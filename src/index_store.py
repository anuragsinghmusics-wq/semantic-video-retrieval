"""Disk-backed embedding index persistence and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"
INDEX_SCHEMA_VERSION = 1


@dataclass
class IndexBundle:
    """Loaded frame embedding matrix and companion metadata."""

    embeddings: np.ndarray
    metadata: dict
    index_dir: Path
    size_bytes: int


def directory_size_bytes(path: Path) -> int:
    """Sum file sizes directly inside a directory."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def save_index(out_dir: Path, embeddings: np.ndarray, metadata: dict) -> int:
    """Save L2-normalized float32 embeddings and metadata JSON to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings array, got shape {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError("Embeddings contain NaN or Inf values")

    frames = metadata.get("frames", [])
    if len(frames) != emb.shape[0]:
        raise ValueError(
            f"Metadata frame count ({len(frames)}) != embedding rows ({emb.shape[0]})"
        )

    emb_path = out_dir / EMBEDDINGS_FILENAME
    meta_path = out_dir / METADATA_FILENAME
    np.save(emb_path, emb)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return directory_size_bytes(out_dir)


def load_index(index_dir: Path) -> IndexBundle:
    """Load and validate an index saved by save_index()."""
    if not index_dir.exists() or not index_dir.is_dir():
        raise FileNotFoundError(f"Index directory not found: {index_dir}")

    emb_path = index_dir / EMBEDDINGS_FILENAME
    meta_path = index_dir / METADATA_FILENAME
    if not emb_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Incomplete index in {index_dir}: expected {EMBEDDINGS_FILENAME} and {METADATA_FILENAME}"
        )

    embeddings = np.load(emb_path, allow_pickle=False).astype(np.float32, copy=False)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(f"Invalid embeddings shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Loaded embeddings contain NaN or Inf values")

    frames = metadata.get("frames", [])
    if len(frames) != embeddings.shape[0]:
        raise ValueError(
            f"Index mismatch: {len(frames)} metadata frames vs {embeddings.shape[0]} embeddings"
        )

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
    )
