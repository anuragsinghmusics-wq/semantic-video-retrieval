"""CLIP embedding encoder wrapper compatible with transformers 4.x and 5.x."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEFAULT_MODEL_ID = "openai/clip-vit-base-patch32"


def select_device(requested: str = "auto") -> torch.device:
    """Resolve compute device from 'auto', 'cpu', 'cuda', or 'mps'."""
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def unwrap_feature_tensor(output: object) -> torch.Tensor:
    """Extract projected embedding tensor across transformers 4.x and 5.x outputs.

    In transformers 5.x, CLIPModel.get_image_features() and get_text_features()
    return a BaseModelOutputWithPooling whose .pooler_output holds the projected
    multimodal embedding; transformers 4.x returned a Tensor directly.
    """
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)!r}")


def _resolve_model_revision(model: CLIPModel, model_id: str) -> str:
    """Best-effort lookup of the exact Hugging Face commit SHA / weight identifier."""
    commit_hash = getattr(model.config, "_commit_hash", None)
    if isinstance(commit_hash, str) and commit_hash:
        return commit_hash

    cache_key = "models--" + model_id.replace("/", "--")
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_key / "refs" / "main"
    if hub_root.exists():
        rev = hub_root.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    return "unknown"


class ClipEncoder:
    """Encodes images and text into L2-normalized vectors in CLIP's shared space."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.revision = _resolve_model_revision(self.model, model_id)
        self.embedding_dim = int(self.model.config.projection_dim)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Encode PIL RGB images into L2-normalized float32 embeddings [N, D]."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            raw_out = self.model.get_image_features(pixel_values=pixel_values)
            feats = unwrap_feature_tensor(raw_out)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode text strings into L2-normalized float32 embeddings [Q, D]."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            inputs = self.processor(
                text=batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            raw_out = self.model.get_text_features(**inputs)
            feats = unwrap_feature_tensor(raw_out)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
