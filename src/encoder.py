"""Vision-language embedding encoder wrapper for CLIP and SigLIP (transformers 4.x/5.x)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DEFAULT_MODEL_ID = "google/siglip-base-patch16-224"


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

    In transformers 5.x, get_image_features() and get_text_features() return a
    BaseModelOutputWithPooling whose .pooler_output holds the projected
    multimodal embedding; transformers 4.x returned a Tensor directly.
    """
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported vision-language feature output type: {type(output)!r}")


def _resolve_model_revision(model: object, model_id: str) -> str:
    """Best-effort lookup of the exact Hugging Face commit SHA / weight identifier."""
    cfg = getattr(model, "config", None)
    commit_hash = getattr(cfg, "_commit_hash", None)
    if isinstance(commit_hash, str) and commit_hash:
        return commit_hash

    cache_key = "models--" + model_id.replace("/", "--")
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_key / "refs" / "main"
    if hub_root.exists():
        rev = hub_root.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    return "unknown"


def _resolve_input_size(image_processor: object) -> tuple[int, int]:
    crop_cfg = getattr(image_processor, "crop_size", None)
    if isinstance(crop_cfg, dict) and "width" in crop_cfg and "height" in crop_cfg:
        return (int(crop_cfg["width"]), int(crop_cfg["height"]))
    size_cfg = getattr(image_processor, "size", None)
    if isinstance(size_cfg, dict):
        if "width" in size_cfg and "height" in size_cfg:
            return (int(size_cfg["width"]), int(size_cfg["height"]))
        if "shortest_edge" in size_cfg:
            s = int(size_cfg["shortest_edge"])
            return (s, s)
    return (224, 224)


class ClipEncoder:
    """Encodes images and text into L2-normalized vectors in a shared multimodal space.

    Supports both CLIP (e.g., openai/clip-vit-base-patch32) and SigLIP
    (e.g., google/siglip-base-patch16-224) through transformers AutoModel/AutoProcessor.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.revision = _resolve_model_revision(self.model, model_id)
        cfg = self.model.config
        self.model_type = str(getattr(cfg, "model_type", "")).lower()
        self.is_siglip = "siglip" in self.model_type
        proj_dim = getattr(cfg, "projection_dim", None)
        if proj_dim is None:
            proj_dim = getattr(getattr(cfg, "text_config", None), "hidden_size", None)
        if proj_dim is None:
            proj_dim = getattr(getattr(cfg, "vision_config", None), "hidden_size", 512)
        self.embedding_dim = int(proj_dim)
        self.input_size = _resolve_input_size(self.processor.image_processor)
        self.logit_scale = (
            float(self.model.logit_scale.detach().float().cpu().item())
            if hasattr(self.model, "logit_scale")
            else None
        )
        self.logit_bias = (
            float(self.model.logit_bias.detach().float().cpu().item())
            if hasattr(self.model, "logit_bias")
            else None
        )
        # SigLIP was pretrained with fixed padding="max_length" (64 tokens).
        self.text_padding: bool | str = "max_length" if self.is_siglip else True
        self.text_max_length: int | None = (
            int(getattr(getattr(cfg, "text_config", None), "max_position_embeddings", 64))
            if self.is_siglip
            else None
        )

    @torch.inference_mode()
    def encode_images(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
        disable_center_crop: bool = False,
    ) -> np.ndarray:
        """Encode PIL RGB images into L2-normalized float32 embeddings [N, D]."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        proc_has_cc = bool(getattr(self.processor.image_processor, "do_center_crop", False))
        for start in range(0, len(images), batch_size):
            batch = list(images[start : start + batch_size])
            if disable_center_crop and proc_has_cc:
                target_w, target_h = self.input_size
                batch = [
                    img.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)
                    if img.size != (target_w, target_h)
                    else img
                    for img in batch
                ]
                inputs = self.processor(
                    images=batch,
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                )
            else:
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
            tok_kwargs: dict = {
                "text": batch,
                "padding": self.text_padding,
                "truncation": True,
                "return_tensors": "pt",
            }
            if self.text_max_length is not None:
                tok_kwargs["max_length"] = self.text_max_length
            inputs = self.processor(**tok_kwargs)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            raw_out = self.model.get_text_features(**inputs)
            feats = unwrap_feature_tensor(raw_out)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
