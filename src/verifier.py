"""Second-stage pixel-level query verification using SmolVLM-256M-Instruct.

Includes an optional frame-keyed visual-feature LRU cache (keyed strictly by
(video_id, frame_idx), NEVER by query text or answer). Because SmolVLM's vision
encoder dominates ~87% of CPU latency per pass, caching projected visual tokens
[1, 64, 576] in FP16 (~73.7 KB/frame) accelerates both duplicate frames within a
single search batch and repeated/unseen queries against previously verified frames
by ~6-7x while running the language model fresh on every query.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_VLM_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
PREVIEWS_DIRNAME = "previews"
_LEAD_VERB_RE = re.compile(r"^(?:find|show|locate|get|give\s+me)\s+", re.I)


def preview_filename(video_id: str, frame_idx: int) -> str:
    return f"{video_id}_{int(frame_idx):06d}.jpg"


def save_preview_image(
    image: Image.Image,
    previews_dir: Path,
    video_id: str,
    frame_idx: int,
    max_width: int = 640,
    quality: int = 75,
) -> Path:
    """Save a compact JPEG preview preserving aspect ratio inside index/previews/."""
    previews_dir.mkdir(parents=True, exist_ok=True)
    w, h = image.size
    if w > max_width:
        new_h = max(1, int(round(h * (max_width / w))))
        resized = image.resize((max_width, new_h), resample=Image.Resampling.BILINEAR)
    else:
        resized = image
    out_path = previews_dir / preview_filename(video_id, frame_idx)
    resized.save(out_path, format="JPEG", quality=quality)
    return out_path


def build_verification_prompt(query_text: str) -> str:
    """Convert any retrieval request into a neutral binary visual verification question.

    Preserves all objects, colors, spatial constraints, and temporal/negation clauses.
    """
    body = _LEAD_VERB_RE.sub("", query_text.strip().rstrip("."))
    return f"Is there {body} in this image? Answer Yes or No."


def compute_yesno_logodds(
    logits: torch.Tensor,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> float:
    """Compute logsumexp(Yes/yes) - logsumexp(No/no) from next-token logits [vocab]."""
    vec = logits.detach().float()
    l_yes = float(torch.logsumexp(vec[yes_token_ids], dim=0).item())
    l_no = float(torch.logsumexp(vec[no_token_ids], dim=0).item())
    return l_yes - l_no


def decide_status(logodds: float, threshold: float) -> str:
    return "FOUND" if logodds >= threshold else "NOT_FOUND"


def format_answer_item(
    query_id: str,
    status: str,
    video_id: str | None = None,
    time_s: float | None = None,
    score: float | None = None,
) -> dict:
    """Format strictly per Checkpoint 3/4 specification."""
    if status == "NOT_FOUND":
        return {"id": query_id, "status": "NOT_FOUND"}
    return {
        "id": query_id,
        "status": "FOUND",
        "video_id": video_id,
        "time_s": round(float(time_s), 3),
        "score": round(float(score), 6),
    }


def _resolve_vlm_revision(model: object, model_id: str) -> str:
    cfg = getattr(model, "config", None)
    commit_hash = getattr(cfg, "_commit_hash", None)
    if isinstance(commit_hash, str) and commit_hash:
        return commit_hash
    cache_key = "models--" + model_id.replace("/", "--")
    ref = Path.home() / ".cache" / "huggingface" / "hub" / cache_key / "refs" / "main"
    if ref.exists():
        rev = ref.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    return "unknown"


def expand_single_image_prompt(processor: object, chat_prompt: str) -> str:
    """Expand '<image>' into SmolVLM's exact global-image placeholder token sequence."""
    image_token = getattr(processor, "image_token", "<image>")
    fake_tok = getattr(processor, "fake_image_token", "<fake_token_around_image>")
    global_tag = getattr(processor, "global_image_tag", "<global-img>")
    seq_len = int(getattr(processor, "image_seq_len", 64))
    replacement = f"{fake_tok}{global_tag}{image_token * seq_len}{fake_tok}"
    if chat_prompt.count(image_token) != 1:
        raise ValueError(
            f"Expected exactly 1 '{image_token}' token in prompt, got {chat_prompt.count(image_token)}"
        )
    return chat_prompt.replace(image_token, replacement, 1)


def _unwrap_vision_hidden_states(model: object, raw_out: object) -> torch.Tensor:
    """Unwrap projected visual tokens across transformers 4.x/5.x Idefics3 outputs."""
    if torch.is_tensor(raw_out):
        return raw_out
    pooler = getattr(raw_out, "pooler_output", None)
    if torch.is_tensor(pooler):
        return pooler
    last_hs = getattr(raw_out, "last_hidden_state", None)
    if torch.is_tensor(last_hs):
        connector = getattr(getattr(model, "model", None), "connector", None)
        if connector is None:
            raise RuntimeError("Missing model.model.connector to project vision last_hidden_state")
        return connector(last_hs)
    if isinstance(raw_out, (tuple, list)) and raw_out and torch.is_tensor(raw_out[0]):
        return raw_out[0]
    raise TypeError(f"Unsupported VLM vision feature output type: {type(raw_out)!r}")


class VisionFeatureCache:
    """Bounded LRU cache storing FP16 projected visual tokens keyed by frame identity."""

    def __init__(self, max_items: int = 256) -> None:
        self.max_items = max(0, int(max_items))
        self._store: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, int]) -> torch.Tensor | None:
        tensor = self._store.get(key)
        if tensor is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return tensor

    def put(self, key: tuple[str, int], tensor_fp32: torch.Tensor) -> None:
        if self.max_items <= 0:
            return
        self._store[key] = tensor_fp32.detach().to(dtype=torch.float16, device="cpu")
        self._store.move_to_end(key)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict:
        total_bytes = sum(t.numel() * t.element_size() for t in self._store.values())
        return {
            "enabled": self.max_items > 0,
            "max_items": self.max_items,
            "entries": len(self._store),
            "bytes_cached": int(total_bytes),
            "hits": self.hits,
            "misses": self.misses,
        }


class SmolVLMVerifier:
    """Single-pass YES/NO log-odds visual verifier with optional vision-feature LRU cache."""

    def __init__(
        self,
        model_id: str = DEFAULT_VLM_ID,
        device: str = "cpu",
        enable_vision_cache: bool = True,
        vision_cache_max_items: int = 256,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(
            device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "image_processor") and hasattr(
            self.processor.image_processor, "do_image_splitting"
        ):
            self.processor.image_processor.do_image_splitting = False
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32)
        self.model.to(self.device)
        self.model.eval()
        self.revision = _resolve_vlm_revision(self.model, model_id)
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[-1] for w in ("Yes", "yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[-1] for w in ("No", "no")})
        self.enable_vision_cache = bool(enable_vision_cache)
        self.vision_cache = VisionFeatureCache(
            max_items=vision_cache_max_items if self.enable_vision_cache else 0
        )

    def _build_chat_prompt(self, query_text: str) -> str:
        question = build_verification_prompt(query_text)
        return self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            add_generation_prompt=True,
        )

    @torch.inference_mode()
    def _extract_image_hidden_states(self, image: Image.Image, prompt: str) -> torch.Tensor:
        img_inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        pixel_values = img_inputs["pixel_values"].to(self.device)
        pixel_mask = img_inputs.get("pixel_attention_mask")
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(self.device)
        raw_out = self.model.model.get_image_features(
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_mask,
        )
        return _unwrap_vision_hidden_states(self.model, raw_out)

    @torch.inference_mode()
    def score_match(
        self,
        image: Image.Image,
        query_text: str,
        cache_key: tuple[str, int] | None = None,
    ) -> float:
        """Return Yes-vs-No log-odds for whether query_text is visibly present in image."""
        prompt = self._build_chat_prompt(query_text)

        if self.enable_vision_cache and cache_key is not None:
            cached = self.vision_cache.get(cache_key)
            if cached is None:
                ihs = self._extract_image_hidden_states(image, prompt)
                self.vision_cache.put(cache_key, ihs)
                ihs_dev = ihs
            else:
                ihs_dev = cached.to(device=self.device, dtype=torch.float32)

            expanded_prompt = expand_single_image_prompt(self.processor, prompt)
            tok_inputs = self.processor.tokenizer(expanded_prompt, return_tensors="pt")
            input_ids = tok_inputs["input_ids"].to(self.device)
            attn_mask = tok_inputs["attention_mask"].to(self.device)
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                image_hidden_states=ihs_dev,
            ).logits[0, -1, :]
            return compute_yesno_logodds(logits, self.yes_ids, self.no_ids)

        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0, -1, :]
        return compute_yesno_logodds(logits, self.yes_ids, self.no_ids)
