"""Second-stage pixel-level query verification using SmolVLM-256M-Instruct."""

from __future__ import annotations

import re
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
    """Format strictly per Checkpoint 3 specification."""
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


class SmolVLMVerifier:
    """Single-pass YES/NO log-odds visual verifier for candidate frames."""

    def __init__(self, model_id: str = DEFAULT_VLM_ID, device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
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

    @torch.inference_mode()
    def score_match(self, image: Image.Image, query_text: str) -> float:
        """Return Yes-vs-No log-odds for whether query_text is visibly present in image."""
        question = build_verification_prompt(query_text)
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            add_generation_prompt=True,
        )
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0, -1, :]
        return compute_yesno_logodds(logits, self.yes_ids, self.no_ids)
