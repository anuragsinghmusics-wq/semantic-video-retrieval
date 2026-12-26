"""Memory-lean export & INT8 dynamic quantization of SigLIP-B/16-224 to ONNX Runtime.

Exports text and vision towers separately (freeing PyTorch memory between steps)
so peak RAM remains manageable on 8 GB laptops.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoProcessor


class _TextWrapper(nn.Module):
    def __init__(self, siglip: nn.Module) -> None:
        super().__init__()
        self.text_model = siglip.text_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.text_model(input_ids=input_ids, return_dict=True)
        return out.pooler_output


class _VisionWrapper(nn.Module):
    def __init__(self, siglip: nn.Module) -> None:
        super().__init__()
        self.vision_model = siglip.vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_model(pixel_values=pixel_values, return_dict=True)
        return out.pooler_output


def export_text(model_id: str, out_dir: Path, quantize: bool) -> None:
    fp32_path = out_dir / "text_fp32.onnx"
    int8_path = out_dir / "text_int8.onnx"
    if not fp32_path.exists():
        print(f"[export] Loading {model_id} for text tower...")
        model = AutoModel.from_pretrained(model_id).eval()
        proc = AutoProcessor.from_pretrained(model_id)
        max_len = int(getattr(model.config.text_config, "max_position_embeddings", 64))
        dummy = proc(
            text=["a photo of a bus"],
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )["input_ids"]
        wrapper = _TextWrapper(model).eval()
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            input_names=["input_ids"],
            output_names=["text_embeds"],
            dynamic_axes={"input_ids": {0: "batch"}, "text_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        print(f"[export] Wrote {fp32_path} ({fp32_path.stat().st_size/1e6:.1f} MB)")
        del wrapper, model, dummy
        gc.collect()
    if quantize and not int8_path.exists():
        print(f"[quant] Dynamic INT8 quantizing {fp32_path.name}...")
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
        )
        print(f"[quant] Wrote {int8_path} ({int8_path.stat().st_size/1e6:.1f} MB)")
        gc.collect()


def export_vision(model_id: str, out_dir: Path, quantize: bool) -> None:
    fp32_path = out_dir / "vision_fp32.onnx"
    int8_path = out_dir / "vision_int8.onnx"
    if not fp32_path.exists():
        print(f"[export] Loading {model_id} for vision tower...")
        model = AutoModel.from_pretrained(model_id).eval()
        dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
        wrapper = _VisionWrapper(model).eval()
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        print(f"[export] Wrote {fp32_path} ({fp32_path.stat().st_size/1e6:.1f} MB)")
        del wrapper, model, dummy
        gc.collect()
    if quantize and not int8_path.exists():
        print(f"[quant] Dynamic INT8 quantizing {fp32_path.name}...")
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
        )
        print(f"[quant] Wrote {int8_path} ({int8_path.stat().st_size/1e6:.1f} MB)")
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/siglip-base-patch16-224")
    parser.add_argument("--out", default=".onnx_cache/siglip-base-patch16-224")
    parser.add_argument("--tower", choices=("text", "vision", "both"), default="both")
    parser.add_argument("--no-quant", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    quant = not args.no_quant
    if args.tower in ("text", "both"):
        export_text(args.model, out_dir, quantize=quant)
    if args.tower in ("vision", "both"):
        export_vision(args.model, out_dir, quantize=quant)


if __name__ == "__main__":
    main()
