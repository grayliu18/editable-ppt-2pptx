"""Real-ESRGAN CUDA subprocess runner for 4K upscaling."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Real-ESRGAN on CUDA and write one image.")
    parser.add_argument("--input", required=True, help="Input image path.")
    parser.add_argument("--output", required=True, help="Output image path.")
    parser.add_argument("--model", default="realesr-general-x4v3", help="Real-ESRGAN model architecture name.")
    parser.add_argument("--model-path", required=True, help="Real-ESRGAN model weights path.")
    parser.add_argument("--outscale", type=float, default=4.0, help="Requested output scale.")
    parser.add_argument("--tile", type=int, default=512, help="Tile size; 0 disables tiling.")
    parser.add_argument("--tile-pad", type=int, default=10, help="Tile padding.")
    parser.add_argument("--pre-pad", type=int, default=0, help="Input pre-padding.")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU id.")
    parser.add_argument("--site-packages", help="Extra site-packages directory for Real-ESRGAN packages.")
    parser.add_argument("--fp32", action="store_true", help="Use fp32 instead of fp16.")
    return parser.parse_args()


def _add_site_packages(site_packages: str | None) -> None:
    if not site_packages:
        return
    path = str(Path(site_packages).expanduser())
    if path not in sys.path:
        sys.path.insert(0, path)


def _build_model(model_name: str):
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact

    normalized = model_name.strip()
    if normalized == "realesr-general-x4v3":
        return SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_conv=32,
            upscale=4,
            act_type="prelu",
        )
    raise RuntimeError(f"Unsupported Real-ESRGAN model: {model_name}")


def main() -> int:
    args = _parse_args()
    _add_site_packages(args.site_packages)

    import cv2
    import torch
    from realesrgan import RealESRGANer

    if not torch.cuda.is_available() or torch.cuda.device_count() <= args.gpu_id:
        raise RuntimeError("CUDA is not available for Real-ESRGAN; refusing CPU mode")

    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model_path)
    if not input_path.exists():
        raise RuntimeError(f"Input image not found: {input_path}")
    if not model_path.exists():
        raise RuntimeError(f"Model weights not found: {model_path}")

    image = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Failed to read input image: {input_path}")

    started = time.perf_counter()
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(model_path),
        model=_build_model(args.model),
        tile=max(0, int(args.tile)),
        tile_pad=max(0, int(args.tile_pad)),
        pre_pad=max(0, int(args.pre_pad)),
        half=not args.fp32,
        gpu_id=args.gpu_id,
    )
    output, _ = upsampler.enhance(image, outscale=args.outscale)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(f"Failed to write output image: {output_path}")

    result = {
        "model": args.model,
        "input": [int(image.shape[1]), int(image.shape[0])],
        "output": [int(output.shape[1]), int(output.shape[0])],
        "outscale": args.outscale,
        "tile": args.tile,
        "fp32": bool(args.fp32),
        "seconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
