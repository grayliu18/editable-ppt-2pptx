"""Command-line entry point for 2pptx open-source core conversion."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as _config  # noqa: E402, F401 - loads .env before reading env vars
from ai_image_removal import DEFAULT_BASE_URL as AI_DEFAULT_BASE_URL  # noqa: E402
from llm_textbox_merge import DEFAULT_BASE_URL as LLM_DEFAULT_BASE_URL  # noqa: E402
from llm_textbox_merge import DEFAULT_MODEL as LLM_DEFAULT_MODEL  # noqa: E402
from processor import (  # noqa: E402
    DEFAULT_PPTX_FONT_NAME,
    PageRemovalError,
    process_file,
    process_watermark_only_file,
    resolve_export_options,
)

SUPPORTED_INPUT_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="2pptx",
        description=(
            "Convert slide images and PDFs to PowerPoint with editable text. "
            "For individually movable images and icons, use Full-element conversion at https://2pptx.com."
        ),
    )
    parser.add_argument("input", help="Input PDF or slide image path (.pdf, .png, .jpg, .jpeg, .webp).")
    parser.add_argument(
        "-o",
        "--output",
        help="Output .pptx path (default: <input_stem>.pptx in the current directory).",
    )
    parser.add_argument(
        "--hd",
        action="store_true",
        help="Normal HD lossless export (300 DPI PDF render, max 6000px long edge, PNG background).",
    )
    parser.add_argument(
        "--merge-textboxes",
        action="store_true",
        help="Merge related OCR lines into cohesive PowerPoint textboxes using layout analysis (+ optional LLM).",
    )
    parser.add_argument(
        "--llm-merge-mode",
        choices=["rule_only", "candidate_llm", "full_page_llm", "full_page_vision_llm"],
        default="candidate_llm",
        help="Textbox merge strategy when --merge-textboxes is enabled (default: candidate_llm).",
    )
    parser.add_argument(
        "--clean-mode",
        choices=["off", "standard", "hd_4k"],
        default="off",
        help="AI textless background mode via OpenAI-compatible image API ('standard' or 'hd_4k').",
    )
    parser.add_argument(
        "--ai-base-url",
        help=f"OpenAI-compatible image API base URL (env: AI_REMOVAL_BASE_URL, default: {AI_DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--ai-api-key",
        help="OpenAI-compatible image API key (env: AI_REMOVAL_API_KEY or OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--ai-model",
        help="Image edit model ID, required for AI clean mode (env: AI_REMOVAL_MODEL).",
    )
    parser.add_argument(
        "--ai-size",
        help="Image size parameter passed to the OpenAI-compatible endpoint (env: AI_REMOVAL_SIZE, default: auto).",
    )
    parser.add_argument(
        "--ai-prompt",
        help="Custom prompt override for AI text removal.",
    )
    parser.add_argument(
        "--llm-base-url",
        help=f"OpenAI-compatible LLM base URL for textbox merge (env: OCR_TEXTBOX_MERGE_LLM_BASE_URL, default: {LLM_DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--llm-api-key",
        help="OpenAI-compatible LLM API key for textbox merge (env: OCR_TEXTBOX_MERGE_LLM_API_KEY or OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--llm-model",
        help=f"OpenAI-compatible LLM model for textbox merge (env: OCR_TEXTBOX_MERGE_LLM_MODEL, default: {LLM_DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--llm-vision-model",
        help="Optional vision model for --llm-merge-mode full_page_vision_llm (env: OCR_TEXTBOX_MERGE_LLM_VISION_MODEL).",
    )
    parser.add_argument(
        "--watermark-only",
        action="store_true",
        help="Only remove bottom-right NotebookLM / Gemini Notebook watermarks and export lossless PNG PPTX.",
    )
    parser.add_argument(
        "--keep-watermark",
        action="store_true",
        help="Keep bottom-right NotebookLM / Gemini Notebook watermark text instead of auto-removing it.",
    )
    parser.add_argument(
        "--font",
        default=DEFAULT_PPTX_FONT_NAME,
        help=f"Default export font name in PowerPoint (default: {DEFAULT_PPTX_FONT_NAME}).",
    )
    parser.add_argument(
        "--inpaint-max-size",
        type=int,
        default=800,
        help="Max crop dimension sent to IOPaint in pixels (default: 800).",
    )
    parser.add_argument(
        "--inpaint-crop-padding",
        type=int,
        default=128,
        help="Context padding around text masks for IOPaint in pixels (default: 128).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")
    return parser


def _build_ai_config(args: argparse.Namespace) -> dict | None:
    if args.watermark_only or args.clean_mode == "off":
        return None
    api_key = (
        args.ai_api_key
        or os.getenv("AI_REMOVAL_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise ValueError(
            f"--clean-mode {args.clean_mode} requires an OpenAI-compatible API key "
            "(pass --ai-api-key or set AI_REMOVAL_API_KEY / OPENAI_API_KEY)."
        )
    model = (args.ai_model or os.getenv("AI_REMOVAL_MODEL") or "").strip()
    if not model:
        raise ValueError(f"--clean-mode {args.clean_mode} requires --ai-model or AI_REMOVAL_MODEL.")
    config: dict = {
        "enabled": True,
        "api_key": api_key,
        "base_url": (args.ai_base_url or os.getenv("AI_REMOVAL_BASE_URL") or AI_DEFAULT_BASE_URL).strip(),
        "model": model,
        "openai_size": (args.ai_size or os.getenv("AI_REMOVAL_SIZE") or "auto").strip(),
    }
    if args.ai_prompt:
        config["prompt_template"] = args.ai_prompt
    return config


def _build_llm_merge_config(args: argparse.Namespace) -> dict | None:
    if not args.merge_textboxes:
        return None
    if args.llm_merge_mode == "rule_only":
        return {"merge_mode": "rule_only"}

    config: dict = {"merge_mode": args.llm_merge_mode}
    api_key = (
        args.llm_api_key
        or os.getenv("OCR_TEXTBOX_MERGE_LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if api_key:
        config["api_key"] = api_key
    base_url = (args.llm_base_url or os.getenv("OCR_TEXTBOX_MERGE_LLM_BASE_URL") or "").strip()
    if base_url:
        config["base_url"] = base_url
    model = (args.llm_model or os.getenv("OCR_TEXTBOX_MERGE_LLM_MODEL") or "").strip()
    if model:
        config["model"] = model
    vision_model = (args.llm_vision_model or os.getenv("OCR_TEXTBOX_MERGE_LLM_VISION_MODEL") or "").strip()
    if vision_model:
        config["vision_model"] = vision_model
    return config


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path}")
    if input_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
        parser.error(f"Unsupported input format '{input_path.suffix}'. Supported: {sorted(SUPPORTED_INPUT_SUFFIXES)}")

    output_path = Path(args.output) if args.output else Path(f"{input_path.stem}.pptx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_options = resolve_export_options(hd=args.hd, ai_background_mode=args.clean_mode)

    def report_progress(message: str) -> None:
        print(message, flush=True)

    try:
        ai_config = _build_ai_config(args)
    except ValueError as exc:
        parser.error(str(exc))

    common_options = {
        "progress_callback": report_progress,
        "pdf_dpi": export_options["pdf_dpi"],
        "pdf_max_long_edge_px": export_options["pdf_max_long_edge_px"],
        "inpaint_max_size": args.inpaint_max_size,
        "inpaint_crop_padding": args.inpaint_crop_padding,
    }
    try:
        if args.watermark_only:
            pages = process_watermark_only_file(
                str(input_path), str(output_path), background_image_format="png", **common_options,
            )
        else:
            pages = process_file(
                str(input_path), str(output_path),
                remove_notebooklm_watermark=not args.keep_watermark,
                ocr_textbox_merge_beta=args.merge_textboxes,
                background_image_format=export_options["background_image_format"],
                llm_merge_config=_build_llm_merge_config(args),
                ai_background_mode=args.clean_mode,
                ai_image_removal_config=ai_config,
                export_font_name=args.font,
                **common_options,
            )
    except PageRemovalError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Done: {output_path} ({pages} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
