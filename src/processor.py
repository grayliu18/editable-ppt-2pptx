"""
Headless processor - pipeline entry point for OCR + Inpaint + PPTX.
"""

from __future__ import annotations

import base64
import inspect
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from ai_image_removal import submit_ai_image_removal, upscale_ai_image_to_4k
from config import PIL_MAX_IMAGE_PIXELS
from inpaint import (
    call_inpaint_api,
    choose_inpaint_blur_radius,
    choose_inpaint_max_size,
    create_mask_from_boxes,
    filter_text_boxes_for_output,
)
from layout_regions import detect_layout_regions
from llm_textbox_merge import get_llm_merge_decider
from ocr import detect_text_regions
from pptx_gen import generate_pptx
from textbox_merge import merge_ocr_textboxes_with_layout
from watermarks import bottom_right_notebook_watermark_kind

logger = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = PIL_MAX_IMAGE_PIXELS

# Font path for fitting
FONT_DIR = os.getenv("FONT_DIR", r"C:\Windows\Fonts")
DEFAULT_FONT = "msyh.ttc"  # Microsoft YaHei
DEFAULT_PPTX_FONT_NAME = "微软雅黑"
CJK_FONT_FALLBACKS = (
    "msyh.ttc",
    "msyh.ttf",
    "Microsoft YaHei.ttf",
    "Microsoft YaHei UI.ttf",
    "SourceHanSansCN-Regular.otf",
    "SourceHanSansSC-Regular.otf",
    "SourceHanSansCN-VF.otf",
    "SourceHanSansSC-VF.otf",
    "SourceHanSans-VF.otf",
    "simsun.ttc",
    "simhei.ttf",
    "NotoSansCJK-Regular.ttc",
    "NotoSansCJKsc-Regular.otf",
    "NotoSansSC-Regular.otf",
    "NotoSansCJK-Regular.otf",
    "Noto Serif CJK SC Regular.otf",
    "NotoSerifCJK-Regular.ttc",
    "wqy-microhei.ttc",
    "wqy-zenhei.ttc",
    "DroidSansFallbackFull.ttf",
    "DroidSansFallback.ttf",
)
FONT_NAME_CANDIDATES = {
    "微软雅黑": ("msyh.ttc", "msyh.ttf", "Microsoft YaHei.ttf", "Microsoft YaHei UI.ttf"),
    "Source Han Sans CN": (
        "SourceHanSansCN-Regular.otf",
        "SourceHanSansSC-Regular.otf",
        "SourceHanSansCN-VF.otf",
        "SourceHanSansSC-VF.otf",
        "SourceHanSans-VF.otf",
        "NotoSansCJK-Regular.ttc",
        "NotoSansCJKsc-Regular.otf",
        "NotoSansSC-Regular.otf",
    ),
    "宋体": ("simsun.ttc", "simsun.ttf"),
    "黑体": ("simhei.ttf", "simhei.ttc"),
    "楷体": ("simkai.ttf",),
    "仿宋": ("simfang.ttf",),
    "Arial": ("arial.ttf", "Arial.ttf", "Arial Unicode.ttf"),
    "Times New Roman": ("times.ttf", "Times New Roman.ttf"),
}

STANDARD_PDF_MAX_LONG_EDGE_PX = 4096
HIGH_RES_PDF_MAX_LONG_EDGE_PX = 6000


class PageRemovalError(RuntimeError):
    """A requested background operation failed on a specific input page."""


@contextmanager
def _removal_step(page_number: int, total_pages: int, stage: str):
    try:
        yield
    except Exception as exc:
        raise PageRemovalError(f"第 {page_number}/{total_pages} 页 {stage}失败：{exc}") from exc


def resolve_export_options(
    hd: bool = False,
    ai_background_mode: str = "off",
) -> dict:
    """Resolve PDF render resolution and slide background image format."""
    ai_background_mode = str(ai_background_mode or "off").strip().lower()
    if hd:
        return {
            "pdf_dpi": 300,
            "pdf_max_long_edge_px": HIGH_RES_PDF_MAX_LONG_EDGE_PX,
            "background_image_format": "png",
        }
    return {
        "pdf_dpi": 200,
        "pdf_max_long_edge_px": (
            HIGH_RES_PDF_MAX_LONG_EDGE_PX
            if ai_background_mode == "hd_4k"
            else STANDARD_PDF_MAX_LONG_EDGE_PX
        ),
        "background_image_format": "jpeg",
    }


def _submit_ai_image_removal_with_usage(
    image: Image.Image,
    mode: str,
    config: dict,
    usage_output: dict | None,
) -> Image.Image:
    parameters = inspect.signature(submit_ai_image_removal).parameters
    if len(parameters) >= 4:
        return submit_ai_image_removal(image, mode, config, usage_output)
    return submit_ai_image_removal(image, mode, config)


def _clear_paddle_cuda_cache():
    try:
        import paddle
        paddle.device.cuda.empty_cache()
    except Exception:
        pass


def _llm_merge_mode_from_config(config: dict | None) -> str:
    mode = str((config or {}).get("merge_mode") or "candidate_llm").strip()
    if mode in {"rule_only", "candidate_llm", "full_page_llm", "full_page_vision_llm", "disabled"}:
        return mode
    return "candidate_llm"


def _llm_vision_image_data_url(image: Image.Image) -> str:
    encoded = image.convert("RGB")
    if max(encoded.size) > 1024:
        encoded.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    output = BytesIO()
    encoded.save(output, format="JPEG", quality=82, optimize=True)
    payload = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _llm_concurrency_from_config(config: dict | None) -> int:
    try:
        value = int((config or {}).get("llm_concurrency", 5))
    except (TypeError, ValueError):
        return 5
    return min(20, max(1, value))


def _ai_image_removal_concurrency_from_config(config: dict | None) -> int:
    try:
        value = int((config or {}).get("max_concurrent", 1))
    except (TypeError, ValueError):
        return 1
    return min(20, max(1, value))


_LLM_USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "reasoning_tokens",
)


def _llm_usage_snapshot(llm_merge_decider) -> dict[str, int]:
    usage_snapshot = getattr(llm_merge_decider, "usage_snapshot", None)
    if callable(usage_snapshot):
        snapshot = usage_snapshot()
        return {
            field: int(snapshot.get(field, 0) or 0)
            for field in _LLM_USAGE_FIELDS
        }
    return {
        field: int(getattr(llm_merge_decider, field, 0) or 0)
        for field in _LLM_USAGE_FIELDS
    }


def _llm_usage_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        field: max(0, int(after.get(field, 0) or 0) - int(before.get(field, 0) or 0))
        for field in _LLM_USAGE_FIELDS
    }


def _write_llm_usage_output(llm_usage_output: dict | None, llm_merge_decider):
    if llm_usage_output is None:
        return
    llm_usage_output.clear()
    if llm_merge_decider is None:
        llm_usage_output.update({field: 0 for field in _LLM_USAGE_FIELDS})
        return
    llm_usage_output.update(_llm_usage_snapshot(llm_merge_decider))


def _merge_export_text_boxes_if_enabled(
    image: Image.Image,
    text_boxes: list[dict],
    enabled: bool,
    page_num: int | None = None,
    llm_merge_decider=None,
    llm_merge_mode: str = "candidate_llm",
) -> list[dict]:
    """Optionally merge export boxes while leaving OCR/mask boxes untouched."""
    if not enabled or len(text_boxes) < 2:
        return text_boxes

    page_label = f" page {page_num}" if page_num is not None else ""
    try:
        layout_started = time.perf_counter()
        layout_regions = detect_layout_regions(image)
        layout_seconds = time.perf_counter() - layout_started
        if not layout_regions:
            logger.info(
                "OCR textbox merge%s fallback: layout_regions=0 input_boxes=%s layout_seconds=%.2f",
                page_label,
                len(text_boxes),
                layout_seconds,
            )
            return text_boxes

        page_image_data_url = None
        if llm_merge_mode == "full_page_vision_llm":
            try:
                page_image_data_url = _llm_vision_image_data_url(image)
            except Exception as exc:
                logger.warning(
                    "OCR textbox merge%s vision image encoding failed; using text-only full-page fallback: %s",
                    page_label,
                    exc,
                )

        return _merge_export_text_boxes_with_layout(
            text_boxes,
            layout_regions,
            image.size,
            layout_seconds,
            page_num=page_num,
            llm_merge_decider=llm_merge_decider,
            llm_merge_mode=llm_merge_mode,
            page_image_data_url=page_image_data_url,
        )
    except Exception as exc:
        logger.warning(
            "OCR textbox merge%s fallback: %s: %s",
            page_label,
            type(exc).__name__,
            exc,
        )
        return text_boxes


def _merge_export_text_boxes_with_layout(
    text_boxes: list[dict],
    layout_regions: list[dict],
    page_size: tuple[int, int],
    layout_seconds: float,
    *,
    page_num: int | None = None,
    llm_merge_decider=None,
    llm_merge_mode: str = "candidate_llm",
    page_image_data_url: str | None = None,
) -> list[dict]:
    page_label = f" page {page_num}" if page_num is not None else ""
    try:
        if not layout_regions:
            logger.info(
                "OCR textbox merge%s fallback: layout_regions=0 input_boxes=%s layout_seconds=%.2f",
                page_label,
                len(text_boxes),
                layout_seconds,
            )
            return text_boxes

        llm_request_count_before = int(getattr(llm_merge_decider, "request_count", 0) or 0)
        llm_seconds_before = float(getattr(llm_merge_decider, "total_seconds", 0.0) or 0.0)
        llm_usage_before = _llm_usage_snapshot(llm_merge_decider)
        merge_started = time.perf_counter()
        merged = merge_ocr_textboxes_with_layout(
            text_boxes,
            layout_regions,
            enabled=True,
            llm_merge_decider=llm_merge_decider,
            llm_merge_mode=llm_merge_mode,
            page_size=page_size,
            page_image_data_url=page_image_data_url,
        )
        merge_seconds = time.perf_counter() - merge_started
        llm_request_count = int(getattr(llm_merge_decider, "request_count", 0) or 0) - llm_request_count_before
        llm_seconds = float(getattr(llm_merge_decider, "total_seconds", 0.0) or 0.0) - llm_seconds_before
        llm_usage = _llm_usage_delta(llm_usage_before, _llm_usage_snapshot(llm_merge_decider))
        merged_groups = sum(
            1
            for box in merged
            if box.get("merge_strategy") == "layout_assisted_ocr_textbox_merge"
        )
        llm_merged_groups = sum(
            1
            for box in merged
            if box.get("merge_strategy") == "llm_assisted_ocr_textbox_merge"
        )
        full_page_llm_merged_groups = sum(
            1
            for box in merged
            if box.get("merge_strategy") == "full_page_llm_ocr_textbox_merge"
        )
        full_page_vision_llm_merged_groups = sum(
            1
            for box in merged
            if box.get("merge_strategy") == "full_page_vision_llm_ocr_textbox_merge"
        )
        logger.info(
            "OCR textbox merge%s: mode=%s layout_regions=%s input_boxes=%s output_boxes=%s merged_groups=%s llm_merged_groups=%s full_page_llm_merged_groups=%s full_page_vision_llm_merged_groups=%s layout_seconds=%.2f merge_seconds=%.2f llm_requests=%s llm_seconds=%.2f llm_prompt_tokens=%s llm_completion_tokens=%s llm_total_tokens=%s llm_cache_hit_tokens=%s llm_cache_miss_tokens=%s llm_reasoning_tokens=%s fallback=false",
            page_label,
            llm_merge_mode,
            len(layout_regions),
            len(text_boxes),
            len(merged),
            merged_groups,
            llm_merged_groups,
            full_page_llm_merged_groups,
            full_page_vision_llm_merged_groups,
            layout_seconds,
            merge_seconds,
            llm_request_count,
            llm_seconds,
            llm_usage["prompt_tokens"],
            llm_usage["completion_tokens"],
            llm_usage["total_tokens"],
            llm_usage["prompt_cache_hit_tokens"],
            llm_usage["prompt_cache_miss_tokens"],
            llm_usage["reasoning_tokens"],
        )
        return merged
    except Exception as exc:
        logger.warning(
            "OCR textbox merge%s fallback: %s: %s",
            page_label,
            type(exc).__name__,
            exc,
        )
        return text_boxes


def _start_export_text_box_merge(
    executor: ThreadPoolExecutor | None,
    image: Image.Image,
    text_boxes: list[dict],
    enabled: bool,
    page_num: int | None = None,
    llm_merge_decider=None,
    llm_merge_mode: str = "candidate_llm",
) -> tuple[list[dict], Future | None]:
    if not enabled or len(text_boxes) < 2:
        return text_boxes, None
    if executor is None:
        return (
            _merge_export_text_boxes_if_enabled(
                image,
                text_boxes,
                enabled,
                page_num,
                llm_merge_decider=llm_merge_decider,
                llm_merge_mode=llm_merge_mode,
            ),
            None,
        )

    page_label = f" page {page_num}" if page_num is not None else ""
    try:
        layout_started = time.perf_counter()
        layout_regions = detect_layout_regions(image)
        layout_seconds = time.perf_counter() - layout_started
    except Exception as exc:
        logger.warning(
            "OCR textbox merge%s fallback: %s: %s",
            page_label,
            type(exc).__name__,
            exc,
        )
        return text_boxes, None
    if not layout_regions:
        logger.info(
            "OCR textbox merge%s fallback: layout_regions=0 input_boxes=%s layout_seconds=%.2f",
            page_label,
            len(text_boxes),
            layout_seconds,
        )
        return text_boxes, None

    page_image_data_url = None
    if llm_merge_mode == "full_page_vision_llm":
        try:
            page_image_data_url = _llm_vision_image_data_url(image)
        except Exception as exc:
            logger.warning(
                "OCR textbox merge%s vision image encoding failed; using text-only full-page fallback: %s",
                page_label,
                exc,
            )

    future = executor.submit(
        _merge_export_text_boxes_with_layout,
        text_boxes,
        layout_regions,
        image.size,
        layout_seconds,
        page_num=page_num,
        llm_merge_decider=llm_merge_decider,
        llm_merge_mode=llm_merge_mode,
        page_image_data_url=page_image_data_url,
    )
    return text_boxes, future


def _resolve_page_merge_futures(pages: list[dict]) -> None:
    for page in pages:
        future = page.pop("_text_boxes_future", None)
        text_boxes_prefix = page.pop("_text_boxes_prefix", [])
        fallback_text_boxes = page.pop("_fallback_text_boxes", page.get("text_boxes", []))
        if future is not None:
            try:
                page["text_boxes"] = text_boxes_prefix + future.result()
            except Exception as exc:
                logger.warning("OCR textbox merge future fallback: %s: %s", type(exc).__name__, exc)
                page["text_boxes"] = fallback_text_boxes
        source_size = page.pop("_ai_text_boxes_source_size", None)
        target_size = page.pop("_ai_text_boxes_target_size", None)
        if source_size is not None and target_size is not None:
            page["text_boxes"] = scale_text_boxes_for_image(
                page.get("text_boxes", []),
                source_size,
                target_size,
            )


def _scale_number(value, scale: float):
    if isinstance(value, int):
        return int(round(value * scale))
    try:
        return float(value) * scale
    except (TypeError, ValueError):
        return value


def scale_text_boxes_for_image(text_boxes: list[dict], source_size: tuple[int, int], target_size: tuple[int, int]) -> list[dict]:
    source_w, source_h = source_size
    target_w, target_h = target_size
    scale_x = (target_w / float(source_w)) if source_w else 1.0
    scale_y = (target_h / float(source_h)) if source_h else 1.0
    scaled: list[dict] = []
    for box in text_boxes or []:
        next_box = dict(box)
        for key in ("x", "width"):
            if key in next_box:
                next_box[key] = _scale_number(next_box[key], scale_x)
        for key in ("y", "height"):
            if key in next_box:
                next_box[key] = _scale_number(next_box[key], scale_y)
        if "font_size" in next_box:
            next_box["font_size"] = _scale_number(next_box["font_size"], scale_y)
        if next_box.get("rich_text_lines"):
            next_lines = []
            for line in next_box["rich_text_lines"]:
                next_line = []
                for segment in line:
                    next_segment = dict(segment)
                    if "font_size" in next_segment:
                        next_segment["font_size"] = _scale_number(next_segment["font_size"], scale_y)
                    next_line.append(next_segment)
                next_lines.append(next_line)
            next_box["rich_text_lines"] = next_lines
        scaled.append(next_box)
    return scaled


def _register_page_ai_background_future(
    pending: dict[Future, dict],
    page: dict,
    index: int,
    default_total_pages: int,
) -> int:
    future = page.pop("_ai_background_future", None)
    source_image = page.pop("_ai_source_image", page.get("image"))
    source_size = page.pop("_ai_source_size", source_image.size if source_image is not None else None)
    total_pages = page.pop("_ai_total_pages", default_total_pages)
    ai_background_mode = page.pop("_ai_background_mode", "standard")
    ai_image_removal_config = page.pop("_ai_image_removal_config", {})
    if future is None or source_image is None or source_size is None:
        return default_total_pages
    pending[future] = {
        "index": index,
        "page": page,
        "source_image": source_image,
        "source_size": source_size,
        "total_pages": total_pages,
        "ai_background_mode": ai_background_mode,
        "ai_image_removal_config": ai_image_removal_config,
    }
    return max(default_total_pages, int(total_pages or default_total_pages))


def _take_next_page_ai_background_future(pending: dict[Future, dict], ai_waiting_context=None):
    future = next((candidate for candidate in pending if candidate.done()), None)
    if future is None:
        context_factory = ai_waiting_context or nullcontext
        with context_factory():
            future = next(as_completed(pending))
    return pending.pop(future), future


def _resolve_next_page_ai_background_future(
    pending: dict[Future, dict],
    page_runner=None,
    *,
    progress_callback=None,
    ai_waiting_context=None,
    progress_state: dict | None = None,
) -> None:
    if not pending:
        return
    state = progress_state if progress_state is not None else {"completed": 0, "total": len(pending)}
    max_total_pages = int(state.get("total") or len(pending))
    if progress_callback and not state.get("waiting_reported"):
        progress_callback(f"正在等待 AI 去字 {state.get('completed', 0)}/{max_total_pages} 页...")
        state["waiting_reported"] = True

    item, future = _take_next_page_ai_background_future(pending, ai_waiting_context)
    index = item["index"]
    page = item["page"]
    source_image = item["source_image"]
    source_size = item["source_size"]
    total_pages = item["total_pages"]
    ai_background_mode = str(item.get("ai_background_mode") or "standard").strip().lower()
    ai_image_removal_config = item.get("ai_image_removal_config") or {}
    with _removal_step(index + 1, total_pages, "AI 去字"):
        ai_image = future.result()
    if ai_background_mode == "hd_4k":
        with _removal_step(index + 1, total_pages, "4K 放大"):
            ai_image = _run_page_stage(
                page_runner, "auto_convert", index, total_pages,
                partial(upscale_ai_image_to_4k, ai_image, source_image, ai_image_removal_config),
            )
    page["image"] = ai_image
    if page.get("_text_boxes_future") is not None:
        page["_ai_text_boxes_source_size"] = source_size
        page["_ai_text_boxes_target_size"] = ai_image.size
    else:
        page["text_boxes"] = scale_text_boxes_for_image(page.get("text_boxes", []), source_size, ai_image.size)
    state["completed"] = int(state.get("completed") or 0) + 1
    if progress_callback:
        progress_callback(f"AI 去字完成 {state['completed']}/{max_total_pages} 页...")


def _resolve_page_ai_background_futures(
    pages: list[dict],
    page_runner=None,
    *,
    progress_callback=None,
    ai_waiting_context=None,
) -> None:
    pending: dict[Future, dict] = {}
    max_total_pages = len(pages)
    for index, page in enumerate(pages):
        max_total_pages = _register_page_ai_background_future(pending, page, index, max_total_pages)

    if not pending:
        return

    progress_state = {"completed": 0, "total": max_total_pages}
    while pending:
        _resolve_next_page_ai_background_future(
            pending,
            page_runner,
            progress_callback=progress_callback,
            ai_waiting_context=ai_waiting_context,
            progress_state=progress_state,
        )


@lru_cache(maxsize=256)
def _find_font_file(font_dir: str, candidates: tuple[str, ...]) -> str | None:
    if font_dir and os.path.isfile(font_dir):
        return font_dir
    if not font_dir or not os.path.isdir(font_dir):
        return None

    for fname in candidates:
        path = os.path.join(font_dir, fname)
        if os.path.exists(path):
            return path

    wanted = {fname.lower() for fname in candidates}
    try:
        for root, _, files in os.walk(font_dir):
            for fname in files:
                if fname.lower() in wanted:
                    return os.path.join(root, fname)
    except OSError:
        return None
    return None


def _get_font_path(font_name: str = None) -> str | None:
    """Resolve a preferred font name to an installed CJK-capable font file."""
    requested = FONT_NAME_CANDIDATES.get(font_name, ())
    if font_name and not requested:
        requested = (font_name,)
    candidates = tuple(dict.fromkeys((*requested, DEFAULT_FONT, *CJK_FONT_FALLBACKS)))
    return _find_font_file(FONT_DIR, candidates)


def fit_font_size_pt(text: str, box_w: int, box_h: int,
                     font_name: str = None, min_pt: int = 8,
                     max_pt: int = 200) -> int:
    """Binary-search for the largest font size that fits the box."""
    text = (text or "").strip()
    if not text or box_w <= 0 or box_h <= 0:
        return max(min_pt, min(16, max_pt))

    avail_w = max(1, box_w - 6)
    avail_h = max(1, box_h - 2)
    font_path = _get_font_path(font_name)

    if not font_path:
        est = int(avail_h * 72 / 96 * 0.95)
        return max(min_pt, min(est, max_pt))

    draw = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def fits(pt):
        px = max(1, int(round(pt * 96 / 72)))
        try:
            font = ImageFont.truetype(font_path, px)
            bbox = draw.textbbox((0, 0), text, font=font)
            return (bbox[2] - bbox[0]) <= avail_w and (bbox[3] - bbox[1]) <= avail_h
        except Exception:
            return True

    lo, hi, best = min_pt, min(max_pt, max(min_pt, int(avail_h * 72 / 96 * 1.8))), min_pt
    for _ in range(12):
        mid = (lo + hi) // 2
        if fits(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return max(min_pt, min(best, max_pt))


# --- PDF to images ---


def _render_pdf_page(page, dpi: int, *, max_long_edge_px: int | None = None) -> Image.Image:
    import fitz

    requested_zoom = dpi / 72
    effective_zoom = requested_zoom
    if max_long_edge_px is not None:
        effective_zoom = min(
            requested_zoom,
            max_long_edge_px / max(page.rect.width, page.rect.height),
        )
    pix = page.get_pixmap(matrix=fitz.Matrix(effective_zoom, effective_zoom))
    with Image.open(BytesIO(pix.tobytes("png"))) as rendered:
        return rendered.convert("RGB").copy()


def pdf_to_images(pdf_path: str, dpi: int = 200, *, max_long_edge_px: int | None = None):
    """Yield rendered PDF pages together with their original page size in points."""
    import fitz

    if dpi <= 0:
        raise ValueError("dpi must be positive")
    if max_long_edge_px is not None and max_long_edge_px <= 0:
        raise ValueError("max_long_edge_px must be positive")

    doc = fitz.open(pdf_path)
    try:
        total = len(doc)
        for i, page in enumerate(doc):
            img = _render_pdf_page(page, dpi, max_long_edge_px=max_long_edge_px)
            yield i, total, img, {
                "width": float(page.rect.width),
                "height": float(page.rect.height),
            }
    finally:
        doc.close()


def _iter_input_images(
    input_path: str,
    pdf_dpi: int = 200,
    *,
    pdf_max_long_edge_px: int | None = None,
):
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".pdf":
        if pdf_max_long_edge_px is None:
            yield from pdf_to_images(input_path, dpi=pdf_dpi)
            return
        yield from pdf_to_images(
            input_path,
            dpi=pdf_dpi,
            max_long_edge_px=pdf_max_long_edge_px,
        )
        return

    img = Image.open(input_path).convert("RGB")
    yield 0, 1, img, None


def _run_page_stage(page_runner, task_kind: str, page_index: int, total_pages: int, run):
    if page_runner is None:
        return run()
    return page_runner(task_kind, page_index, total_pages, run)


def _close_enough(value: float, expected: float, tolerance: float) -> bool:
    return abs(float(value) - float(expected)) <= tolerance


def _extract_full_page_pdf_image(document, page) -> Image.Image | None:
    """Return a native full-page JPEG/PNG only when it is the page's sole visual content."""
    image_infos = page.get_image_info(xrefs=True)
    if len(image_infos) != 1:
        return None
    if page.get_text("words") or page.get_drawings() or page.get_links():
        return None
    if getattr(page, "first_annot", None) is not None or getattr(page, "first_widget", None) is not None:
        return None

    info = image_infos[0]
    xref = int(info.get("xref") or 0)
    bbox = info.get("bbox")
    transform = info.get("transform")
    if xref <= 0 or not bbox or not transform or bool(info.get("has-mask")):
        return None

    page_rect = page.rect
    tolerance = max(0.5, max(float(page_rect.width), float(page_rect.height)) * 0.001)
    expected_bbox = (page_rect.x0, page_rect.y0, page_rect.x1, page_rect.y1)
    if any(
        not _close_enough(actual, expected, tolerance)
        for actual, expected in zip(bbox, expected_bbox)
    ):
        return None

    a, b, c, d, e, f = (float(value) for value in transform)
    if (
        a <= 0
        or d <= 0
        or not _close_enough(a, page_rect.width, tolerance)
        or not _close_enough(d, page_rect.height, tolerance)
        or not _close_enough(b, 0, tolerance)
        or not _close_enough(c, 0, tolerance)
        or not _close_enough(e, page_rect.x0, tolerance)
        or not _close_enough(f, page_rect.y0, tolerance)
    ):
        return None

    extracted = document.extract_image(xref)
    image_bytes = extracted.get("image")
    if not image_bytes:
        return None

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.mode not in {"RGB", "L"}:
                return None
            image = source.convert("RGB").copy()
    except OSError:
        return None
    if image.size != (int(info["width"]), int(info["height"])):
        return None
    return image


def _load_native_input_image(input_path: str) -> Image.Image:
    """Load an image upload at its native pixel dimensions for lossless PNG export."""
    with Image.open(input_path) as source:
        return source.convert("RGB").copy()


def _iter_watermark_only_input_pages(
    input_path: str,
    *,
    pdf_dpi: int,
    pdf_max_long_edge_px: int | None,
):
    ext = os.path.splitext(input_path)[1].lower()
    if ext != ".pdf":
        image = _load_native_input_image(input_path)
        yield 0, 1, image.copy(), None, image
        return

    import fitz

    if pdf_dpi <= 0:
        raise ValueError("pdf_dpi must be positive")
    if pdf_max_long_edge_px is not None and pdf_max_long_edge_px <= 0:
        raise ValueError("pdf_max_long_edge_px must be positive")

    document = fitz.open(input_path)
    try:
        total_pages = len(document)
        for page_index, page in enumerate(document):
            rendered = _render_pdf_page(
                page,
                pdf_dpi,
                max_long_edge_px=pdf_max_long_edge_px,
            )
            source_asset = _extract_full_page_pdf_image(document, page)
            yield page_index, total_pages, rendered, {
                "width": float(page.rect.width),
                "height": float(page.rect.height),
            }, source_asset
    finally:
        document.close()


def _resize_mask_to_image(mask: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    if mask.size == target_size:
        return mask
    return mask.resize(target_size, Image.NEAREST)


def _scaled_inpaint_value(
    value: int,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    *,
    minimum: int,
) -> int:
    scale = min(
        target_size[0] / source_size[0],
        target_size[1] / source_size[1],
    )
    return max(minimum, int(round(value * scale)))


def _bottom_right_roi(image: Image.Image, width_ratio: float = 0.30, height_ratio: float = 0.30) -> tuple[Image.Image, int, int]:
    img_w, img_h = image.size
    roi_w = max(1, int(img_w * width_ratio))
    roi_h = max(1, int(img_h * height_ratio))
    left = img_w - roi_w
    top = img_h - roi_h
    return image.crop((left, top, img_w, img_h)), left, top


def _find_bottom_right_notebooklm_watermark_box(image: Image.Image) -> dict | None:
    roi, offset_x, offset_y = _bottom_right_roi(image)
    matches: list[tuple[dict, str]] = []
    for box in detect_text_regions(roi):
        candidate = {
            **box,
            "x": int(box["x"]) + offset_x,
            "y": int(box["y"]) + offset_y,
        }
        watermark_kind = bottom_right_notebook_watermark_kind(image.size, candidate)
        if watermark_kind:
            matches.append((candidate, watermark_kind))

    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0]

    boxes = [candidate for candidate, _kind in matches]
    left = min(int(box["x"]) for box in boxes)
    top = min(int(box["y"]) for box in boxes)
    right = max(int(box["x"]) + int(box["width"]) for box in boxes)
    bottom = max(int(box["y"]) + int(box["height"]) for box in boxes)
    watermark_kind = (
        "gemini_notebook"
        if any(kind == "gemini_notebook" for _box, kind in matches)
        else matches[0][1]
    )
    return {
        **boxes[0],
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
        "text": "Gemini Notebook" if watermark_kind == "gemini_notebook" else "NotebookLM",
        "watermark_kind": watermark_kind,
    }


def process_watermark_only_file(
    input_path: str,
    output_path: str,
    progress_callback=None,
    page_runner=None,
    pdf_dpi: int = 200,
    background_image_format: str = "jpeg",
    inpaint_max_size: int = 800,
    inpaint_crop_padding: int = 128,
    *,
    pdf_max_long_edge_px: int | None = None,
) -> int:
    pages = []
    if str(background_image_format or "").strip().lower() != "png":
        logger.info("Watermark-only fallback pages will use PNG to avoid whole-page JPEG recompression")

    for page_index, total_pages, detection_image, page_size_pt, native_image in _iter_watermark_only_input_pages(
        input_path,
        pdf_dpi=pdf_dpi,
        pdf_max_long_edge_px=pdf_max_long_edge_px,
    ):
        def run_page():
            if progress_callback:
                progress_callback(f"正在扫描第 {page_index + 1}/{total_pages} 页 NotebookLM 水印...")
            watermark_box = _find_bottom_right_notebooklm_watermark_box(detection_image)
            _clear_paddle_cuda_cache()
            original_image = native_image if native_image is not None else detection_image
            cleaned = original_image
            if watermark_box:
                with _removal_step(page_index + 1, total_pages, "IOPaint 去水印"):
                    detection_mask = create_mask_from_boxes(
                        detection_image.size,
                        [watermark_box],
                        source_image=detection_image,
                        strict=True,
                        clip_boxes=[watermark_box],
                    )
                    mask = _resize_mask_to_image(detection_mask, original_image.size)
                    crop_padding = _scaled_inpaint_value(
                        inpaint_crop_padding,
                        detection_image.size,
                        original_image.size,
                        minimum=1,
                    )
                    blur_radius = _scaled_inpaint_value(
                        choose_inpaint_blur_radius([watermark_box]),
                        detection_image.size,
                        original_image.size,
                        minimum=0,
                    )
                    cleaned = call_inpaint_api(
                        original_image,
                        mask,
                        crop_padding=crop_padding,
                        blur_radius=blur_radius,
                        max_size=choose_inpaint_max_size([watermark_box], default_max_size=inpaint_max_size),
                    )
                    if cleaned is None:
                        raise RuntimeError("IOPaint did not return a cleaned image")

            page = {
                "image": cleaned,
                "text_boxes": [],
                "background_image_format": "png",
                **({"source_page_size_pt": page_size_pt} if page_size_pt else {}),
            }
            if native_image is not None:
                logger.info(
                    "Watermark-only page %s/%s preserved native %sx%s pixels for lossless PNG export",
                    page_index + 1,
                    total_pages,
                    original_image.width,
                    original_image.height,
                )
            return page

        pages.append(_run_page_stage(page_runner, "watermark_only_convert", page_index, total_pages, run_page))

    generate_pptx(pages, output_path, background_image_format="png")
    return len(pages)


# --- Full pipeline ---


def process_file(
    input_path: str,
    output_path: str,
    progress_callback=None,
    remove_notebooklm_watermark: bool = True,
    ocr_textbox_merge_beta: bool = False,
    page_runner=None,
    pdf_dpi: int = 200,
    background_image_format: str = "jpeg",
    llm_merge_config: dict | None = None,
    llm_usage_output: dict | None = None,
    ai_background_mode: str = "off",
    ai_image_removal_config: dict | None = None,
    ai_image_removal_usage_output: dict | None = None,
    ai_waiting_context=None,
    inpaint_max_size: int = 800,
    inpaint_crop_padding: int = 128,
    export_font_name: str = DEFAULT_PPTX_FONT_NAME,
    *,
    pdf_max_long_edge_px: int | None = None,
) -> int:
    """
    Full processing pipeline:
    input file (PDF/image) -> OCR -> Inpaint or AI Clean -> PPTX

    Returns page count.
    """
    ext = os.path.splitext(input_path)[1].lower()
    process_started = time.perf_counter()
    ai_background_mode = str(ai_background_mode or "off").strip().lower()
    ai_background_enabled = ai_background_mode in {"standard", "hd_4k"}
    llm_merge_mode = _llm_merge_mode_from_config(llm_merge_config)
    merge_enabled = ocr_textbox_merge_beta and llm_merge_mode != "disabled"
    llm_merge_decider = None
    if merge_enabled:
        llm_merge_decider = (
            get_llm_merge_decider(llm_merge_config)
            if llm_merge_config is not None
            else get_llm_merge_decider()
        )

    if ext == ".pdf":
        if progress_callback:
            progress_callback("正在转换 PDF 为图片...")
        if pdf_max_long_edge_px is None:
            page_iter = pdf_to_images(input_path, dpi=pdf_dpi)
        else:
            page_iter = pdf_to_images(
                input_path,
                dpi=pdf_dpi,
                max_long_edge_px=pdf_max_long_edge_px,
            )
    else:
        img = Image.open(input_path).convert("RGB")
        page_iter = iter([(0, 1, img, None)])

    pages = []
    total = 0
    ai_max_in_flight = _ai_image_removal_concurrency_from_config(ai_image_removal_config)
    ai_pending: dict[Future, dict] = {}
    ai_progress_state = {"completed": 0, "total": 0}
    llm_executor = ThreadPoolExecutor(
        max_workers=_llm_concurrency_from_config(llm_merge_config),
        thread_name_prefix="auto-llm-textbox-merge",
    ) if merge_enabled else None
    ai_executor = ThreadPoolExecutor(
        max_workers=ai_max_in_flight,
        thread_name_prefix="auto-ai-image-removal",
    ) if ai_background_enabled else None

    try:
        for i, total, img, page_size_pt in page_iter:
            def run_page():
                page_num = i + 1
                page_started = time.perf_counter()
                ai_future = None
                if ai_executor is not None:
                    if progress_callback:
                        progress_callback(f"正在提交第 {page_num}/{total} 页 AI 去字...")
                    ai_submit_mode = "standard" if ai_background_mode == "hd_4k" else ai_background_mode
                    ai_future = ai_executor.submit(
                        _submit_ai_image_removal_with_usage,
                        img.copy(),
                        ai_submit_mode,
                        ai_image_removal_config or {},
                        ai_image_removal_usage_output,
                    )

                if progress_callback:
                    progress_callback(f"正在识别第 {page_num}/{total} 页文字...")
                ocr_started = time.perf_counter()
                boxes = detect_text_regions(img, font_name=export_font_name)
                ocr_seconds = time.perf_counter() - ocr_started
                logger.info(f"Page {page_num}: detected {len(boxes)} text regions")
                output_boxes = filter_text_boxes_for_output(
                    img.size,
                    boxes,
                    remove_notebooklm_watermark=remove_notebooklm_watermark,
                )
                if merge_enabled and output_boxes and progress_callback:
                    progress_callback(f"正在合并第 {page_num}/{total} 页文本框...")
                merge_started = time.perf_counter()
                export_text_boxes, merge_future = _start_export_text_box_merge(
                    llm_executor,
                    img,
                    output_boxes,
                    merge_enabled,
                    page_num,
                    llm_merge_decider=llm_merge_decider,
                    llm_merge_mode=llm_merge_mode,
                )
                merge_seconds = time.perf_counter() - merge_started

                _clear_paddle_cuda_cache()

                bg_img = img
                inpaint_seconds = 0.0
                if boxes and ai_future is None:
                    if progress_callback:
                        progress_callback(f"正在去除第 {page_num}/{total} 页文字...")
                    inpaint_started = time.perf_counter()
                    with _removal_step(page_num, total, "IOPaint 去字"):
                        mask = create_mask_from_boxes(img.size, boxes, source_image=img)
                        bg_img = call_inpaint_api(
                            img,
                            mask,
                            crop_padding=inpaint_crop_padding,
                            blur_radius=choose_inpaint_blur_radius(boxes),
                            max_size=choose_inpaint_max_size(boxes, default_max_size=inpaint_max_size),
                        )
                        if bg_img is None:
                            raise RuntimeError("IOPaint did not return a cleaned image")
                    inpaint_seconds = time.perf_counter() - inpaint_started

                logger.info(
                    "Timing page %s/%s: ocr=%.2fs merge_export=%.2fs inpaint=%.2fs total=%.2fs",
                    page_num,
                    total,
                    ocr_seconds,
                    merge_seconds,
                    inpaint_seconds,
                    time.perf_counter() - page_started,
                )
                page = {
                    "image": bg_img,
                    "text_boxes": export_text_boxes,
                    **({"source_page_size_pt": page_size_pt} if page_size_pt else {}),
                }
                if merge_future is not None:
                    page["_text_boxes_future"] = merge_future
                    page["_fallback_text_boxes"] = export_text_boxes
                if ai_future is not None:
                    page["_ai_background_future"] = ai_future
                    page["_ai_source_size"] = img.size
                    page["_ai_total_pages"] = total
                    page["_ai_background_mode"] = ai_background_mode
                    page["_ai_image_removal_config"] = ai_image_removal_config or {}
                return page

            page = _run_page_stage(page_runner, "auto_convert", i, total, run_page)
            pages.append(page)
            if ai_executor is not None:
                ai_progress_state["total"] = _register_page_ai_background_future(
                    ai_pending,
                    page,
                    i,
                    int(total),
                )
                if len(ai_pending) >= ai_max_in_flight:
                    _resolve_next_page_ai_background_future(
                        ai_pending,
                        page_runner,
                        progress_callback=progress_callback,
                        ai_waiting_context=ai_waiting_context,
                        progress_state=ai_progress_state,
                    )
            del run_page, img

        while ai_pending:
            _resolve_next_page_ai_background_future(
                ai_pending,
                page_runner,
                progress_callback=progress_callback,
                ai_waiting_context=ai_waiting_context,
                progress_state=ai_progress_state,
            )
        _resolve_page_merge_futures(pages)
    finally:
        if llm_executor is not None:
            llm_executor.shutdown(wait=True)
        if ai_executor is not None:
            ai_executor.shutdown(wait=True, cancel_futures=True)

    if progress_callback:
        progress_callback(f"正在生成 PPTX ({total} 页)...")
    pptx_started = time.perf_counter()
    generate_pptx(
        pages,
        output_path,
        background_image_format=background_image_format,
        default_font_name=export_font_name,
    )
    logger.info("Timing pptx_generation: pages=%s seconds=%.2f", len(pages), time.perf_counter() - pptx_started)
    logger.info("Timing process_file total: pages=%s seconds=%.2f", total, time.perf_counter() - process_started)

    _write_llm_usage_output(llm_usage_output, llm_merge_decider)
    return total
