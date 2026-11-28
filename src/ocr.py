"""
PaddleOCR initialization and text region detection.
"""

import os
import gc
import re
import tempfile
import logging
import unicodedata
import time
from statistics import median

import cv2
import numpy as np
from PIL import Image

from config import (
    MIN_OCR_SCORE,
    OCR_MODEL_VERSION,
    OCR_RECALL_ENABLED,
    OCR_RECALL_MAX_CROPS_PER_PAGE,
    OCR_RECALL_MIN_SCORE,
)
from style import _extract_text_color, _extract_text_color_runs, _detect_bold, _detect_italic, _infer_alignment
from ocr_character_boxes import enable_character_boxes
from watermarks import is_bottom_right_notebook_watermark

logger = logging.getLogger(__name__)

EDGE_QUOTE_PAIRS = {
    "\"": "\"",
    "'": "'",
    "\u201c": "\u201d",
    "\u2018": "\u2019",
}
MASK_ONLY_SAFE_CHARS = {
    "\"",
    "'",
    "`",
    ".",
    ",",
    "!",
    "?",
    ":",
    ";",
    "-",
    "\u2014",
    "\u2026",
    "\u00b7",
    "\u2022",
    "\u3001",
    "\u3002",
    "\uff0c",
    "\uff01",
    "\uff1f",
    "\uff1a",
    "\uff1b",
    "\u201c",
    "\u201d",
    "\u2018",
    "\u2019",
    "(",
    ")",
    "\uff08",
    "\uff09",
    "[",
    "]",
    "{",
    "}",
    "\u3010",
    "\u3011",
    "\u300a",
    "\u300b",
    "<",
    ">",
}


def _safe_ocr_score(value, default: float = 1.0) -> float:
    """Convert OCR score to float, falling back safely when unavailable."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(score):
        return default
    return score


def _repair_edge_quote_pairs(text: str) -> str:
    """Restore missing closing quotes when OCR drops the final glyph."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    leading_ws = len(normalized) - len(normalized.lstrip())
    trailing_ws = len(normalized) - len(normalized.rstrip())
    end_index = len(normalized) - trailing_ws if trailing_ws else len(normalized)
    core = normalized[leading_ws:end_index]

    if not core:
        return normalized

    opener = EDGE_QUOTE_PAIRS.get(core[0])
    if opener is None:
        return normalized

    if opener == core[0]:
        if core.count(core[0]) % 2 == 1:
            core = f"{core}{opener}"
    elif opener not in core:
        core = f"{core}{opener}"

    return f"{normalized[:leading_ws]}{core}{normalized[end_index:]}"


def _vertical_overlap(a: dict, b: dict) -> int:
    """Return vertical overlap between two OCR boxes."""
    return max(
        0,
        min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]),
    )


def _box_right(box: dict) -> int:
    return int(box.get("x", 0) or 0) + int(box.get("width", 0) or 0)


def _box_bottom(box: dict) -> int:
    return int(box.get("y", 0) or 0) + int(box.get("height", 0) or 0)


def _box_area(box: dict) -> int:
    return max(1, int(box.get("width", 0) or 0) * int(box.get("height", 0) or 0))


def _box_overlap_area(a: dict, b: dict) -> int:
    left = max(int(a.get("x", 0) or 0), int(b.get("x", 0) or 0))
    top = max(int(a.get("y", 0) or 0), int(b.get("y", 0) or 0))
    right = min(_box_right(a), _box_right(b))
    bottom = min(_box_bottom(a), _box_bottom(b))
    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def _normalized_text_len(text: str) -> int:
    normalized = unicodedata.normalize("NFKC", text or "")
    return sum(1 for char in normalized if not char.isspace())


def _has_content_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    if not normalized:
        return False
    return any(char.isalnum() or "\u4e00" <= char <= "\u9fff" for char in normalized)


def _looks_like_notebooklm_watermark(image_size: tuple[int, int], box: dict) -> bool:
    return is_bottom_right_notebook_watermark(image_size, box)


def _is_safe_mask_only_text(text: str) -> bool:
    """Allow low-score mask-only recall only for punctuation-like glyphs."""
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    if not normalized or len(normalized) > 2:
        return False

    for char in normalized:
        if char in MASK_ONLY_SAFE_CHARS:
            continue
        if unicodedata.category(char).startswith("P"):
            continue
        return False
    return True


def _should_keep_low_score_mask_box(candidate: dict, kept_boxes: list[dict]) -> bool:
    """Keep tiny low-score edge glyphs for masking when they hug a text line."""
    if candidate["score"] >= MIN_OCR_SCORE:
        return False

    width = int(candidate["width"])
    height = int(candidate["height"])
    if width <= 0 or height <= 0 or width > 72 or height > 72:
        return False

    text = unicodedata.normalize("NFKC", candidate.get("text", "") or "").strip()
    if not _is_safe_mask_only_text(text):
        return False

    for box in kept_boxes:
        overlap = _vertical_overlap(candidate, box)
        if overlap < max(6, int(min(height, box["height"]) * 0.35)):
            continue

        left_gap = box["x"] - (candidate["x"] + width)
        right_gap = candidate["x"] - (box["x"] + box["width"])
        near_left_edge = 0 <= left_gap <= max(56, int(box["height"] * 0.7))
        near_right_edge = 0 <= right_gap <= max(56, int(box["height"] * 0.7))
        if near_left_edge or near_right_edge:
            return True

    return False


def _line_vertical_match(line: list[dict], box: dict) -> bool:
    heights = [max(1, int(item.get("height", 1) or 1)) for item in line]
    median_height = float(median(heights)) if heights else max(1, int(box.get("height", 1) or 1))
    line_top = min(int(item.get("y", 0) or 0) for item in line)
    line_bottom = max(_box_bottom(item) for item in line)
    center_y = int(box.get("y", 0) or 0) + int(box.get("height", 0) or 0) / 2
    if line_top - median_height * 0.65 <= center_y <= line_bottom + median_height * 0.65:
        return True
    overlap = max(0, min(line_bottom, _box_bottom(box)) - max(line_top, int(box.get("y", 0) or 0)))
    return overlap >= max(8, min(median_height, int(box.get("height", 0) or 0)) * 0.35)


def _group_boxes_into_recall_lines(boxes: list[dict]) -> list[list[dict]]:
    lines: list[list[dict]] = []
    visible = sorted(
        [
            box
            for box in boxes
            if not box.get("mask_only")
            and _has_content_text(str(box.get("text") or ""))
            and int(box.get("width", 0) or 0) > 0
            and int(box.get("height", 0) or 0) > 0
        ],
        key=lambda item: (
            int(item.get("y", 0) or 0) + int(item.get("height", 0) or 0) / 2,
            int(item.get("x", 0) or 0),
        ),
    )
    for box in visible:
        matched_line = None
        for line in lines:
            if _line_vertical_match(line, box):
                matched_line = line
                break
        if matched_line is None:
            lines.append([box])
        else:
            matched_line.append(box)
    for line in lines:
        line.sort(key=lambda item: int(item.get("x", 0) or 0))
    return lines


def _union_width(boxes: list[dict]) -> int:
    if not boxes:
        return 0
    intervals = sorted((int(box.get("x", 0) or 0), _box_right(box)) for box in boxes)
    merged: list[list[int]] = []
    for left, right in intervals:
        if not merged or left > merged[-1][1]:
            merged.append([left, right])
        else:
            merged[-1][1] = max(merged[-1][1], right)
    return sum(right - left for left, right in merged)


def _build_recall_candidates(
    *,
    image_size: tuple[int, int],
    boxes: list[dict],
    raw_boxes: list[dict],
    max_crops: int,
) -> list[dict]:
    if max_crops <= 0:
        return []

    img_w, img_h = image_size
    lines = _group_boxes_into_recall_lines(raw_boxes or boxes)
    candidates: list[dict] = []
    for line in lines:
        if len(line) < 2:
            continue
        heights = [max(1, int(item.get("height", 1) or 1)) for item in line]
        median_height = float(median(heights)) if heights else 16.0
        left = min(int(item.get("x", 0) or 0) for item in line)
        right = max(_box_right(item) for item in line)
        top = min(int(item.get("y", 0) or 0) for item in line)
        bottom = max(_box_bottom(item) for item in line)
        span_width = max(1, right - left)
        if span_width < max(260, int(round(median_height * 4.0))):
            continue

        sorted_line = sorted(line, key=lambda item: int(item.get("x", 0) or 0))
        gaps = [
            int(current.get("x", 0) or 0) - _box_right(prev)
            for prev, current in zip(sorted_line, sorted_line[1:])
        ]
        max_gap = max(gaps) if gaps else 0
        coverage_ratio = _union_width(sorted_line) / span_width
        low_score_count = sum(
            1
            for item in sorted_line
            if float(item.get("score", 1.0) or 0.0) < MIN_OCR_SCORE
            and _has_content_text(str(item.get("text") or ""))
        )
        short_fragment_count = sum(
            1
            for item in sorted_line
            if _normalized_text_len(str(item.get("text") or "")) <= 3
        )

        large_gap = max_gap >= max(180, int(round(median_height * 3.0)))
        low_coverage = coverage_ratio <= 0.68 and len(sorted_line) >= 3
        fragmented = short_fragment_count >= 2 and len(sorted_line) >= 3
        if not (large_gap or low_score_count or (low_coverage and fragmented)):
            continue

        x_pad = max(96, int(round(median_height * 2.0)))
        y_pad = max(48, int(round(median_height * 1.0)))
        crop_box = (
            max(0, left - x_pad),
            max(0, top - y_pad),
            min(img_w, right + x_pad),
            min(img_h, bottom + y_pad),
        )
        if crop_box[2] - crop_box[0] < 80 or crop_box[3] - crop_box[1] < 40:
            continue

        risk = 0.0
        if large_gap:
            risk += min(2.5, max_gap / max(1.0, median_height) * 0.55)
        if low_coverage:
            risk += (1.0 - coverage_ratio) * 3.0
        if low_score_count:
            risk += low_score_count * 5.0
            risk += short_fragment_count * 1.0
        else:
            risk += short_fragment_count * 0.25
        candidates.append(
            {
                "crop_box": crop_box,
                "risk": risk,
                "reason": {
                    "max_gap": max_gap,
                    "coverage_ratio": coverage_ratio,
                    "low_score_count": low_score_count,
                    "short_fragment_count": short_fragment_count,
                },
            }
        )

    candidates.sort(key=lambda item: item["risk"], reverse=True)
    selected: list[dict] = []
    for candidate in candidates:
        candidate_box = {
            "x": candidate["crop_box"][0],
            "y": candidate["crop_box"][1],
            "width": candidate["crop_box"][2] - candidate["crop_box"][0],
            "height": candidate["crop_box"][3] - candidate["crop_box"][1],
        }
        if any(
            _box_overlap_area(
                candidate_box,
                {
                    "x": selected_item["crop_box"][0],
                    "y": selected_item["crop_box"][1],
                    "width": selected_item["crop_box"][2] - selected_item["crop_box"][0],
                    "height": selected_item["crop_box"][3] - selected_item["crop_box"][1],
                },
            )
            / min(_box_area(candidate_box), max(1, (selected_item["crop_box"][2] - selected_item["crop_box"][0]) * (selected_item["crop_box"][3] - selected_item["crop_box"][1])))
            > 0.65
            for selected_item in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= max_crops:
            break
    return selected


def _is_same_text_line(a: dict, b: dict) -> bool:
    overlap = _vertical_overlap(a, b)
    min_height = max(1, min(int(a.get("height", 1) or 1), int(b.get("height", 1) or 1)))
    return overlap / min_height >= 0.45


def _recalled_box_should_replace(candidate: dict, overlaps: list[dict]) -> bool:
    if not overlaps:
        return False
    candidate_len = _normalized_text_len(str(candidate.get("text") or ""))
    if candidate_len <= 0:
        return False
    existing_len = sum(_normalized_text_len(str(item.get("text") or "")) for item in overlaps)
    max_existing_len = max((_normalized_text_len(str(item.get("text") or "")) for item in overlaps), default=0)
    if len(overlaps) >= 2 and candidate_len >= max(max_existing_len + 2, int(existing_len * 0.75)):
        return True
    if candidate_len >= existing_len + 4:
        return True
    candidate_score = float(candidate.get("score", 0.0) or 0.0)
    max_existing_score = max((float(item.get("score", 0.0) or 0.0) for item in overlaps), default=0.0)
    if candidate_len >= max_existing_len and candidate_score >= max_existing_score + 0.05:
        return True
    return False


def _merge_recalled_boxes(
    boxes: list[dict],
    recalled_boxes: list[dict],
    *,
    image_size: tuple[int, int],
) -> tuple[list[dict], dict]:
    result = [dict(box) for box in boxes]
    stats = {"added": 0, "removed": 0, "skipped": 0}
    candidates = sorted(
        [dict(box) for box in recalled_boxes],
        key=lambda item: (
            -_normalized_text_len(str(item.get("text") or "")),
            int(item.get("y", 0) or 0),
            int(item.get("x", 0) or 0),
        ),
    )
    for candidate in candidates:
        if candidate.get("mask_only") or not _has_content_text(str(candidate.get("text") or "")):
            stats["skipped"] += 1
            continue
        if _looks_like_notebooklm_watermark(image_size, candidate):
            stats["skipped"] += 1
            continue
        if float(candidate.get("score", 1.0) or 0.0) < OCR_RECALL_MIN_SCORE:
            stats["skipped"] += 1
            continue

        overlaps: list[dict] = []
        for existing in result:
            overlap_area = _box_overlap_area(candidate, existing)
            same_line_contains_center = False
            if _is_same_text_line(candidate, existing):
                center_x = int(existing.get("x", 0) or 0) + int(existing.get("width", 0) or 0) / 2
                same_line_contains_center = int(candidate.get("x", 0) or 0) <= center_x <= _box_right(candidate)
            if (
                overlap_area / _box_area(existing) >= 0.35
                or overlap_area / _box_area(candidate) >= 0.20
                or same_line_contains_center
            ):
                overlaps.append(existing)

        if overlaps:
            if not _recalled_box_should_replace(candidate, overlaps):
                stats["skipped"] += 1
                continue
            overlap_ids = {id(item) for item in overlaps}
            result = [item for item in result if id(item) not in overlap_ids]
            stats["removed"] += len(overlaps)
        result.append(candidate)
        stats["added"] += 1

    result.sort(key=lambda b: (int(b.get("y", 0) or 0) // 30, int(b.get("x", 0) or 0)))
    return result, stats


_ocr_instance = None
OCR_PREDICT_RETRY_LIMIT = 3
OCR_RECALL_CROP_RETRY_LIMIT = max(0, int(os.getenv("OCR_RECALL_CROP_RETRY_LIMIT", "2") or "2"))
_RETRYABLE_OCR_ASSERTION_KEYS = {"class_ids", "rec_text", "rec_score"}


def _clear_cuda_cache():
    """Best-effort release of transient Paddle CUDA allocations."""
    try:
        import paddle

        paddle.device.cuda.empty_cache()
    except Exception:
        pass


def get_ocr():
    """Lazy-init PaddleOCR."""
    global _ocr_instance
    if _ocr_instance is not None:
        return _ocr_instance

    model_tiers = {"PP-OCRv5": "server", "PP-OCRv6": "medium"}
    if OCR_MODEL_VERSION not in model_tiers:
        raise ValueError("OCR_MODEL_VERSION must be PP-OCRv5 or PP-OCRv6")
    model_prefix = f"{OCR_MODEL_VERSION}_{model_tiers[OCR_MODEL_VERSION]}"

    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("FLAGS_minloglevel", "2")

    from paddleocr import PaddleOCR
    import paddle

    device = "gpu" if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0 else "cpu"
    logger.info("Initializing PaddleOCR %s on %s", model_prefix, device)

    # Try to detect paddleocr version
    try:
        import paddleocr as _po
        major = int(str(getattr(_po, "__version__", "3")).split(".")[0])
    except Exception:
        major = 3

    if major >= 3:
        ocr_kwargs = {
            "text_detection_model_name": f"{model_prefix}_det",
            "text_recognition_model_name": f"{model_prefix}_rec",
            "device": device,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
            "return_word_box": True,
        }
        if device == "cpu":
            # PaddleOCR v3 defaults to MKLDNN on CPU, which crashes on this
            # Windows local runtime during actual inference.
            ocr_kwargs["enable_mkldnn"] = False
        instance = PaddleOCR(
            **ocr_kwargs,
        )
        enable_character_boxes(instance)
        _ocr_instance = instance
    else:
        if OCR_MODEL_VERSION == "PP-OCRv6":
            raise RuntimeError("PP-OCRv6 requires PaddleOCR 3.7; install worker requirements first")
        logger.warning("PaddleOCR 2 does not expose character colors; upgrade to PaddleOCR 3.4 for mixed-color text")
        raw = PaddleOCR(lang="ch", use_gpu=(device == "gpu"), show_log=False)

        class _Compat:
            def __init__(self, impl):
                self._impl = impl

            def predict(self, img_path):
                result = self._impl.ocr(img_path, cls=False)
                dt_polys, rec_texts, rec_scores = [], [], []
                if result:
                    for item in result:
                        try:
                            dt_polys.append(item[0])
                            rec_texts.append(item[1][0])
                            rec_scores.append(_safe_ocr_score(item[1][1], default=1.0))
                        except Exception:
                            continue
                return [{"dt_polys": dt_polys, "rec_texts": rec_texts, "rec_scores": rec_scores}]

        _ocr_instance = _Compat(raw)

    logger.info("PaddleOCR initialized successfully")
    return _ocr_instance


def release_ocr() -> bool:
    """Drop the cached PaddleOCR instance and free any retained GPU cache."""
    global _ocr_instance

    instance = _ocr_instance
    if instance is None:
        return False

    _ocr_instance = None
    try:
        close = getattr(instance, "close", None)
        if callable(close):
            close()
    except Exception as exc:
        logger.debug("Ignoring PaddleOCR close failure: %s", exc)
    finally:
        del instance
        gc.collect()
        _clear_cuda_cache()

    logger.info("Released PaddleOCR resources")
    return True


def _is_retryable_ocr_assertion(exc: Exception) -> bool:
    """Only retry known PaddleOCR batch-shape assertion mismatches."""
    if not isinstance(exc, AssertionError):
        return False

    match = re.search(r"for key ([A-Za-z0-9_]+)!?$", str(exc).strip())
    if not match:
        return False
    return match.group(1) in _RETRYABLE_OCR_ASSERTION_KEYS


def _is_retryable_ocr_score_type_error(exc: Exception) -> bool:
    if not isinstance(exc, TypeError):
        return False
    message = str(exc)
    return "'>=' not supported between instances of 'list' and 'float'" in message


def _is_retryable_ocr_predict_error(exc: Exception) -> bool:
    return _is_retryable_ocr_assertion(exc) or _is_retryable_ocr_score_type_error(exc)


def _predict_with_ocr_retries(temp_path: str):
    """Rebuild PaddleOCR and retry when its internal batch bookkeeping desyncs."""
    for attempt in range(OCR_PREDICT_RETRY_LIMIT + 1):
        ocr = get_ocr()
        try:
            return ocr.predict(temp_path)
        except Exception as exc:
            should_retry = attempt < OCR_PREDICT_RETRY_LIMIT and _is_retryable_ocr_predict_error(exc)
            if not should_retry:
                raise

            logger.warning(
                "PaddleOCR predict hit retryable error (%s: %s); resetting OCR and retrying %s/%s",
                type(exc).__name__,
                exc,
                attempt + 1,
                OCR_PREDICT_RETRY_LIMIT,
            )
            release_ocr()

    return []


def _detect_text_regions_once(
    image: Image.Image,
    min_score: float | None = None,
    *,
    repair_edge_quotes: bool = True,
    allow_mask_only: bool = True,
    font_name: str = "微软雅黑",
) -> tuple[list[dict], list[dict], int, int]:
    """
    Run OCR on a PIL image. Returns list of dicts:
    [{"x": int, "y": int, "width": int, "height": int, "text": str, "font_size": int}, ...]
    """
    from processor import fit_font_size_pt

    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Use PNG to avoid JPEG compression artifacts hurting thin Chinese strokes.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        temp_path = f.name
    cv2.imwrite(temp_path, img_cv)

    try:
        result = _predict_with_ocr_retries(temp_path)
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass
        _clear_cuda_cache()

    if not result or len(result) == 0:
        return [], [], 0, 0

    ocr_result = result[0]
    dt_polys = ocr_result.get("dt_polys", [])
    rec_polys = ocr_result.get("rec_polys", dt_polys)
    rec_texts = ocr_result.get("rec_texts", [])
    rec_scores = ocr_result.get("rec_scores", [])
    character_texts = ocr_result.get("text_word", [])
    character_regions = ocr_result.get("text_word_region", [])
    orientations = ocr_result.get("textline_orientation_angles", [])
    orientation_by_polygon = {
        tuple(np.asarray(poly).reshape(-1)): orientations[index]
        for index, poly in enumerate(dt_polys) if index < len(orientations)
    }

    score_threshold = MIN_OCR_SCORE if min_score is None else float(min_score)
    raw_boxes = []
    filtered_count = 0
    detected_count = len(dt_polys)
    for i, poly in enumerate(rec_polys):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x, y = int(min(xs)), int(min(ys))
        w, h = int(max(xs) - x), int(max(ys) - y)

        if w < 10 or h < 10:
            continue

        raw_text = rec_texts[i] if i < len(rec_texts) else ""
        text = raw_text
        if repair_edge_quotes:
            text = _repair_edge_quote_pairs(text)
        score = _safe_ocr_score(rec_scores[i] if i < len(rec_scores) else None, default=1.0)
        if score < score_threshold:
            filtered_count += 1
        bold = _detect_bold(img_cv, x, y, w, h)
        font_size = fit_font_size_pt(text, w, h, font_name=font_name) if text else 16
        font_color = _extract_text_color(img_cv, x, y, w, h)
        italic = _detect_italic(poly)

        box = {
            "x": max(0, x), "y": max(0, y),
            "width": w, "height": h,
            "text": text, "font_size": font_size,
            "font_name": font_name or "微软雅黑",
            "font_color": font_color,
            "bold": bold, "italic": italic,
            "align": "left",
            "score": score,
        }
        orientation = orientation_by_polygon.get(tuple(np.asarray(poly).reshape(-1)), -1)
        upright = orientation in (0, -1)
        if upright and i < len(character_texts) and i < len(character_regions):
            runs = _extract_text_color_runs(img_cv, raw_text, poly, character_texts[i], character_regions[i])
            if runs and repair_edge_quotes:
                for run in runs:
                    run["text"] = unicodedata.normalize("NFKC", run["text"])
                normalized = "".join(run["text"] for run in runs)
                # Quote repair can append one closing glyph before trailing spaces.
                if text != normalized and text.rstrip().startswith(normalized.rstrip()):
                    suffix = text.rstrip()[len(normalized.rstrip()):]
                    last = next(run for run in reversed(runs) if run["text"].strip())
                    trailing = last["text"][len(last["text"].rstrip()):]
                    last["text"] = last["text"].rstrip() + suffix + trailing
            if runs and "".join(run["text"] for run in runs) == text:
                box["rich_text_lines"] = [runs]
                box["font_color"] = max(runs, key=lambda run: len(run["text"]))["font_color"]
        raw_boxes.append(box)

    boxes = [box for box in raw_boxes if box["score"] >= score_threshold]
    if allow_mask_only:
        for box in raw_boxes:
            if _should_keep_low_score_mask_box(box, boxes):
                mask_box = dict(box)
                mask_box["mask_only"] = True
                mask_box["text"] = ""
                mask_box.pop("rich_text_lines", None)
                boxes.append(mask_box)

    boxes.sort(key=lambda b: (b["y"] // 30, b["x"]))
    img_w = image.size[0]
    boxes = _infer_alignment(boxes, img_w)
    return boxes, raw_boxes, detected_count, filtered_count


def _rebase_recalled_boxes(boxes: list[dict], offset_x: int, offset_y: int) -> list[dict]:
    return [
        {
            **box,
            "x": int(box.get("x", 0) or 0) + offset_x,
            "y": int(box.get("y", 0) or 0) + offset_y,
        }
        for box in boxes
    ]


def _detect_recall_crop_regions(
    crop: Image.Image,
    *,
    repair_edge_quotes: bool,
    font_name: str,
) -> tuple[list[dict], list[dict], int, int]:
    for attempt in range(OCR_RECALL_CROP_RETRY_LIMIT + 1):
        try:
            return _detect_text_regions_once(
                crop,
                min_score=OCR_RECALL_MIN_SCORE,
                repair_edge_quotes=repair_edge_quotes,
                allow_mask_only=False,
                font_name=font_name,
            )
        except Exception as exc:
            if attempt >= OCR_RECALL_CROP_RETRY_LIMIT:
                raise

            logger.warning(
                "OCR recall crop failed; resetting OCR and retrying %s/%s: %s: %s",
                attempt + 1,
                OCR_RECALL_CROP_RETRY_LIMIT,
                type(exc).__name__,
                exc,
            )
            release_ocr()

    return [], [], 0, 0


def _recall_text_regions(
    image: Image.Image,
    boxes: list[dict],
    raw_boxes: list[dict],
    *,
    repair_edge_quotes: bool,
    font_name: str = "微软雅黑",
) -> list[dict]:
    if not OCR_RECALL_ENABLED:
        return boxes
    max_crops = max(0, int(OCR_RECALL_MAX_CROPS_PER_PAGE or 0))
    if max_crops <= 0 or not raw_boxes:
        return boxes

    started = time.perf_counter()
    image_size = image.size
    candidates = _build_recall_candidates(
        image_size=image_size,
        boxes=boxes,
        raw_boxes=raw_boxes,
        max_crops=max_crops,
    )
    if not candidates:
        return boxes

    recalled: list[dict] = []
    crops_run = 0
    for candidate in candidates:
        x1, y1, x2, y2 = candidate["crop_box"]
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        try:
            crop_boxes, _, _, _ = _detect_recall_crop_regions(
                crop,
                repair_edge_quotes=repair_edge_quotes,
                font_name=font_name,
            )
        except Exception as exc:
            logger.warning(
                "OCR recall crop failed after retries at %s; skipping crop: %s: %s",
                candidate["crop_box"],
                type(exc).__name__,
                exc,
            )
            continue
        crops_run += 1
        recalled.extend(_rebase_recalled_boxes(crop_boxes, x1, y1))

    merged, stats = _merge_recalled_boxes(boxes, recalled, image_size=image_size)
    logger.info(
        "OCR recall: candidates=%s crops=%s recalled_boxes=%s added=%s removed=%s skipped=%s seconds=%.2f",
        len(candidates),
        crops_run,
        len(recalled),
        stats["added"],
        stats["removed"],
        stats["skipped"],
        time.perf_counter() - started,
    )
    return merged


def detect_text_regions(
    image: Image.Image,
    min_score: float | None = None,
    *,
    repair_edge_quotes: bool = True,
    allow_mask_only: bool = True,
    font_name: str = "微软雅黑",
) -> list[dict]:
    """
    Run OCR on a PIL image. Returns list of dicts:
    [{"x": int, "y": int, "width": int, "height": int, "text": str, "font_size": int}, ...]
    """
    boxes, raw_boxes, detected_count, filtered_count = _detect_text_regions_once(
        image,
        min_score=min_score,
        repair_edge_quotes=repair_edge_quotes,
        allow_mask_only=allow_mask_only,
        font_name=font_name,
    )
    score_threshold = MIN_OCR_SCORE if min_score is None else float(min_score)
    logger.info(
        "OCR detected %s text regions, kept %s after MIN_OCR_SCORE=%.2f",
        detected_count,
        len(boxes),
        score_threshold,
    )
    if filtered_count:
        logger.info("OCR filtered out %s low-confidence regions", filtered_count)

    if min_score is None and allow_mask_only:
        boxes = _recall_text_regions(
            image,
            boxes,
            raw_boxes,
            repair_edge_quotes=repair_edge_quotes,
            font_name=font_name,
        )
    return boxes
