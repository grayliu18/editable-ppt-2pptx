"""
Conservative layout-assisted OCR textbox merge logic.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from statistics import median

MERGEABLE_LAYOUT_LABELS = {"text", "aside_text"}
LLM_MERGEABLE_LAYOUT_LABELS = {"text", "aside_text", "image", "table"}
TITLE_LLM_LAYOUT_LABELS = {"doc_title", "title"}
LLM_MERGE_MODE_RULE_ONLY = "rule_only"
LLM_MERGE_MODE_CANDIDATE = "candidate_llm"
LLM_MERGE_MODE_FULL_PAGE = "full_page_llm"
LLM_MERGE_MODE_FULL_PAGE_VISION = "full_page_vision_llm"
LLM_MERGE_MODE_DISABLED = "disabled"
FULL_PAGE_LLM_MIN_CONFIDENCE = 0.5
FULL_PAGE_VISION_LLM_MIN_CONFIDENCE = 0.75
FULL_PAGE_VISION_MERGE_KINDS = {
    "wrapped_paragraph",
    "wrapped_title",
    "wrapped_label",
    "step_block",
    "table_cell_translation",
    "chat_message",
}
NON_VISUAL_LLM_LAYOUT_LABELS = {
    "doc_title",
    "title",
    "header",
    "footer",
    "page_number",
    "reference",
}
LlmMergeDecider = Callable[[list[dict]], list[dict]]
STEP_HEADING_RE = re.compile(
    r"^(?:Step\s*\d+|第[一二三四五六七八九十百千万\d]+步)\s*[:：]",
    re.IGNORECASE,
)


def _int_value(box: dict, key: str, default: int = 0) -> int:
    try:
        return int(round(float(box.get(key, default))))
    except (TypeError, ValueError):
        return default


def _area(box: dict) -> int:
    return max(0, _int_value(box, "width")) * max(0, _int_value(box, "height"))


def _right(box: dict) -> int:
    return _int_value(box, "x") + _int_value(box, "width")


def _bottom(box: dict) -> int:
    return _int_value(box, "y") + _int_value(box, "height")


def _intersection(a: dict, b: dict) -> int:
    left = max(_int_value(a, "x"), _int_value(b, "x"))
    top = max(_int_value(a, "y"), _int_value(b, "y"))
    right = min(_right(a), _right(b))
    bottom = min(_bottom(a), _bottom(b))
    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def _center_inside(box: dict, region: dict) -> bool:
    cx = _int_value(box, "x") + _int_value(box, "width") / 2
    cy = _int_value(box, "y") + _int_value(box, "height") / 2
    return (
        _int_value(region, "x") <= cx <= _right(region)
        and _int_value(region, "y") <= cy <= _bottom(region)
    )


def assign_layout_region(box: dict, regions: list[dict]) -> dict | None:
    """Assign an OCR box to the best matching layout region."""
    box_area = max(1, _area(box))
    candidates = []
    for index, region in enumerate(regions):
        overlap_ratio = _intersection(box, region) / box_area
        center_inside = _center_inside(box, region)
        if overlap_ratio < 0.55 and not center_inside:
            continue
        candidates.append(
            {
                "overlap_ratio": overlap_ratio,
                "center_inside": center_inside,
                "region_area": _area(region),
                "layout_score": float(region.get("score", 0.0) or 0.0),
                "index": index,
                "region": region,
            }
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item["overlap_ratio"],
            1 if item["center_inside"] else 0,
            -item["region_area"],
            item["layout_score"],
            -item["index"],
        ),
        reverse=True,
    )
    return candidates[0]["region"]


def _horizontal_overlap_ratio(a: dict, b: dict) -> float:
    left = max(_int_value(a, "x"), _int_value(b, "x"))
    right = min(_right(a), _right(b))
    overlap = max(0, right - left)
    return overlap / max(1, min(_int_value(a, "width"), _int_value(b, "width")))


def _looks_like_standalone_marker(text: str) -> bool:
    compact = (text or "").strip()
    if not compact:
        return True
    if len(compact) <= 2 and all(not ch.isalnum() for ch in compact):
        return True
    if compact.isdigit() and len(compact) <= 2:
        return True
    return bool(re.fullmatch(r"([A-Za-z]|\d{1,2})[\.)]|[-*\u2022]+", compact))


def _rgb_tuple(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    compact = str(value).strip().lstrip("#")
    if len(compact) != 6:
        return None
    try:
        return (
            int(compact[0:2], 16),
            int(compact[2:4], 16),
            int(compact[4:6], 16),
        )
    except ValueError:
        return None


def _colors_match(a: str | None, b: str | None) -> bool:
    a_rgb = _rgb_tuple(a)
    b_rgb = _rgb_tuple(b)
    if a_rgb is None or b_rgb is None:
        return a == b
    distance = sum((left - right) ** 2 for left, right in zip(a_rgb, b_rgb)) ** 0.5
    return distance <= 18


def _same_style(a: dict, b: dict, *, allow_bold_noise: bool = False) -> bool:
    a_font_size = float(a.get("font_size", 16) or 16)
    b_font_size = float(b.get("font_size", 16) or 16)
    if abs(a_font_size - b_font_size) > max(5, max(a_font_size, b_font_size) * 0.25):
        return False
    if not _colors_match(a.get("font_color"), b.get("font_color")):
        return False
    if a.get("font_name") != b.get("font_name"):
        return False
    if a.get("italic") != b.get("italic"):
        return False
    if a.get("bold") != b.get("bold") and not allow_bold_noise:
        return False
    return True


def _rich_segment(item: dict, text: str | None = None) -> dict:
    return {
        "text": str(item.get("text") if text is None else text),
        "font_size": int(round(float(item.get("font_size", 16) or 16))),
        "font_name": item.get("font_name"),
        "font_color": item.get("font_color"),
        "bold": bool(item.get("bold", False)),
        "italic": bool(item.get("italic", False)),
        "align": item.get("align", "left"),
    }


def _rich_text_lines_for_item(item: dict) -> list[list[dict]]:
    rich_lines = item.get("rich_text_lines")
    if isinstance(rich_lines, list) and rich_lines:
        normalized: list[list[dict]] = []
        for line in rich_lines:
            if not isinstance(line, list):
                continue
            runs = [{**_rich_segment(item), **run} for run in line
                    if isinstance(run, dict) and str(run.get("text") or "")]
            if runs:
                normalized.append(runs)
        if normalized:
            return normalized
    return [[_rich_segment(item, str(item.get("text", "")).strip())]]


def rich_text_runs_for_inline(item: dict, prefix: str = "") -> list[dict]:
    """Preserve existing run styles while joining OCR fragments on the same row."""
    runs = []
    for line in _rich_text_lines_for_item(item):
        if runs:
            line[0]["text"] = "\n" + line[0]["text"]
        runs.extend(line)
    while runs and not runs[0]["text"].strip():
        runs.pop(0)
    while runs and not runs[-1]["text"].strip():
        runs.pop()
    if not runs:
        return []
    runs[0]["text"] = prefix + runs[0]["text"].lstrip()
    runs[-1]["text"] = runs[-1]["text"].rstrip()
    return runs


def _allows_body_bold_noise(a: dict, b: dict, median_height: float) -> bool:
    if a.get("bold") == b.get("bold"):
        return False
    if a.get("italic") != b.get("italic"):
        return False
    if a.get("font_name") != b.get("font_name"):
        return False
    if not _colors_match(a.get("font_color"), b.get("font_color")):
        return False

    a_font_size = float(a.get("font_size", 16) or 16)
    b_font_size = float(b.get("font_size", 16) or 16)
    if abs(a_font_size - b_font_size) > max(3, max(a_font_size, b_font_size) * 0.12):
        return False

    text_lengths = [
        len(str(a.get("text") or "").strip()),
        len(str(b.get("text") or "").strip()),
    ]
    widths = [_int_value(a, "width"), _int_value(b, "width")]
    if max(text_lengths) < 20 and max(widths) < max(280, int(round(7 * median_height))):
        return False

    for key in ("align",):
        if a.get(key) != b.get(key):
            return False
    return True


def _vertical_overlap_ratio(a: dict, b: dict) -> float:
    top = max(_int_value(a, "y"), _int_value(b, "y"))
    bottom = min(_bottom(a), _bottom(b))
    overlap = max(0, bottom - top)
    return overlap / max(1, min(_int_value(a, "height"), _int_value(b, "height")))


def _is_cjk(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _join_inline_text(left: str, right: str) -> str:
    left = str(left or "").rstrip()
    right = str(right or "").lstrip()
    if not left:
        return right
    if not right:
        return left
    if _is_cjk(left[-1]) or _is_cjk(right[0]):
        return f"{left}{right}"
    if left[-1] in "-/+(" or right[0] in "-/+,.;:)]}":
        return f"{left}{right}"
    return f"{left} {right}"


def _can_merge_inline_fragment(prev: dict, current: dict, median_height: float) -> bool:
    if prev.get("_layout_region_id") != current.get("_layout_region_id"):
        return False
    if not prev.get("_layout_region_id"):
        return False
    if not str(prev.get("text") or "").strip() or not str(current.get("text") or "").strip():
        return False
    if prev.get("mask_only") or current.get("mask_only"):
        return False
    if _int_value(current, "x") < _int_value(prev, "x"):
        return False
    if _vertical_overlap_ratio(prev, current) < 0.65:
        return False

    gap = _int_value(current, "x") - _right(prev)
    left_slop = max(12, int(round(0.65 * median_height)))
    if prev.get("_layout_label") == "table":
        right_slop = max(12, int(round(0.35 * median_height)))
    else:
        right_slop = max(24, int(round(1.15 * median_height)))
    return -left_slop <= gap <= right_slop


def _visual_line_sort_key(item: dict, median_height: float):
    center_y = _int_value(item, "y") + _int_value(item, "height") / 2
    line_bucket = int(center_y // max(1, int(round(0.9 * median_height))))
    return (item["_layout_order"], line_bucket, _int_value(item, "x"), _int_value(item, "y"))


def _merge_inline_group(group: list[dict]) -> dict:
    left = min(_int_value(item, "x") for item in group)
    top = min(_int_value(item, "y") for item in group)
    right = max(_right(item) for item in group)
    bottom = max(_bottom(item) for item in group)
    font_sizes = [float(item.get("font_size", 16) or 16) for item in group]
    merged = dict(group[0])
    text = str(group[0].get("text", "")).strip()
    rich_line = rich_text_runs_for_inline(group[0])
    for item in group[1:]:
        right_text = str(item.get("text", "")).strip()
        joined_text = _join_inline_text(text, right_text)
        inserted = ""
        if joined_text.startswith(text) and joined_text.endswith(right_text):
            inserted = joined_text[len(text) : len(joined_text) - len(right_text)]
        rich_line.extend(rich_text_runs_for_inline(item, inserted))
        text = joined_text
    merged.update(
        {
            "x": left,
            "y": top,
            "width": right - left,
            "height": bottom - top,
            "text": text,
            "font_size": int(round(median(font_sizes))),
            "merged_inline_count": len(group),
            "rich_text_lines": [rich_line],
        }
    )
    return merged


def _merge_inline_fragments(annotated: list[dict], median_height: float) -> list[dict]:
    if len(annotated) < 2:
        return annotated

    output: list[dict] = []
    group: list[dict] = []

    def flush_group():
        nonlocal group
        if len(group) >= 2:
            output.append(_merge_inline_group(group))
        else:
            output.extend(group)
        group = []

    def inline_sort_key(box: dict):
        center_y = _int_value(box, "y") + _int_value(box, "height") / 2
        line_bucket = int(center_y // max(1, median_height))
        return (box["_layout_order"], line_bucket, box.get("x", 0))

    for item in sorted(annotated, key=inline_sort_key):
        if not group:
            group = [item]
            continue
        if _can_merge_inline_fragment(group[-1], item, median_height):
            group.append(item)
        else:
            flush_group()
            group = [item]

    flush_group()
    return output


def _can_merge_adjacent(prev: dict, current: dict, median_height: float) -> bool:
    if prev.get("_layout_region_id") != current.get("_layout_region_id"):
        return False
    if prev.get("_layout_label") not in MERGEABLE_LAYOUT_LABELS:
        return False
    if not str(prev.get("text") or "").strip() or not str(current.get("text") or "").strip():
        return False
    if prev.get("mask_only") or current.get("mask_only"):
        return False
    if _looks_like_standalone_marker(str(prev.get("text") or "")):
        return False
    if _looks_like_standalone_marker(str(current.get("text") or "")):
        return False
    if _horizontal_overlap_ratio(prev, current) < 0.45:
        return False

    left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
    if left_delta > max(18, int(round(0.35 * median_height))):
        return False

    gap = _int_value(current, "y") - _bottom(prev)
    if gap < -max(4, int(round(0.15 * median_height))):
        return False
    if gap > max(32, int(round(1.6 * median_height))):
        return False
    allow_bold_noise = _allows_body_bold_noise(prev, current, median_height)
    if not _same_style(prev, current, allow_bold_noise=allow_bold_noise):
        return False
    return True


def _can_consider_llm_adjacent(prev: dict, current: dict, median_height: float) -> bool:
    if prev.get("_layout_region_id") != current.get("_layout_region_id"):
        return False
    if prev.get("_layout_label") not in LLM_MERGEABLE_LAYOUT_LABELS:
        return False
    if not str(prev.get("text") or "").strip() or not str(current.get("text") or "").strip():
        return False
    if prev.get("mask_only") or current.get("mask_only"):
        return False
    if _looks_like_standalone_marker(str(prev.get("text") or "")):
        return False
    if _looks_like_standalone_marker(str(current.get("text") or "")):
        return False

    horizontal_overlap = _horizontal_overlap_ratio(prev, current)
    left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
    if horizontal_overlap < 0.25 and left_delta > max(64, int(round(1.4 * median_height))):
        return False

    gap = _int_value(current, "y") - _bottom(prev)
    max_overlap = max(8, int(round(0.25 * median_height)))
    if horizontal_overlap >= 0.55 or left_delta <= max(48, int(round(1.1 * median_height))):
        max_overlap = max(max_overlap, int(round(0.75 * median_height)))
    if gap < -max_overlap:
        return False
    if gap > max(48, int(round(2.2 * median_height))):
        return False
    return True


def _looks_title_like_group(group: list[dict]) -> bool:
    if len(group) < 2:
        return False
    first = str(group[0].get("text") or "").strip()
    rest_lengths = [len(str(item.get("text") or "").strip()) for item in group[1:]]
    if not first or not rest_lengths:
        return False
    return len(first) <= 12 and max(rest_lengths) >= len(first) * 3


def _looks_like_step_heading(text: str) -> bool:
    return bool(STEP_HEADING_RE.match((text or "").strip()))


def _can_follow_step_heading(prev: dict, current: dict, median_height: float) -> bool:
    text = str(current.get("text") or "").strip()
    if not text or _looks_like_standalone_marker(text) or _looks_like_step_heading(text):
        return False
    if current.get("mask_only"):
        return False
    if _int_value(current, "y") <= _int_value(prev, "y"):
        return False

    horizontal_overlap = _horizontal_overlap_ratio(prev, current)
    left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
    if horizontal_overlap < 0.18 and left_delta > max(72, int(round(1.6 * median_height))):
        return False

    gap = _int_value(current, "y") - _bottom(prev)
    max_overlap = max(8, int(round(0.75 * median_height)))
    if gap < -max_overlap:
        return False
    if gap > max(96, int(round(2.8 * median_height))):
        return False
    return True


def _step_heading_line_groups(annotated: list[dict], median_height: float) -> list[list[str]]:
    visual_items = sorted(annotated, key=lambda item: (_int_value(item, "y"), _int_value(item, "x")))
    groups: list[list[str]] = []
    claimed: set[str] = set()

    for index, item in enumerate(visual_items):
        line_id = item.get("_merge_line_id")
        if not line_id or line_id in claimed:
            continue
        if not _looks_like_step_heading(str(item.get("text") or "")):
            continue

        group = [item]
        current = item
        for candidate in visual_items[index + 1 :]:
            candidate_id = candidate.get("_merge_line_id")
            if not candidate_id or candidate_id in claimed:
                continue
            if _looks_like_step_heading(str(candidate.get("text") or "")):
                break
            if not _can_follow_step_heading(current, candidate, median_height):
                break
            group.append(candidate)
            current = candidate
            if len(group) >= 4:
                break

        if len(group) >= 2:
            group_ids = [str(group_item["_merge_line_id"]) for group_item in group]
            groups.append(group_ids)
            claimed.update(group_ids)

    return groups


def _layout_box(region: dict) -> dict:
    return {
        "x": _int_value(region, "x"),
        "y": _int_value(region, "y"),
        "width": _int_value(region, "width"),
        "height": _int_value(region, "height"),
    }


def _clean_internal_keys(item: dict) -> dict:
    cleaned = dict(item)
    for key in (
        "_layout_region_id",
        "_layout_label",
        "_layout_order",
        "_layout_box",
        "_layout_score",
        "_merge_line_id",
    ):
        cleaned.pop(key, None)
    return cleaned


def _merge_group(
    group: list[dict],
    *,
    strategy: str = "layout_assisted_ocr_textbox_merge",
) -> dict:
    left = min(_int_value(item, "x") for item in group)
    top = min(_int_value(item, "y") for item in group)
    right = max(_right(item) for item in group)
    bottom = max(_bottom(item) for item in group)
    first = group[0]
    font_sizes = [float(item.get("font_size", 16) or 16) for item in group]

    merged = _clean_internal_keys(first)
    rich_text_lines: list[list[dict]] = []
    for item in group:
        rich_text_lines.extend(_rich_text_lines_for_item(item))
    merged.update(
        {
            "x": left,
            "y": top,
            "width": right - left,
            "height": bottom - top,
            "text": "\n".join(str(item.get("text", "")).strip() for item in group),
            "font_size": int(round(median(font_sizes))),
            "merged_from_count": len(group),
            "merge_strategy": strategy,
            "layout_region_id": first.get("_layout_region_id"),
            "layout_label": first.get("_layout_label"),
            "rich_text_lines": rich_text_lines,
        }
    )
    return merged


def _candidate_line(item: dict) -> dict:
    return {
        "id": item["_merge_line_id"],
        "text": str(item.get("text") or "").strip(),
        "x": _int_value(item, "x"),
        "y": _int_value(item, "y"),
        "width": _int_value(item, "width"),
        "height": _int_value(item, "height"),
        "font_size": int(round(float(item.get("font_size", 16) or 16))),
        "bold": bool(item.get("bold")),
        "italic": bool(item.get("italic")),
        "align": str(item.get("align") or "left"),
    }


def _full_page_line(item: dict, visual_order: int) -> dict:
    return {
        "id": item["_merge_line_id"],
        "text": str(item.get("text") or "").strip(),
        "x": _int_value(item, "x"),
        "y": _int_value(item, "y"),
        "width": _int_value(item, "width"),
        "height": _int_value(item, "height"),
        "font_size": int(round(float(item.get("font_size", 16) or 16))),
        "font_name": item.get("font_name"),
        "font_color": item.get("font_color"),
        "bold": bool(item.get("bold")),
        "italic": bool(item.get("italic")),
        "align": str(item.get("align") or "left"),
        "layout_region_id": item.get("_layout_region_id"),
        "layout_label": item.get("_layout_label"),
        "layout_order": item.get("_layout_order"),
        "layout_box": item.get("_layout_box"),
        "visual_order": visual_order,
    }


def _build_full_page_llm_payload(
    annotated: list[dict],
    page_size: tuple[int, int] | None = None,
) -> dict:
    payload = {
        "page_width": int(page_size[0]) if page_size else None,
        "page_height": int(page_size[1]) if page_size else None,
        "lines": [_full_page_line(item, index + 1) for index, item in enumerate(annotated)],
    }
    return payload


def _append_llm_candidate(candidates: list[dict], group: list[dict]):
    if len(group) < 2:
        return
    line_ids = [str(item.get("_merge_line_id")) for item in group if item.get("_merge_line_id")]
    if len(line_ids) < 2:
        return
    for candidate in candidates:
        existing_ids = [line.get("id") for line in candidate.get("lines", [])]
        if existing_ids == line_ids:
            return
    candidates.append(
        {
            "candidate_id": f"cand-{len(candidates) + 1}",
            "layout_region_id": group[0].get("_layout_region_id"),
            "layout_label": group[0].get("_layout_label"),
            "layout_order": group[0].get("_layout_order"),
            "layout_box": group[0].get("_layout_box"),
            "lines": [_candidate_line(item) for item in group],
        }
    )


def _can_consider_local_vertical_adjacent(
    prev: dict,
    current: dict,
    median_height: float,
    *,
    layout_label: str,
    max_gap_factor: float = 2.2,
    max_gap_cap: int | None = None,
) -> bool:
    if prev.get("_layout_region_id") != current.get("_layout_region_id"):
        return False
    if prev.get("_layout_label") != layout_label:
        return False
    if not str(prev.get("text") or "").strip() or not str(current.get("text") or "").strip():
        return False
    if prev.get("mask_only") or current.get("mask_only"):
        return False
    if _looks_like_standalone_marker(str(prev.get("text") or "")):
        return False
    if _looks_like_standalone_marker(str(current.get("text") or "")):
        return False
    if _int_value(current, "y") <= _int_value(prev, "y"):
        return False

    horizontal_overlap = _horizontal_overlap_ratio(prev, current)
    left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
    if horizontal_overlap < 0.25 and left_delta > max(80, int(round(1.8 * median_height))):
        return False

    gap = _int_value(current, "y") - _bottom(prev)
    max_overlap = max(8, int(round(0.25 * median_height)))
    if horizontal_overlap >= 0.55 or left_delta <= max(56, int(round(1.2 * median_height))):
        max_overlap = max(max_overlap, int(round(0.75 * median_height)))
    if gap < -max_overlap:
        return False
    max_gap = max(48, int(round(max_gap_factor * median_height)))
    if max_gap_cap is not None:
        max_gap = min(max_gap, max_gap_cap)
    if gap > max_gap:
        return False
    return True


def _can_consider_table_cell_adjacent(prev: dict, current: dict, median_height: float) -> bool:
    return _can_consider_local_vertical_adjacent(
        prev,
        current,
        median_height,
        layout_label="table",
    )


def _can_consider_image_callout_adjacent(prev: dict, current: dict, median_height: float) -> bool:
    if _horizontal_overlap_ratio(prev, current) < 0.25:
        return False
    return _can_consider_local_vertical_adjacent(
        prev,
        current,
        median_height,
        layout_label="image",
        max_gap_factor=1.6,
        max_gap_cap=80,
    )


def _has_table_cell_predecessor(item: dict, table_items: list[dict], median_height: float) -> bool:
    for previous in table_items:
        if previous is item:
            break
        if _can_consider_table_cell_adjacent(previous, item, median_height):
            return True
    return False


def _has_image_callout_predecessor(item: dict, image_items: list[dict], median_height: float) -> bool:
    for previous in image_items:
        if previous is item:
            break
        if _can_consider_image_callout_adjacent(previous, item, median_height):
            return True
    return False


def _next_vertical_item(
    current: dict,
    items: list[dict],
    group_ids: set[int],
    median_height: float,
    can_consider,
) -> dict | None:
    matches = [
        item
        for item in items
        if id(item) not in group_ids and can_consider(current, item, median_height)
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: (
            _int_value(item, "y"),
            abs(_int_value(item, "x") - _int_value(current, "x")),
            _int_value(item, "x"),
        ),
    )


def _next_table_cell_item(
    current: dict,
    table_items: list[dict],
    group_ids: set[int],
    median_height: float,
) -> dict | None:
    return _next_vertical_item(
        current,
        table_items,
        group_ids,
        median_height,
        _can_consider_table_cell_adjacent,
    )


def _can_consider_visual_column_adjacent(prev: dict, current: dict, median_height: float) -> bool:
    if prev.get("_layout_label") in NON_VISUAL_LLM_LAYOUT_LABELS:
        return False
    if current.get("_layout_label") in NON_VISUAL_LLM_LAYOUT_LABELS:
        return False
    if not str(prev.get("text") or "").strip() or not str(current.get("text") or "").strip():
        return False
    if prev.get("mask_only") or current.get("mask_only"):
        return False
    if _looks_like_standalone_marker(str(prev.get("text") or "")):
        return False
    if _looks_like_standalone_marker(str(current.get("text") or "")):
        return False
    if _int_value(current, "y") <= _int_value(prev, "y"):
        return False

    horizontal_overlap = _horizontal_overlap_ratio(prev, current)
    left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
    if horizontal_overlap < 0.18 and left_delta > max(80, int(round(1.8 * median_height))):
        return False

    gap = _int_value(current, "y") - _bottom(prev)
    max_overlap = max(8, int(round(0.75 * median_height)))
    if gap < -max_overlap:
        return False
    if gap > max(96, int(round(2.8 * median_height))):
        return False
    return True


def _has_visual_column_predecessor(item: dict, items: list[dict], median_height: float) -> bool:
    for previous in items:
        if previous is item:
            break
        if _can_consider_visual_column_adjacent(previous, item, median_height):
            return True
    return False


def _append_visual_column_llm_candidates(candidates: list[dict], annotated: list[dict], median_height: float):
    visual_items = sorted(annotated, key=lambda item: (_int_value(item, "y"), _int_value(item, "x")))
    for item in visual_items:
        if _has_visual_column_predecessor(item, visual_items, median_height):
            continue
        group = [item]
        group_ids = {id(item)}
        current = item
        while True:
            next_item = _next_vertical_item(
                current,
                visual_items,
                group_ids,
                median_height,
                _can_consider_visual_column_adjacent,
            )
            if next_item is None:
                break
            group.append(next_item)
            group_ids.add(id(next_item))
            current = next_item
            if len(group) >= 8:
                break
        _append_llm_candidate(candidates, group)


def _append_table_llm_candidates(candidates: list[dict], annotated: list[dict], median_height: float):
    by_region: dict[str, list[dict]] = {}
    for item in annotated:
        if item.get("_layout_label") == "table" and item.get("_layout_region_id"):
            by_region.setdefault(str(item.get("_layout_region_id")), []).append(item)

    for table_items in by_region.values():
        table_items.sort(key=lambda item: (_int_value(item, "y"), _int_value(item, "x")))
        for item in table_items:
            if _has_table_cell_predecessor(item, table_items, median_height):
                continue
            group = [item]
            group_ids = {id(item)}
            current = item
            while True:
                next_item = _next_table_cell_item(current, table_items, group_ids, median_height)
                if next_item is None:
                    break
                group.append(next_item)
                group_ids.add(id(next_item))
                current = next_item
            _append_llm_candidate(candidates, group)


def _append_image_callout_llm_candidates(candidates: list[dict], annotated: list[dict], median_height: float):
    by_region: dict[str, list[dict]] = {}
    for item in annotated:
        if item.get("_layout_label") == "image" and item.get("_layout_region_id"):
            by_region.setdefault(str(item.get("_layout_region_id")), []).append(item)

    for image_items in by_region.values():
        image_items.sort(key=lambda item: (_int_value(item, "y"), _int_value(item, "x")))
        for item in image_items:
            if _has_image_callout_predecessor(item, image_items, median_height):
                continue
            group = [item]
            group_ids = {id(item)}
            current = item
            while True:
                next_item = _next_vertical_item(
                    current,
                    image_items,
                    group_ids,
                    median_height,
                    _can_consider_image_callout_adjacent,
                )
                if next_item is None:
                    break
                group.append(next_item)
                group_ids.add(id(next_item))
                current = next_item
            _append_llm_candidate(candidates, group)


def _build_llm_merge_candidates(annotated: list[dict], median_height: float) -> list[dict]:
    candidates: list[dict] = []
    group: list[dict] = []

    def flush_group():
        nonlocal group
        _append_llm_candidate(candidates, group)
        group = []

    for item in annotated:
        if item.get("_layout_label") not in (LLM_MERGEABLE_LAYOUT_LABELS - {"table"}):
            flush_group()
            continue

        if not group:
            group = [item]
            continue

        if _can_consider_llm_adjacent(group[-1], item, median_height):
            group.append(item)
        else:
            flush_group()
            group = [item]

    flush_group()
    _append_table_llm_candidates(candidates, annotated, median_height)
    _append_image_callout_llm_candidates(candidates, annotated, median_height)
    _append_visual_column_llm_candidates(candidates, annotated, median_height)
    return candidates


def _llm_line_groups(candidates: list[dict], decisions: list[dict]) -> list[list[str]]:
    candidate_lines = {
        candidate["candidate_id"]: [line["id"] for line in candidate.get("lines", [])]
        for candidate in candidates
    }
    groups: list[list[str]] = []
    used_line_ids: set[str] = set()

    for decision in decisions or []:
        if not isinstance(decision, dict):
            continue
        candidate_id = decision.get("candidate_id")
        line_ids = decision.get("line_ids")
        if not isinstance(candidate_id, str) or not isinstance(line_ids, list):
            continue
        if len(line_ids) < 2:
            continue
        if any(not isinstance(line_id, str) for line_id in line_ids):
            continue

        ordered_ids = candidate_lines.get(candidate_id)
        if not ordered_ids:
            continue
        try:
            indexes = [ordered_ids.index(line_id) for line_id in line_ids]
        except ValueError:
            continue
        if indexes != sorted(indexes):
            continue
        if any(right != left + 1 for left, right in zip(indexes, indexes[1:])):
            continue
        if any(line_id in used_line_ids for line_id in line_ids):
            continue

        ordered_group = [ordered_ids[index] for index in indexes]
        used_line_ids.update(ordered_group)
        groups.append(ordered_group)

    return groups


def _is_safe_full_page_llm_group(group: list[dict], median_height: float) -> bool:
    if len(group) < 2:
        return False
    if _is_safe_title_full_page_llm_group(group, median_height):
        return True
    for item in group:
        text = str(item.get("text") or "")
        if not text.strip() or item.get("mask_only"):
            return False
        if _looks_like_standalone_marker(text):
            return False
        if item.get("_layout_label") in NON_VISUAL_LLM_LAYOUT_LABELS:
            return False

    ordered = sorted(group, key=lambda item: _visual_line_sort_key(item, median_height))
    same_row_transitions = [
        _is_same_visual_row_full_page_transition(prev, current, median_height)
        for prev, current in zip(ordered, ordered[1:])
    ]
    if same_row_transitions and all(same_row_transitions):
        return False

    row_box = dict(ordered[0])
    prev = ordered[0]
    for current in ordered[1:]:
        if _is_same_visual_row_full_page_transition(prev, current, median_height):
            row_box = _combined_box([row_box, current])
            prev = current
            continue

        horizontal_overlap = _horizontal_overlap_ratio(row_box, current)
        left_delta = abs(_int_value(row_box, "x") - _int_value(current, "x"))
        if horizontal_overlap < 0.12 and left_delta > max(140, int(round(3.0 * median_height))):
            return False

        gap = _int_value(current, "y") - _bottom(row_box)
        max_overlap = max(14, int(round(0.9 * median_height)))
        if gap < -max_overlap:
            return False
        if gap > max(180, int(round(4.5 * median_height))):
            return False
        row_box = dict(current)
        prev = current
    return True


def _is_safe_title_full_page_llm_group(group: list[dict], median_height: float) -> bool:
    if len(group) < 2 or len(group) > 8:
        return False
    if any(item.get("_layout_label") not in TITLE_LLM_LAYOUT_LABELS for item in group):
        return False

    region_ids = {item.get("_layout_region_id") for item in group}
    if len(region_ids) != 1 or None in region_ids:
        return False

    font_sizes = [max(1.0, float(item.get("font_size", 16) or 16)) for item in group]
    if max(font_sizes) / min(font_sizes) > 1.7:
        return False

    ordered = sorted(group, key=lambda item: (_int_value(item, "y"), _int_value(item, "x")))
    for prev, current in zip(ordered, ordered[1:]):
        for item in (prev, current):
            text = str(item.get("text") or "")
            if not text.strip() or item.get("mask_only") or _looks_like_standalone_marker(text):
                return False

        horizontal_overlap = _horizontal_overlap_ratio(prev, current)
        left_delta = abs(_int_value(prev, "x") - _int_value(current, "x"))
        if horizontal_overlap < 0.08 and left_delta > max(180, int(round(3.2 * median_height))):
            return False

        gap = _int_value(current, "y") - _bottom(prev)
        max_overlap = max(24, int(round(1.0 * median_height)))
        if gap < -max_overlap:
            return False
        if gap > max(220, int(round(4.8 * median_height))):
            return False

    return True


def _combined_box(items: list[dict]) -> dict:
    left = min(_int_value(item, "x") for item in items)
    top = min(_int_value(item, "y") for item in items)
    right = max(_right(item) for item in items)
    bottom = max(_bottom(item) for item in items)
    return {
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
    }


def _is_same_visual_row_full_page_transition(prev: dict, current: dict, median_height: float) -> bool:
    if _vertical_overlap_ratio(prev, current) < 0.45:
        return False
    if _int_value(current, "x") < _int_value(prev, "x"):
        return False

    horizontal_gap = _int_value(current, "x") - _right(prev)
    if horizontal_gap < -max(120, int(round(1.0 * median_height))):
        return False
    if horizontal_gap > max(280, int(round(2.4 * median_height))):
        return False
    return True


def _full_page_llm_line_groups(
    annotated: list[dict],
    decisions: list[dict],
    median_height: float,
    *,
    vision_mode: bool = False,
) -> list[list[str]]:
    ordered_ids = [str(item["_merge_line_id"]) for item in annotated]
    items_by_line_id = {str(item["_merge_line_id"]): item for item in annotated}
    groups: list[list[str]] = []
    used_line_ids: set[str] = set()

    for decision in decisions or []:
        if not isinstance(decision, dict):
            continue
        line_ids = decision.get("ids")
        if not isinstance(line_ids, list):
            line_ids = decision.get("line_ids")
        if not isinstance(line_ids, list) or len(line_ids) < 2:
            continue
        requested_ids = [line_id for line_id in line_ids if isinstance(line_id, str)]
        if len(requested_ids) < 2:
            continue
        confidence = decision.get("confidence")
        decision_uses_vision = vision_mode and decision.get("_vision_fallback") is not True
        if decision_uses_vision:
            if not isinstance(confidence, (int, float)) or float(confidence) < FULL_PAGE_VISION_LLM_MIN_CONFIDENCE:
                continue
            if decision.get("merge_kind") not in FULL_PAGE_VISION_MERGE_KINDS:
                continue
        elif isinstance(confidence, (int, float)) and float(confidence) < FULL_PAGE_LLM_MIN_CONFIDENCE:
            continue
        if any(line_id in used_line_ids for line_id in requested_ids):
            continue
        if any(line_id not in items_by_line_id for line_id in requested_ids):
            continue
        if len(set(requested_ids)) != len(requested_ids):
            continue

        requested_set = set(requested_ids)
        ordered_group = [line_id for line_id in ordered_ids if line_id in requested_set]
        group_items = [items_by_line_id[line_id] for line_id in ordered_group]
        if not _is_safe_full_page_llm_group(group_items, median_height):
            continue
        used_line_ids.update(ordered_group)
        groups.append(ordered_group)

    return groups


def merge_ocr_textboxes_with_layout(
    text_boxes: list[dict],
    layout_regions: list[dict],
    *,
    enabled: bool,
    llm_merge_decider: LlmMergeDecider | None = None,
    llm_merge_mode: str = LLM_MERGE_MODE_CANDIDATE,
    page_size: tuple[int, int] | None = None,
    page_image_data_url: str | None = None,
) -> list[dict]:
    """Return export text boxes, merging safe body lines inside layout regions."""
    normalized_llm_merge_mode = (llm_merge_mode or LLM_MERGE_MODE_CANDIDATE).strip()
    if normalized_llm_merge_mode not in {
        LLM_MERGE_MODE_RULE_ONLY,
        LLM_MERGE_MODE_CANDIDATE,
        LLM_MERGE_MODE_FULL_PAGE,
        LLM_MERGE_MODE_FULL_PAGE_VISION,
        LLM_MERGE_MODE_DISABLED,
    }:
        normalized_llm_merge_mode = LLM_MERGE_MODE_CANDIDATE

    if not enabled or normalized_llm_merge_mode == LLM_MERGE_MODE_DISABLED or not layout_regions or len(text_boxes) < 2:
        return text_boxes

    annotated: list[dict] = []
    for box in text_boxes:
        item = dict(box)
        region = assign_layout_region(item, layout_regions)
        if region:
            item["_layout_region_id"] = region["id"]
            item["_layout_label"] = region["label"]
            item["_layout_order"] = int(region.get("order", 999999))
            item["_layout_box"] = _layout_box(region)
            item["_layout_score"] = float(region.get("score", 0.0) or 0.0)
        else:
            item["_layout_region_id"] = None
            item["_layout_label"] = None
            item["_layout_order"] = 999999
            item["_layout_box"] = None
            item["_layout_score"] = 0.0
        annotated.append(item)

    line_heights = [max(1, _int_value(item, "height", 1)) for item in annotated]
    median_height = float(median(line_heights)) if line_heights else 16.0
    annotated = _merge_inline_fragments(annotated, median_height)
    annotated.sort(key=lambda item: _visual_line_sort_key(item, median_height))
    for index, item in enumerate(annotated):
        item["_merge_line_id"] = f"line-{index + 1}"

    full_page_mode = normalized_llm_merge_mode in {
        LLM_MERGE_MODE_FULL_PAGE,
        LLM_MERGE_MODE_FULL_PAGE_VISION,
    }
    vision_mode = normalized_llm_merge_mode == LLM_MERGE_MODE_FULL_PAGE_VISION
    step_groups = [] if full_page_mode else _step_heading_line_groups(annotated, median_height)
    llm_groups: list[list[str]] = []
    if llm_merge_decider and normalized_llm_merge_mode != LLM_MERGE_MODE_RULE_ONLY:
        if full_page_mode and hasattr(llm_merge_decider, "decide_page_groups"):
            try:
                page_payload = _build_full_page_llm_payload(annotated, page_size)
                if vision_mode and page_image_data_url and hasattr(llm_merge_decider, "decide_page_groups_with_image"):
                    decisions = llm_merge_decider.decide_page_groups_with_image(page_payload, page_image_data_url)
                else:
                    decisions = [
                        dict(decision, _vision_fallback=True)
                        for decision in llm_merge_decider.decide_page_groups(page_payload)
                    ]
                llm_groups = _full_page_llm_line_groups(
                    annotated,
                    decisions,
                    median_height,
                    vision_mode=vision_mode,
                )
            except Exception:
                llm_groups = []
        elif not full_page_mode:
            candidates = _build_llm_merge_candidates(annotated, median_height)
            if candidates:
                try:
                    llm_groups = _llm_line_groups(candidates, llm_merge_decider(candidates))
                except Exception:
                    llm_groups = []

    items_by_line_id = {item["_merge_line_id"]: item for item in annotated}
    prioritized_groups_by_start: dict[str, tuple[list[str], str]] = {}
    claimed_priority_line_ids: set[str] = set()
    for group_ids, strategy in [
        *[(group_ids, "step_heading_ocr_textbox_merge") for group_ids in step_groups],
        *[
            (
                group_ids,
                (
                    "full_page_vision_llm_ocr_textbox_merge"
                    if vision_mode
                    else "full_page_llm_ocr_textbox_merge"
                    if full_page_mode
                    else "llm_assisted_ocr_textbox_merge"
                ),
            )
            for group_ids in llm_groups
        ],
    ]:
        if not group_ids:
            continue
        if any(line_id in claimed_priority_line_ids for line_id in group_ids):
            continue
        prioritized_groups_by_start[group_ids[0]] = (group_ids, strategy)
        claimed_priority_line_ids.update(group_ids)

    used_priority_line_ids: set[str] = set()

    output: list[dict] = []
    group: list[dict] = []

    def flush_group():
        nonlocal group
        if len(group) >= 2:
            if not _looks_title_like_group(group):
                output.append(_merge_group(group, strategy="layout_assisted_ocr_textbox_merge"))
            else:
                output.extend(_clean_internal_keys(item) for item in group)
        else:
            output.extend(_clean_internal_keys(item) for item in group)
        group = []

    for item in annotated:
        line_id = item.get("_merge_line_id")
        if line_id in used_priority_line_ids:
            continue
        priority_group = prioritized_groups_by_start.get(line_id)
        if priority_group:
            priority_group_ids, priority_strategy = priority_group
            flush_group()
            llm_items = [
                items_by_line_id[group_line_id]
                for group_line_id in priority_group_ids
                if group_line_id in items_by_line_id
            ]
            if len(llm_items) >= 2:
                output.append(_merge_group(llm_items, strategy=priority_strategy))
                used_priority_line_ids.update(priority_group_ids)
                continue

        if full_page_mode:
            flush_group()
            output.append(_clean_internal_keys(item))
            continue

        if item.get("_layout_label") not in MERGEABLE_LAYOUT_LABELS:
            flush_group()
            output.append(_clean_internal_keys(item))
            continue

        if not group:
            group = [item]
            continue

        if _can_merge_adjacent(group[-1], item, median_height):
            group.append(item)
        else:
            flush_group()
            group = [item]

    flush_group()
    return output
