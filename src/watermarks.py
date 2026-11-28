"""Shared detection rules for removable bottom-right notebook watermarks."""

import unicodedata


NOTEBOOK_WATERMARK_TEXT_MARKERS = {
    "notebooklm": "notebooklm",
    "gemininotebook": "gemini_notebook",
}

_PARTIAL_WATERMARK_MIN_CENTER_X = 0.84
_PARTIAL_WATERMARK_MIN_CENTER_Y = 0.90
_PARTIAL_WATERMARK_MAX_WIDTH_RATIO = 0.18
_PARTIAL_WATERMARK_MAX_HEIGHT_RATIO = 0.08


def normalize_watermark_text(value: str) -> str:
    """Normalize OCR text so spacing and punctuation do not affect matching."""
    normalized = unicodedata.normalize("NFKC", value or "")
    return "".join(char for char in normalized.lower() if char.isalnum())


def _is_within_one_edit(value: str, expected: str) -> bool:
    """Return True when value can become expected with at most one edit."""
    if value == expected:
        return True
    if abs(len(value) - len(expected)) > 1:
        return False
    if len(value) == len(expected):
        return sum(left != right for left, right in zip(value, expected)) <= 1

    longer, shorter = (value, expected) if len(value) > len(expected) else (expected, value)
    longer_index = 0
    shorter_index = 0
    skipped = False
    while longer_index < len(longer) and shorter_index < len(shorter):
        if longer[longer_index] == shorter[shorter_index]:
            longer_index += 1
            shorter_index += 1
            continue
        if skipped:
            return False
        skipped = True
        longer_index += 1
    return True


def _fuzzy_gemini_notebook_kind(text: str) -> str | None:
    gemini_index = text.find("gemini")
    if gemini_index < 0:
        return None
    notebook_text = text[gemini_index + len("gemini"):]
    if _is_within_one_edit(notebook_text, "notebook"):
        return "gemini_notebook"
    return None


def _partial_gemini_notebook_kind(text: str) -> str | None:
    if text == "gemini" or _is_within_one_edit(text, "notebook"):
        return "gemini_notebook"
    return None


def notebook_watermark_kind(box: dict) -> str | None:
    """Return the known notebook watermark kind represented by an OCR box."""
    if bool(box.get("is_notebooklm_watermark")):
        return "notebooklm"

    marked_kind = normalize_watermark_text(str(box.get("watermark_kind", "")))
    for marker, kind in NOTEBOOK_WATERMARK_TEXT_MARKERS.items():
        if marker == marked_kind:
            return kind
    fuzzy_marked_kind = _fuzzy_gemini_notebook_kind(marked_kind)
    if fuzzy_marked_kind:
        return fuzzy_marked_kind

    text = normalize_watermark_text(str(box.get("text", "")))
    for marker, kind in NOTEBOOK_WATERMARK_TEXT_MARKERS.items():
        if marker in text:
            return kind
    return _fuzzy_gemini_notebook_kind(text)


def bottom_right_notebook_watermark_kind(
    image_size: tuple[int, int],
    box: dict,
) -> str | None:
    """Classify known NotebookLM-family labels in the bottom-right watermark area."""
    img_w, img_h = image_size
    x = int(box.get("x", 0) or 0)
    y = int(box.get("y", 0) or 0)
    width = int(box.get("width", 0) or 0)
    height = int(box.get("height", 0) or 0)
    if width <= 0 or height <= 0:
        return None

    center_x = x + (width / 2.0)
    center_y = y + (height / 2.0)
    kind = notebook_watermark_kind(box)
    if kind is not None:
        if center_x < img_w * 0.62 or center_y < img_h * 0.75:
            return None
        return kind

    text = normalize_watermark_text(str(box.get("text", "")))
    partial_kind = _partial_gemini_notebook_kind(text)
    if partial_kind is None:
        return None
    if center_x < img_w * _PARTIAL_WATERMARK_MIN_CENTER_X:
        return None
    if center_y < img_h * _PARTIAL_WATERMARK_MIN_CENTER_Y:
        return None
    if width > img_w * _PARTIAL_WATERMARK_MAX_WIDTH_RATIO:
        return None
    if height > img_h * _PARTIAL_WATERMARK_MAX_HEIGHT_RATIO:
        return None
    return partial_kind


def is_bottom_right_notebook_watermark(image_size: tuple[int, int], box: dict) -> bool:
    """Return True for a recognized bottom-right notebook watermark box."""
    return bottom_right_notebook_watermark_kind(image_size, box) is not None
