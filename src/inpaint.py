"""
Inpaint mask creation and IOPaint API integration.
"""

import base64
import cv2
import logging
import math
import os
import subprocess
import sys
import threading
import time
import unicodedata
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

from watermarks import is_bottom_right_notebook_watermark

logger = logging.getLogger(__name__)

SESSION = requests.Session()
SESSION.trust_env = False

PUNCTUATION_EXTRA_PADDING_CHARS = {
    ",", ".", "!", "?", ":", ";", "'", "\"", "`",
    "\uff0c", "\u3002", "\uff01", "\uff1f", "\uff1a", "\uff1b", "\u3001",
    "\u201c", "\u201d", "\u2018", "\u2019",
    "\uff08", "\uff09", "(", ")", "[", "]", "{", "}",
    "\u3010", "\u3011", "\u300a", "\u300b", "<", ">",
    "\u2026", "\u00b7", "-", "\u2014",
}
OPEN_EDGE_PADDING_CHARS = {
    "\"", "'", "\u201c", "\u2018", "(", "\uff08", "[", "{", "\u3010", "\u300a", "<",
}
CLOSE_EDGE_PADDING_CHARS = {
    "\"", "'", "\u201d", "\u2019", ")", "\uff09", "]", "}", "\u3011", "\u300b", ">",
}

# IOPaint API endpoint (local service)
IOPAINT_API_URL = os.getenv("IOPAINT_API_URL", "http://127.0.0.1:8080/api/v1/inpaint")
IOPAINT_AUTO_START = os.getenv("IOPAINT_AUTO_START", "true").lower() in {"1", "true", "yes", "on"}
IOPAINT_PYTHON = os.getenv("IOPAINT_PYTHON", "").strip()
IOPAINT_DEVICE = os.getenv("IOPAINT_DEVICE", "cuda")
IOPAINT_START_TIMEOUT_SECONDS = max(1, int(os.getenv("IOPAINT_START_TIMEOUT_SECONDS", "120")))
IOPAINT_START_POLL_SECONDS = max(1, int(os.getenv("IOPAINT_START_POLL_SECONDS", "2")))

_iopaint_process = None
_iopaint_lock = threading.RLock()


def _iopaint_healthcheck_url() -> str:
    explicit = os.getenv("IOPAINT_HEALTHCHECK_URL", "").strip()
    if explicit:
        return explicit

    parsed = urlsplit(IOPAINT_API_URL)
    return urlunsplit((parsed.scheme, parsed.netloc, "/", "", ""))


def _is_local_iopaint_url() -> bool:
    hostname = (urlsplit(IOPAINT_API_URL).hostname or "").lower()
    return hostname in {"127.0.0.1", "localhost"}


def _is_iopaint_service_ready(timeout: int = 2) -> bool:
    try:
        resp = SESSION.get(_iopaint_healthcheck_url(), timeout=timeout)
    except requests.RequestException:
        return False
    return 200 <= resp.status_code < 500


def _spawn_iopaint_process():
    parsed = urlsplit(IOPAINT_API_URL)
    if not _is_local_iopaint_url():
        logger.info("Skipping managed IOPaint start because URL is not local: %s", IOPAINT_API_URL)
        return None

    python_bin = IOPAINT_PYTHON or sys.executable
    if not python_bin:
        logger.error("IOPaint auto-start requested but no Python executable is configured")
        return None

    command = [
        python_bin,
        "-m",
        "iopaint",
        "start",
        "--host",
        parsed.hostname or "127.0.0.1",
        "--port",
        str(parsed.port or 8080),
        "--device",
        IOPAINT_DEVICE,
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    logger.info("Starting managed IOPaint service on demand: %s", " ".join(command))
    try:
        return subprocess.Popen(
            command,
            cwd=os.path.dirname(__file__),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except Exception as exc:
        logger.error("Failed to start managed IOPaint service: %s", exc)
        return None


def ensure_iopaint_service() -> bool:
    global _iopaint_process

    if _is_iopaint_service_ready():
        return True

    if not IOPAINT_AUTO_START:
        logger.error("IOPaint service is unavailable and auto-start is disabled")
        return False

    with _iopaint_lock:
        if _is_iopaint_service_ready():
            return True

        if _iopaint_process is None or _iopaint_process.poll() is not None:
            _iopaint_process = _spawn_iopaint_process()
            if _iopaint_process is None:
                return False

        deadline = time.time() + IOPAINT_START_TIMEOUT_SECONDS
        while time.time() < deadline:
            if _is_iopaint_service_ready():
                logger.info("Managed IOPaint service is ready")
                return True
            if _iopaint_process.poll() is not None:
                logger.error("Managed IOPaint service exited before becoming ready")
                _iopaint_process = None
                return False
            time.sleep(IOPAINT_START_POLL_SECONDS)

        logger.error("Managed IOPaint service did not become ready within %ss", IOPAINT_START_TIMEOUT_SECONDS)
        release_iopaint_service()
        return False


def release_iopaint_service() -> bool:
    global _iopaint_process

    with _iopaint_lock:
        process = _iopaint_process
        _iopaint_process = None

    if process is None:
        return False

    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        logger.info("Released managed IOPaint service")
    except Exception as exc:
        logger.warning("Failed to stop managed IOPaint service cleanly: %s", exc)
    return True


def _compact_text(value: str) -> str:
    """Collapse whitespace while preserving punctuation for edge checks."""
    value = unicodedata.normalize("NFKC", value or "")
    return "".join(ch for ch in value if not ch.isspace())


def _is_punctuation_like_text(value: str) -> bool:
    """Return True for short OCR snippets that are entirely punctuation."""
    compact = _compact_text(value)
    if not compact or len(compact) > 3:
        return False

    for ch in compact:
        category = unicodedata.category(ch)
        if not (category.startswith("P") or ch in PUNCTUATION_EXTRA_PADDING_CHARS):
            return False
    return True


def _quote_edge_padding(box: dict) -> tuple[int, int]:
    """Return extra left/right padding for text that starts or ends with quotes."""
    compact = _compact_text(box.get("text", ""))
    if not compact:
        return 0, 0

    height = max(1, int(box.get("height", 0)))
    edge_padding = max(12, int(round(height * 0.28)))
    extra_left = edge_padding if compact[0] in OPEN_EDGE_PADDING_CHARS else 0
    extra_right = edge_padding if compact[-1] in CLOSE_EDGE_PADDING_CHARS else 0
    return extra_left, extra_right


def _mask_padding_for_box(box: dict, base_padding: int) -> tuple[int, int, int, int]:
    """Expand punctuation-sensitive boxes enough to avoid quote-edge leftovers."""
    left = right = top = bottom = base_padding

    if _is_punctuation_like_text(box.get("text", "")):
        width = max(1, int(box.get("width", 0)))
        height = max(1, int(box.get("height", 0)))
        extra = max(6, int(round(max(width, height) * 0.35)))
        return left + extra, right + extra, top + extra, bottom + extra

    extra_left, extra_right = _quote_edge_padding(box)
    return left + extra_left, right + extra_right, top, bottom


def _font_luma(box: dict) -> float | None:
    """Return approximate OCR font luminance."""
    color = box.get("font_color")
    if isinstance(color, str):
        color = color.strip()
        if color.startswith("#") and len(color) == 7:
            try:
                r = int(color[1:3], 16)
                g = int(color[3:5], 16)
                b = int(color[5:7], 16)
            except ValueError:
                return None
            return (0.299 * r) + (0.587 * g) + (0.114 * b)
        return None
    if not isinstance(color, (tuple, list)) or len(color) < 3:
        return None
    r, g, b = [int(v) for v in color[:3]]
    return (0.299 * r) + (0.587 * g) + (0.114 * b)


def _is_light_text_box(box: dict) -> bool:
    """Return True when OCR style hints say the text is bright."""
    luma = _font_luma(box)
    return luma is not None and luma >= 170


def _is_punctuation_sensitive_box(box: dict) -> bool:
    """Return True when a box needs punctuation-safe masking/inpaint behavior."""
    return bool(
        box.get("mask_only")
        or _is_punctuation_like_text(box.get("text", ""))
        or any(_quote_edge_padding(box))
        or _is_light_text_box(box)
    )


def _box_rotation_degrees(box: dict) -> float:
    try:
        rotation = float(box.get("rotation", 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(rotation):
        return 0.0
    rotation = rotation % 360.0
    if rotation > 180.0:
        rotation -= 360.0
    return rotation


def _rotated_box_points(box: dict, padding: int = 0) -> list[tuple[float, float]]:
    x = float(box["x"])
    y = float(box["y"])
    w = max(1.0, float(box["width"]))
    h = max(1.0, float(box["height"]))
    center_x = x + (w / 2.0)
    center_y = y + (h / 2.0)
    half_w = (w / 2.0) + padding
    half_h = (h / 2.0) + padding
    angle = math.radians(_box_rotation_degrees(box))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    points: list[tuple[float, float]] = []
    for dx, dy in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)):
        points.append(
            (
                center_x + (dx * cos_a) - (dy * sin_a),
                center_y + (dx * sin_a) + (dy * cos_a),
            )
        )
    return points


def _add_edge_components_from_binary(
    draw: ImageDraw.ImageDraw,
    mask_size: tuple[int, int],
    binary: np.ndarray,
    roi_x1: int,
    roi_y1: int,
    base_rect: tuple[int, int, int, int],
    box_h: int,
    box_w: int,
    edge_scan: int,
    *,
    light_mode: bool = False,
) -> None:
    """Merge small near-edge connected components from a binary ROI into the mask."""
    x1, y1, x2, y2 = base_rect
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    for label in range(1, count):
        comp_x = int(stats[label, cv2.CC_STAT_LEFT]) + roi_x1
        comp_y = int(stats[label, cv2.CC_STAT_TOP]) + roi_y1
        comp_w = int(stats[label, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp_area = int(stats[label, cv2.CC_STAT_AREA])
        comp_x2 = comp_x + comp_w
        comp_y2 = comp_y + comp_h

        max_area = max(320, int(box_h * box_h * (0.55 if light_mode else 0.35)))
        max_w = max(42 if not light_mode else 100, int(box_w * (0.2 if not light_mode else 0.32)))
        max_h = max(56 if not light_mode else 110, int(box_h * (0.95 if not light_mode else 1.25)))
        if comp_area < 8 or comp_area > max_area:
            continue
        if comp_w > max_w or comp_h > max_h:
            continue

        overlap_h = max(0, min(comp_y2, y2) - max(comp_y, y1))
        if overlap_h < max(4, int(comp_h * 0.35)):
            continue

        near_left = comp_x2 >= x1 - edge_scan and comp_x < x1 and comp_x2 <= x2
        near_right = comp_x <= x2 + edge_scan and comp_x2 > x2 and comp_x >= x1
        if not (near_left or near_right):
            continue

        pad = max(2, int(round(min(comp_w, comp_h) * 0.5)))
        draw.rectangle(
            [
                max(0, comp_x - pad),
                max(0, comp_y - pad),
                min(mask_size[0], comp_x2 + pad),
                min(mask_size[1], comp_y2 + pad),
            ],
            fill=255,
        )


def _add_edge_component_padding(
    mask: Image.Image,
    source_image: Image.Image | None,
    box: dict,
    base_rect: tuple[int, int, int, int],
) -> None:
    """Add tiny dark components immediately outside a text box edge into the mask."""
    if source_image is None:
        return

    x1, y1, x2, y2 = base_rect
    box_h = max(1, int(box.get("height", 0)))
    box_w = max(1, int(box.get("width", 0)))
    edge_scan = max(14, int(round(box_h * 0.38)))
    vertical_scan = max(6, int(round(box_h * 0.18)))

    roi_x1 = max(0, x1 - edge_scan)
    roi_y1 = max(0, y1 - vertical_scan)
    roi_x2 = min(source_image.size[0], x2 + edge_scan)
    roi_y2 = min(source_image.size[1], y2 + vertical_scan)
    if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
        return

    roi = np.array(source_image.crop((roi_x1, roi_y1, roi_x2, roi_y2)).convert("L"))
    if roi.size == 0:
        return

    draw = ImageDraw.Draw(mask)
    dark_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    _add_edge_components_from_binary(
        draw,
        mask.size,
        dark_binary,
        roi_x1,
        roi_y1,
        base_rect,
        box_h,
        box_w,
        edge_scan,
    )
    if _is_light_text_box(box):
        light_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        _add_edge_components_from_binary(
            draw,
            mask.size,
            light_binary,
            roi_x1,
            roi_y1,
            base_rect,
            box_h,
            box_w,
            edge_scan,
            light_mode=True,
        )


def _add_numeric_marker_padding(
    mask: Image.Image,
    source_image: Image.Image | None,
    box: dict,
) -> None:
    """Add small colored marker dots that sit just right of numeric list labels."""
    if source_image is None:
        return

    compact = _compact_text(box.get("text", ""))
    if not compact.isdigit() or len(compact) > 2:
        return

    box_h = max(1, int(box.get("height", 0)))
    box_w = max(1, int(box.get("width", 0)))
    if box_w > max(160, int(box_h * 1.25)):
        return

    x = int(box["x"])
    y = int(box["y"])
    x1 = min(mask.size[0], x + box_w - max(6, int(box_w * 0.08)))
    x2 = min(mask.size[0], x + box_w + max(120, int(box_h * 1.1)))
    y1 = max(0, y - max(16, int(box_h * 0.18)))
    y2 = min(mask.size[1], y + box_h + max(16, int(box_h * 0.18)))
    if x2 <= x1 or y2 <= y1:
        return

    roi = np.array(source_image.crop((x1, y1, x2, y2)).convert("RGB"))
    if roi.size == 0:
        return

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask_red_low = cv2.inRange(hsv, (0, 70, 80), (20, 255, 255))
    mask_red_high = cv2.inRange(hsv, (160, 70, 80), (179, 255, 255))
    binary = cv2.bitwise_or(mask_red_low, mask_red_high)

    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    draw = ImageDraw.Draw(mask)
    for label in range(1, count):
        comp_x = int(stats[label, cv2.CC_STAT_LEFT]) + x1
        comp_y = int(stats[label, cv2.CC_STAT_TOP]) + y1
        comp_w = int(stats[label, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp_area = int(stats[label, cv2.CC_STAT_AREA])
        comp_x2 = comp_x + comp_w
        comp_y2 = comp_y + comp_h

        if comp_area < 20 or comp_area > 1600:
            continue
        if comp_w > max(48, int(box_h * 0.45)) or comp_h > max(48, int(box_h * 0.45)):
            continue

        center_y = comp_y + comp_h / 2.0
        box_center_y = y + box_h / 2.0
        if abs(center_y - box_center_y) > max(52, box_h * 0.35):
            continue
        if comp_x < x + box_w - max(10, int(box_w * 0.12)):
            continue

        pad = max(3, int(round(min(comp_w, comp_h) * 0.28)))
        draw.ellipse(
            [
                max(0, comp_x - pad),
                max(0, comp_y - pad),
                min(mask.size[0], comp_x2 + pad),
                min(mask.size[1], comp_y2 + pad),
            ],
            fill=255,
        )


def _apply_punctuation_recalls(
    mask: Image.Image,
    source_image: Image.Image | None,
    box: dict,
    base_rect: tuple[int, int, int, int],
) -> None:
    """Apply all punctuation-oriented recall rules around one OCR box."""
    _add_edge_component_padding(mask, source_image, box, base_rect)
    _add_numeric_marker_padding(mask, source_image, box)


def choose_inpaint_max_size(boxes: list[dict], default_max_size: int = 800) -> int:
    """Keep inpaint resolution fixed so punctuation tweaks do not slow the whole page."""
    return default_max_size


def choose_inpaint_blur_radius(boxes: list[dict], default_radius: int = 3) -> int:
    """Avoid blur reintroducing quote-edge artifacts on punctuation-sensitive pages."""
    if any(_is_punctuation_sensitive_box(box) for box in boxes):
        return 0
    return default_radius


def is_bottom_right_notebooklm_watermark(image_size: tuple[int, int], box: dict) -> bool:
    """Backward-compatible predicate for NotebookLM and Gemini Notebook watermarks."""
    return is_bottom_right_notebook_watermark(image_size, box)


def _maybe_expand_notebooklm_watermark(
    draw: ImageDraw.ImageDraw,
    image_size: tuple[int, int],
    box: dict,
    base_padding: int,
) -> bool:
    """Expand the mask to cover the notebook watermark icon left of the text."""
    if not is_bottom_right_notebooklm_watermark(image_size, box):
        return False

    img_w, img_h = image_size
    x = int(box["x"])
    y = int(box["y"])
    w = int(box["width"])
    h = int(box["height"])
    extra_left = max(int(w * 0.68), int(h * 5.5), 24)
    extra_right = max(int(h * 0.5), 8)
    extra_vertical = max(int(h * 2.5), 24)

    x1 = max(0, x - base_padding - extra_left)
    y1 = max(0, y - base_padding - extra_vertical)
    x2 = min(img_w, x + w + base_padding + extra_right)
    y2 = min(img_h, y + h + base_padding + extra_vertical)
    edge_snap_distance = max(int(h * 1.0), 12)
    if img_w - x2 <= edge_snap_distance:
        x2 = img_w
    if img_h - y2 <= edge_snap_distance:
        y2 = img_h
    draw.rectangle([x1, y1, x2, y2], fill=255)
    logger.info(
        "Expanded notebook watermark mask from (%s,%s,%s,%s) to (%s,%s,%s,%s)",
        x,
        y,
        w,
        h,
        x1,
        y1,
        x2 - x1,
        y2 - y1,
    )
    return True


def create_mask_from_boxes(
    image_size: tuple,
    boxes: list[dict],
    padding: int = 5,
    source_image: Image.Image | None = None,
    *,
    strict: bool = False,
    clip_boxes: list[dict] | None = None,
) -> Image.Image:
    """Create an inpaint mask from detected text boxes."""
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    img_w, img_h = image_size

    for index, box in enumerate(boxes):
        if strict:
            left_pad = right_pad = top_pad = bottom_pad = padding
        else:
            left_pad, right_pad, top_pad, bottom_pad = _mask_padding_for_box(box, padding)

        if abs(_box_rotation_degrees(box)) > 0.001:
            polygon_padding = max(left_pad, right_pad, top_pad, bottom_pad)
            points = [
                (max(0, min(img_w, x)), max(0, min(img_h, y)))
                for x, y in _rotated_box_points(box, polygon_padding)
            ]
            draw.polygon(points, fill=255)
            continue

        x1 = max(0, box["x"] - left_pad)
        y1 = max(0, box["y"] - top_pad)
        x2 = min(img_w, box["x"] + box["width"] + right_pad)
        y2 = min(img_h, box["y"] + box["height"] + bottom_pad)
        if clip_boxes and index < len(clip_boxes):
            clip_box = clip_boxes[index]
            clip_x1 = max(0, int(clip_box["x"]))
            clip_y1 = max(0, int(clip_box["y"]))
            clip_x2 = min(img_w, int(clip_box["x"] + clip_box["width"]))
            clip_y2 = min(img_h, int(clip_box["y"] + clip_box["height"]))
            x1 = max(x1, clip_x1)
            y1 = max(y1, clip_y1)
            x2 = min(x2, clip_x2)
            y2 = min(y2, clip_y2)
        if x2 <= x1 or y2 <= y1:
            continue
        draw.rectangle([x1, y1, x2, y2], fill=255)
        if strict:
            _maybe_expand_notebooklm_watermark(
                draw,
                image_size,
                box,
                max(left_pad, right_pad, top_pad, bottom_pad),
            )
            continue
        _apply_punctuation_recalls(mask, source_image, box, (x1, y1, x2, y2))
        _maybe_expand_notebooklm_watermark(
            draw,
            image_size,
            box,
            max(left_pad, right_pad, top_pad, bottom_pad),
        )

    return mask


def filter_text_boxes_for_output(
    image_size: tuple[int, int],
    boxes: list[dict],
    *,
    remove_notebooklm_watermark: bool,
) -> list[dict]:
    """Filter OCR text boxes before PPTX generation."""
    visible_boxes = [box for box in boxes if not box.get("mask_only")]
    if not remove_notebooklm_watermark:
        return visible_boxes

    return [
        box
        for box in visible_boxes
        if not is_bottom_right_notebooklm_watermark(image_size, box)
    ]


def filter_text_boxes_for_review(boxes: list[dict]) -> list[dict]:
    """Keep visible OCR boxes for manual review, including notebook watermark text."""
    return [box for box in boxes if not box.get("mask_only")]


def call_inpaint_api(
    image: Image.Image,
    mask: Image.Image,
    crop_padding: int = 128,
    max_size: int = 800,
    blur_radius: int = 3,
) -> Image.Image:
    """Call IOPaint API to remove text from image.

    Limits crop to max_size pixels on the long side to keep inference fast
    and VRAM usage low. Processes the result at reduced resolution, then
    pastes back at original resolution.
    """
    mask_np = np.array(mask)
    rows = np.any(mask_np, axis=1)
    cols = np.any(mask_np, axis=0)

    if not rows.any() or not cols.any():
        return image.copy()

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    width, height = image.size
    x1 = max(0, x_min - crop_padding)
    y1 = max(0, y_min - crop_padding)
    x2 = min(width, x_max + crop_padding)
    y2 = min(height, y_max + crop_padding)

    crop_img = image.crop((x1, y1, x2, y2))
    crop_mask = mask.crop((x1, y1, x2, y2))

    cw, ch = crop_img.size
    scale = 1.0
    if max(cw, ch) > max_size:
        scale = max_size / max(cw, ch)
        new_w, new_h = int(cw * scale), int(ch * scale)
        crop_img_small = crop_img.resize((new_w, new_h), Image.LANCZOS)
        crop_mask_small = crop_mask.resize((new_w, new_h), Image.NEAREST)
    else:
        crop_img_small = crop_img
        crop_mask_small = crop_mask

    def to_b64(img):
        buf = BytesIO()
        img.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()

    payload = {
        "image": to_b64(crop_img_small),
        "mask": to_b64(crop_mask_small),
    }

    if not ensure_iopaint_service():
        raise RuntimeError("IOPaint service is unavailable")

    for attempt in range(3):
        try:
            resp = SESSION.post(IOPAINT_API_URL, json=payload, timeout=120)
            break
        except (requests.ConnectionError, requests.Timeout) as exc:
            logger.warning("IOPaint API attempt %s/3 failed: %s", attempt + 1, exc)
            if attempt == 2:
                raise RuntimeError(f"IOPaint API unreachable after 3 attempts: {exc}") from exc
            time.sleep(2)
    if resp.status_code != 200:
        raise RuntimeError(f"IOPaint HTTP {resp.status_code}: {resp.text[:200]}")

    with Image.open(BytesIO(resp.content)) as res_small:
        if scale < 1.0:
            res_crop = res_small.resize((cw, ch), Image.LANCZOS)
        else:
            res_crop = res_small.copy()

    final = image.copy()
    if blur_radius > 0:
        blur_mask = crop_mask.filter(ImageFilter.GaussianBlur(blur_radius))
    else:
        blur_mask = crop_mask
    orig_crop = final.crop((x1, y1, x2, y2))
    blended = Image.composite(res_crop, orig_crop, blur_mask)
    final.paste(blended, (x1, y1))
    return final
