"""
Style inference from image pixels - text color, bold, italic, alignment detection.
"""

import logging

import numpy as np
import cv2


logger = logging.getLogger(__name__)


def _extract_text_color_runs(img_cv, text, polygon, characters, character_regions) -> list[dict]:
    """Sample glyph cores at CTC positions; combine only perceptually close colors.

    Unsupported/missing alignment keeps the existing single-color path. Sampling
    is confined to the detected line, never to the inpainted background.
    """
    if not text or not characters:
        return []
    if any(len(char) != 1 for char in characters) or "".join(characters) != text:
        logger.warning("Skipping text color spans: character alignment does not match OCR text")
        return []
    if len(character_regions) != len(characters):
        logger.warning("Skipping text color spans: character box count mismatch")
        return []
    points = np.asarray(polygon, dtype=np.float32)
    regions = np.asarray(character_regions, dtype=np.float32)
    if points.shape != (4, 2) or regions.shape != (len(characters), 4, 2):
        logger.warning("Skipping text color spans: unsupported character box geometry")
        return []
    if not np.isfinite(points).all() or not np.isfinite(regions).all():
        return []
    width = float(np.linalg.norm(points[1] - points[0]))
    height = float(np.linalg.norm(points[3] - points[0]))
    # Paddle's word-region helper uses the original x axis for horizontal text.
    # Do not assign colors in the wrong reading direction for vertical lines.
    dx = float(points[1, 0] - points[0, 0])
    if width < 10 or height < 5 or dx < width * 0.85 or height > width:
        logger.debug("Skipping text color spans for non-horizontal OCR line")
        return []
    crop_w, crop_h = max(1, round(width)), max(1, round(height))
    target = np.float32([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]])
    transform = cv2.getPerspectiveTransform(points, target)
    crop = cv2.warpPerspective(img_cv, transform, (crop_w, crop_h), borderMode=cv2.BORDER_REPLICATE)
    centers = (regions[:, :, 0].mean(axis=1) - points[0, 0]) / dx * crop_w
    # CTC can place an edge punctuation peak just outside the detection polygon.
    edge_tolerance = max(3, height * 0.5)
    if np.any(np.diff(centers) <= 0) or centers.min() < -edge_tolerance or centers.max() > crop_w + edge_tolerance:
        logger.warning("Skipping text color spans: non-monotonic character positions")
        return []
    boundaries = np.clip(np.rint(np.r_[0, (centers[:-1] + centers[1:]) / 2, crop_w]), 0, crop_w).astype(int)
    border = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
    background = np.median(border, axis=0)
    samples = []
    for index, char in enumerate(characters):
        if char.isspace():
            samples.append(None)
            continue
        patch = crop[:, boundaries[index]:boundaries[index + 1]]
        if patch.size == 0:
            return []
        distances = np.linalg.norm(patch.astype(float) - background, axis=2)
        contrast = np.minimum(distances, 255).astype(np.uint8)
        threshold, mask = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        foreground = (mask > 0) & (distances >= max(20, threshold))
        pixels = patch[foreground]
        if len(pixels) < 2:
            logger.debug("Skipping text color spans: insufficient glyph pixels")
            return []
        strength = distances[foreground]
        core = pixels[strength >= np.percentile(strength, 70)]
        samples.append(np.median(core, axis=0)[::-1].astype(np.uint8))

    palette = []
    memberships = []
    for sample in samples:
        if sample is None:
            memberships.append(None)
            continue
        lab = cv2.cvtColor(sample.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        distances = [np.linalg.norm(lab - np.median(group["labs"], axis=0)) for group in palette]
        best = int(np.argmin(distances)) if distances else -1
        if best < 0 or distances[best] > 22:
            palette.append({"labs": [], "colors": []})
            best = len(palette) - 1
        palette[best]["labs"].append(lab)
        palette[best]["colors"].append(sample)
        memberships.append(best)
    if not palette:
        return []
    colors = ["#" + "".join(f"{value:02x}" for value in np.median(group["colors"], axis=0).astype(int))
              for group in palette]
    first_color = next(index for index in memberships if index is not None)
    runs = []
    previous = first_color
    for char, index in zip(characters, memberships):
        index = previous if index is None else index
        color = colors[index]
        if runs and runs[-1]["font_color"] == color:
            runs[-1]["text"] += char
        else:
            runs.append({"text": char, "font_color": color})
        previous = index
    return runs


def _extract_text_color(img_cv, x, y, w, h) -> str:
    """Extract dominant text color from a text region using OTSU thresholding."""
    roi = img_cv[y:y+h, x:x+w]
    if roi.size == 0:
        return "#000000"
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # mask: 255 = text pixels (dark on light bg is most common)
    # Check if inverted: if more than half is "text", we got it backwards
    if np.count_nonzero(mask) > mask.size * 0.5:
        mask = 255 - mask
    text_pixels = roi[mask == 255]
    if len(text_pixels) < 5:
        return "#000000"
    # BGR -> RGB, take median color
    median = np.median(text_pixels, axis=0).astype(int)
    r, g, b = int(median[2]), int(median[1]), int(median[0])
    return f"#{r:02x}{g:02x}{b:02x}"


def _detect_bold(img_cv, x, y, w, h) -> bool:
    """Detect bold text by measuring ink density (ratio of text pixels to box area)."""
    roi = img_cv[y:y+h, x:x+w]
    if roi.size == 0 or h < 12:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.count_nonzero(binary) > binary.size * 0.5:
        binary = 255 - binary
    text_pixels = np.count_nonzero(binary)
    total_pixels = binary.size
    if total_pixels == 0:
        return False
    ink_density = text_pixels / total_pixels
    # Also check stroke width via distance transform
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    stroke_pixels = dist[binary == 255]
    avg_stroke = float(np.mean(stroke_pixels)) if len(stroke_pixels) > 5 else 0
    # Bold if ink density > 30% OR average stroke > 5.5% of box height
    return ink_density > 0.30 or avg_stroke > h * 0.055


def _detect_italic(poly) -> bool:
    """Detect italic/slanted text from the polygon's skew angle."""
    if poly is None or len(poly) < 4:
        return False
    pts = np.array(poly, dtype=np.float32)
    # Use the left edge: top-left to bottom-left
    # For a 4-point polygon: [TL, TR, BR, BL] (PaddleOCR convention)
    tl, bl = pts[0], pts[3]
    dx = bl[0] - tl[0]
    dy = bl[1] - tl[1]
    if abs(dy) < 5:
        return False
    angle = abs(np.degrees(np.arctan2(dx, dy)))
    # Italic if left edge tilts more than 6 degrees
    return angle > 6.0


def _infer_alignment(boxes: list[dict], img_w: int) -> list[dict]:
    """Infer text alignment by analyzing x-positions of boxes on the same row."""
    if not boxes or img_w <= 0:
        return boxes
    # Group by row (similar y-center, within 30px tolerance)
    rows = []
    used = [False] * len(boxes)
    for i, b in enumerate(boxes):
        if used[i]:
            continue
        row = [b]
        used[i] = True
        cy = b["y"] + b["height"] / 2
        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            cy2 = boxes[j]["y"] + boxes[j]["height"] / 2
            if abs(cy - cy2) < 30:
                row.append(boxes[j])
                used[j] = True
        rows.append(row)

    for row in rows:
        if len(row) == 1:
            b = row[0]
            cx = b["x"] + b["width"] / 2
            left_margin = b["x"]
            right_margin = img_w - (b["x"] + b["width"])
            # If centered within 15% of page width
            if abs(cx - img_w / 2) < img_w * 0.15 and abs(left_margin - right_margin) < img_w * 0.15:
                b["align"] = "center"
            elif right_margin < img_w * 0.1 and left_margin > img_w * 0.3:
                b["align"] = "right"
            # else: keep left (default)
    return boxes
