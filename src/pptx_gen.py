"""
PPTX file generation from processed pages.
"""

import os
import tempfile
import logging
import math
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

logger = logging.getLogger(__name__)

MAX_PPT_DIMENSION_EMU = 51206400  # 56 inches
PPT_JPEG_QUALITY = 85
CLEAN_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "blank_clean.pptx"
CONTENT_TYPES_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
RELATIONSHIPS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
PRINTER_SETTINGS_REL_TYPE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/printerSettings"
)
PRINTER_SETTINGS_PREFIX = "ppt/printerSettings/"
PPTX_REPLACE_ATTEMPTS = 2
PPTX_REPLACE_RETRY_DELAY_SECONDS = 0.2
TEXTBOX_FONT_SIZE_TOLERANCE = 0.15


def Px(pixels):
    """Pixel to EMU conversion (96 DPI)."""
    return Emu(int(pixels) * 9525)


def _fit_slide_dimensions_px(img_w: int, img_h: int) -> tuple[Emu, Emu]:
    """Scale slide dimensions down to stay within PowerPoint's 56-inch limit."""
    width_emu = int(img_w * 9525)
    height_emu = int(img_h * 9525)
    return _fit_slide_dimensions_emu(width_emu, height_emu, source_desc=f"{img_w}x{img_h} px")


def _fit_slide_dimensions_pt(width_pt: float, height_pt: float) -> tuple[Emu, Emu]:
    """Scale point-based slide dimensions down to stay within PowerPoint's 56-inch limit."""
    width_emu = int(Pt(width_pt))
    height_emu = int(Pt(height_pt))
    return _fit_slide_dimensions_emu(width_emu, height_emu, source_desc=f"{width_pt:.2f}x{height_pt:.2f} pt")


def _fit_slide_dimensions_emu(width_emu: int, height_emu: int, *, source_desc: str) -> tuple[Emu, Emu]:
    """Scale slide dimensions down to stay within PowerPoint's 56-inch limit."""
    max_dim = max(width_emu, height_emu)

    if max_dim <= MAX_PPT_DIMENSION_EMU:
        return Emu(width_emu), Emu(height_emu)

    scale = MAX_PPT_DIMENSION_EMU / max_dim
    fitted_w = max(1, int(width_emu * scale))
    fitted_h = max(1, int(height_emu * scale))
    logger.warning(
        "Slide size %s exceeds PowerPoint limit; scaling by %.4f",
        source_desc,
        scale,
    )
    return Emu(fitted_w), Emu(fitted_h)


def _resolve_slide_dimensions(page: dict, img_w: int, img_h: int) -> tuple[Emu, Emu]:
    """Prefer original page size when available; fall back to 96-DPI pixel sizing."""
    page_size_pt = page.get("source_page_size_pt")
    if page_size_pt:
        return _fit_slide_dimensions_pt(page_size_pt["width"], page_size_pt["height"])
    return _fit_slide_dimensions_px(img_w, img_h)


def _save_background_image_for_ppt(
    bg_img: Image.Image,
    *,
    image_format: str = "jpeg",
    temp_dir: str | None = None,
) -> Path:
    """Save slide background using the requested format for PPT embedding."""
    normalized_format = "png" if str(image_format).lower() == "png" else "jpeg"
    if normalized_format == "jpeg" and bg_img.mode != "RGB":
        bg_img = bg_img.convert("RGB")

    with tempfile.NamedTemporaryFile(
        suffix=".png" if normalized_format == "png" else ".jpg",
        delete=False,
        dir=temp_dir,
    ) as f:
        temp_path = f.name

    save_kwargs = {}
    if normalized_format == "png":
        save_kwargs["format"] = "PNG"
    else:
        save_kwargs.update(
            {
                "format": "JPEG",
                "quality": PPT_JPEG_QUALITY,
                "optimize": True,
            }
        )
    bg_img.save(temp_path, **save_kwargs)
    return Path(temp_path)


def _xml_bytes(root: ET.Element, default_namespace: str) -> bytes:
    ET.register_namespace("", default_namespace)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _create_presentation(*, use_clean_template: bool = False):
    if use_clean_template:
        if CLEAN_TEMPLATE_PATH.exists():
            return Presentation(str(CLEAN_TEMPLATE_PATH)), True
        logger.warning("Clean PPTX template not found; using default template: %s", CLEAN_TEMPLATE_PATH)
    return Presentation(), False


def _replace_pptx_with_retries(temp_path: Path, path: Path) -> bool:
    last_error: PermissionError | None = None
    for attempt in range(1, PPTX_REPLACE_ATTEMPTS + 1):
        try:
            os.replace(temp_path, path)
            return True
        except PermissionError as exc:
            last_error = exc
            if attempt >= PPTX_REPLACE_ATTEMPTS:
                break
            time.sleep(PPTX_REPLACE_RETRY_DELAY_SECONDS * attempt)

    logger.warning(
        "Could not replace sanitized PPTX after %s attempts; keeping original output: %s (%s)",
        PPTX_REPLACE_ATTEMPTS,
        path,
        last_error,
    )
    return False


def _remove_template_printer_settings(pptx_path: str) -> bool:
    """Remove python-pptx's template printer settings part for better Office compatibility."""
    path = Path(pptx_path)
    rels_name = "ppt/_rels/presentation.xml.rels"
    content_types_name = "[Content_Types].xml"
    temp_path: Path | None = None

    try:
        with zipfile.ZipFile(path, "r") as source:
            names = source.namelist()
            has_printer_settings = any(name.startswith(PRINTER_SETTINGS_PREFIX) for name in names)
            if not has_printer_settings:
                return True

            replacements: dict[str, bytes] = {}

            rels_root = ET.fromstring(source.read(rels_name))
            for rel in list(rels_root):
                if rel.attrib.get("Type") == PRINTER_SETTINGS_REL_TYPE:
                    rels_root.remove(rel)
            replacements[rels_name] = _xml_bytes(rels_root, RELATIONSHIPS_NS)

            remaining_bin_parts = [
                name
                for name in names
                if name.lower().endswith(".bin") and not name.startswith(PRINTER_SETTINGS_PREFIX)
            ]
            if not remaining_bin_parts:
                content_types_root = ET.fromstring(source.read(content_types_name))
                for child in list(content_types_root):
                    if child.tag == f"{{{CONTENT_TYPES_NS}}}Default" and child.attrib.get("Extension") == "bin":
                        content_types_root.remove(child)
                replacements[content_types_name] = _xml_bytes(content_types_root, CONTENT_TYPES_NS)

            with tempfile.NamedTemporaryFile(
                suffix=".pptx",
                delete=False,
                dir=path.parent,
            ) as temp_file:
                temp_path = Path(temp_file.name)

            with zipfile.ZipFile(temp_path, "w") as target:
                for info in source.infolist():
                    if info.filename.startswith(PRINTER_SETTINGS_PREFIX):
                        continue
                    data = replacements.get(info.filename)
                    if data is None:
                        data = source.read(info.filename)
                    target.writestr(info, data)

        if temp_path is not None:
            replaced = _replace_pptx_with_retries(temp_path, path)
            if not replaced:
                try:
                    temp_path.unlink()
                except OSError:
                    pass
                return False
        return True
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise


def _apply_paragraph_format(paragraph, align: str):
    paragraph.alignment = {
        "left": PP_ALIGN.LEFT,
        "center": PP_ALIGN.CENTER,
        "right": PP_ALIGN.RIGHT,
    }.get(align, PP_ALIGN.LEFT)
    paragraph.line_spacing = 1.0
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)


def _set_run_font(run, font_name: str):
    run.font.name = font_name
    r_pr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        child = r_pr.find(qn(tag))
        if child is None:
            child = OxmlElement(tag)
            r_pr.append(child)
        child.set("typeface", font_name)


def _add_text_run(paragraph, text: str, box: dict, scale_y: float, default_font_name: str = "微软雅黑"):
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(box.get("font_size", 16) * scale_y)
    _set_run_font(run, box.get("matched_export_font") or default_font_name or box.get("font_name") or "微软雅黑")
    run.font.bold = box.get("bold", False)
    run.font.italic = box.get("italic", False)

    color_hex = box.get("font_color", "#000000").lstrip("#")
    if len(color_hex) == 6:
        run.font.color.rgb = RGBColor(
            int(color_hex[0:2], 16),
            int(color_hex[2:4], 16),
            int(color_hex[4:6], 16),
        )
    return run


def _rich_text_lines(box: dict) -> list[list[dict]]:
    rich_lines = box.get("rich_text_lines")
    if not isinstance(rich_lines, list):
        return []

    normalized: list[list[dict]] = []
    for line in rich_lines:
        if not isinstance(line, list):
            continue
        runs = [run for run in line if isinstance(run, dict) and str(run.get("text") or "")]
        if runs:
            normalized.append(runs)
    return normalized


def normalize_textbox_font_sizes(box: dict) -> dict:
    """Smooth sizes within 15% of the smallest visible size; preserve other styles."""
    rich_lines = _rich_text_lines(box)
    weighted_sizes = []
    for line in rich_lines:
        for run in line:
            weight = sum(not char.isspace() for char in str(run["text"]))
            if weight:
                size = float(run.get("font_size", box.get("font_size", 16)))
                if not math.isfinite(size) or size <= 0:
                    return box
                weighted_sizes.append((size, weight))
    if not weighted_sizes:
        return box

    smallest = min(size for size, _ in weighted_sizes)
    largest = max(size for size, _ in weighted_sizes)
    if smallest == largest:
        return box
    limit = smallest * (1 + TEXTBOX_FONT_SIZE_TOLERANCE)
    # Include exactly 15% even after floating-point page scaling.
    if largest > limit and not math.isclose(largest, limit, rel_tol=1e-12):
        return box

    total_weight = sum(weight for _, weight in weighted_sizes)
    font_size = sum(size * weight for size, weight in weighted_sizes) / total_weight
    return {
        **box,
        "font_size": font_size,
        "rich_text_lines": [
            [{**run, "font_size": font_size} for run in line]
            for line in rich_lines
        ],
    }


def _add_rich_text_lines(text_frame, box: dict, scale_y: float, default_font_name: str = "微软雅黑"):
    for line_index, runs in enumerate(_rich_text_lines(box)):
        paragraph = text_frame.paragraphs[0] if line_index == 0 else text_frame.add_paragraph()
        align = runs[0].get("align", box.get("align", "left"))
        _apply_paragraph_format(paragraph, align)
        for run_style in runs:
            _add_text_run(paragraph, str(run_style.get("text", "")), {**box, **run_style}, scale_y, default_font_name)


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


def group_editable_artwork(slide, textbox, image_path, text):
    picture = slide.shapes.add_picture(
        str(image_path), textbox.left, textbox.top, textbox.width, textbox.height,
    )
    title = str(text)[:45]
    picture.name = "艺术字原貌 " + title
    textbox.name = "可编辑文字 " + title
    textbox._element.nvSpPr.cNvPr.set("hidden", "1")
    slide.shapes.add_group_shape([picture, textbox]).name = "艺术字 " + title


def _generate_pptx_once(
    pages: list[dict],
    output_path: str,
    *,
    background_image_format: str,
    default_font_name: str,
    use_clean_template: bool = False,
) -> bool:
    prs, used_clean_template = _create_presentation(use_clean_template=use_clean_template)
    temp_paths = []

    try:
        for idx, page in enumerate(pages):
            bg_img = page["image"]
            img_w, img_h = bg_img.size

            if idx == 0:
                prs.slide_width, prs.slide_height = _resolve_slide_dimensions(page, img_w, img_h)

            slide = prs.slides.add_slide(prs.slide_layouts[6])
            slide_w_px = prs.slide_width / 9525
            slide_h_px = prs.slide_height / 9525
            scale_x = slide_w_px / img_w if img_w else 1.0
            scale_y = slide_h_px / img_h if img_h else 1.0

            temp_path = _save_background_image_for_ppt(
                bg_img,
                image_format=background_image_format,
            )
            temp_paths.append(temp_path)

            slide.shapes.add_picture(
                str(temp_path), 0, 0,
                width=prs.slide_width, height=prs.slide_height,
            )

            for box in page.get("text_boxes", []):
                if not box.get("text") and not _rich_text_lines(box):
                    continue
                box = normalize_textbox_font_sizes(box)

                textbox = slide.shapes.add_textbox(
                    Px(box["x"] * scale_x), Px(box["y"] * scale_y),
                    Px(box["width"] * scale_x), Px(box["height"] * scale_y),
                )
                rotation = _box_rotation_degrees(box)
                if abs(rotation) > 0.001:
                    textbox.rotation = rotation
                tf = textbox.text_frame
                tf.word_wrap = bool(box.get("word_wrap", False))
                tf.margin_left = Px(2)
                tf.margin_right = Px(2)
                tf.margin_top = Px(1)
                tf.margin_bottom = Px(1)
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE

                if _rich_text_lines(box):
                    _add_rich_text_lines(tf, box, scale_y, default_font_name)
                else:
                    align = box.get("align", "left")
                    for line_index, line in enumerate(str(box["text"]).split("\n")):
                        p = tf.paragraphs[0] if line_index == 0 else tf.add_paragraph()
                        _apply_paragraph_format(p, align)
                        _add_text_run(p, line, box, scale_y, default_font_name)
                if box.get("artwork_png"):
                    group_editable_artwork(slide, textbox, box["artwork_png"], box["text"])
        prs.save(output_path)
        if used_clean_template:
            return True
        return _remove_template_printer_settings(output_path)

    finally:
        for p in temp_paths:
            try:
                os.remove(p)
            except Exception:
                pass


def generate_pptx(
    pages: list[dict],
    output_path: str,
    *,
    background_image_format: str = "jpeg",
    default_font_name: str = "微软雅黑",
):
    """
    Generate a multi-page PPTX.

    pages: list of {
        "image": PIL.Image,
        "text_boxes": [{"x","y","width","height","text","font_size",...}],
        "source_page_size_pt": {"width": float, "height": float},  # optional
    }
    """
    sanitized = _generate_pptx_once(
        pages,
        output_path,
        background_image_format=background_image_format,
        default_font_name=default_font_name,
    )
    if not sanitized and CLEAN_TEMPLATE_PATH.exists():
        logger.warning(
            "Regenerating PPTX from clean template after printer settings cleanup failed: %s",
            output_path,
        )
        try:
            _generate_pptx_once(
                pages,
                output_path,
                background_image_format=background_image_format,
                default_font_name=default_font_name,
                use_clean_template=True,
            )
        except Exception:
            logger.exception("Clean-template PPTX regeneration failed; keeping original output: %s", output_path)
    logger.info(f"PPTX saved: {output_path} ({len(pages)} pages)")
