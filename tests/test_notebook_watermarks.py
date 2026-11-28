from pathlib import Path
from io import BytesIO
import sys
import zipfile

import fitz
from PIL import Image, ImageDraw
from pptx import Presentation


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import inpaint
import processor
from pptx_gen import generate_pptx
from watermarks import bottom_right_notebook_watermark_kind


SAMPLE_IMAGE_SIZE = (1280, 714)
SAMPLE_GEMINI_BOX = {
    "x": 1181,
    "y": 694,
    "width": 89,
    "height": 12,
    "text": "Gemini Notebook",
}

SPLIT_GEMINI_BOXES = [
    {
        "x": 1128,
        "y": 690,
        "width": 48,
        "height": 12,
        "text": "Gemini",
    },
    {
        "x": 1172,
        "y": 690,
        "width": 88,
        "height": 12,
        "text": "Natebook",
    },
]


def test_bottom_right_watermark_detection_keeps_notebooklm_and_adds_gemini_notebook():
    notebooklm = {**SAMPLE_GEMINI_BOX, "text": "NotebookLM"}
    watermarks = [notebooklm, SAMPLE_GEMINI_BOX]

    assert bottom_right_notebook_watermark_kind(SAMPLE_IMAGE_SIZE, notebooklm) == "notebooklm"
    assert bottom_right_notebook_watermark_kind(SAMPLE_IMAGE_SIZE, SAMPLE_GEMINI_BOX) == "gemini_notebook"
    assert inpaint.filter_text_boxes_for_output(
        SAMPLE_IMAGE_SIZE,
        watermarks,
        remove_notebooklm_watermark=True,
    ) == []
    assert inpaint.filter_text_boxes_for_output(
        SAMPLE_IMAGE_SIZE,
        watermarks,
        remove_notebooklm_watermark=False,
    ) == watermarks


def test_gemini_notebook_text_outside_watermark_area_is_not_removed():
    body_box = {**SAMPLE_GEMINI_BOX, "x": 120, "y": 120}

    assert bottom_right_notebook_watermark_kind(SAMPLE_IMAGE_SIZE, body_box) is None
    assert inpaint.filter_text_boxes_for_output(
        SAMPLE_IMAGE_SIZE,
        [body_box],
        remove_notebooklm_watermark=True,
    ) == [body_box]


def test_split_and_misspelled_gemini_notebook_watermark_parts_are_removed():
    joined_misspelling = {**SAMPLE_GEMINI_BOX, "text": "GeminiNatebook"}

    assert bottom_right_notebook_watermark_kind(
        SAMPLE_IMAGE_SIZE,
        joined_misspelling,
    ) == "gemini_notebook"
    assert [
        bottom_right_notebook_watermark_kind(SAMPLE_IMAGE_SIZE, box)
        for box in SPLIT_GEMINI_BOXES
    ] == ["gemini_notebook", "gemini_notebook"]
    assert inpaint.filter_text_boxes_for_output(
        SAMPLE_IMAGE_SIZE,
        SPLIT_GEMINI_BOXES,
        remove_notebooklm_watermark=True,
    ) == []


def test_partial_gemini_notebook_words_outside_tight_corner_are_preserved():
    body_boxes = [
        {**SPLIT_GEMINI_BOXES[0], "x": 800, "y": 560},
        {**SPLIT_GEMINI_BOXES[1], "x": 850, "y": 560},
    ]

    assert [
        bottom_right_notebook_watermark_kind(SAMPLE_IMAGE_SIZE, box)
        for box in body_boxes
    ] == [None, None]
    assert inpaint.filter_text_boxes_for_output(
        SAMPLE_IMAGE_SIZE,
        body_boxes,
        remove_notebooklm_watermark=True,
    ) == body_boxes


def test_gemini_notebook_mask_expands_for_the_longer_label_and_left_icon():
    mask = inpaint.create_mask_from_boxes(
        SAMPLE_IMAGE_SIZE,
        [SAMPLE_GEMINI_BOX],
        strict=True,
        clip_boxes=[SAMPLE_GEMINI_BOX],
    )

    assert mask.getpixel((1145, 690)) == 255
    assert mask.getpixel((1100, 690)) == 0
    assert mask.getpixel((1278, 708)) == 255


def test_gemini_notebook_mask_snaps_to_nearby_right_and_bottom_edges():
    image_size = (3823, 2134)
    watermark_box = {
        "x": 3564,
        "y": 2077,
        "width": 233,
        "height": 29,
        "text": "Gemini Notebook",
    }

    mask = inpaint.create_mask_from_boxes(
        image_size,
        [watermark_box],
        strict=True,
        clip_boxes=[watermark_box],
    )

    assert mask.getpixel((3822, 2133)) == 255
    assert mask.getpixel((3380, 1980)) == 0


def test_normal_conversion_filters_gemini_watermark_text_box(monkeypatch, tmp_path):
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", SAMPLE_IMAGE_SIZE, "white").save(image_path)
    body_box = {**SAMPLE_GEMINI_BOX, "x": 120, "y": 120, "text": "Body"}
    ocr_boxes = [body_box, SAMPLE_GEMINI_BOX]
    captured = {}

    def capture_mask(size, boxes, **_kwargs):
        captured["mask_boxes"] = boxes
        return Image.new("L", size, 0)

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "create_mask_from_boxes", capture_mask)
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(
        processor,
        "generate_pptx",
        lambda pages, output_path, **kwargs: captured.setdefault("pages", pages),
    )

    processor.process_file(str(image_path), str(tmp_path / "out.pptx"))

    assert captured["mask_boxes"] == ocr_boxes
    assert captured["pages"][0]["text_boxes"] == [body_box]


def test_watermark_only_conversion_finds_gemini_in_bottom_right_roi(monkeypatch, tmp_path):
    image_path = tmp_path / "page.jpg"
    image = Image.new("RGB", SAMPLE_IMAGE_SIZE, "white")
    image.save(image_path)
    captured = {}
    _, offset_x, offset_y = processor._bottom_right_roi(image)
    roi_box = {
        **SAMPLE_GEMINI_BOX,
        "x": SAMPLE_GEMINI_BOX["x"] - offset_x,
        "y": SAMPLE_GEMINI_BOX["y"] - offset_y,
    }

    def capture_mask(size, boxes, **kwargs):
        captured["mask_boxes"] = boxes
        captured["mask_kwargs"] = kwargs
        return Image.new("L", size, 255)

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: [roi_box])
    monkeypatch.setattr(processor, "create_mask_from_boxes", capture_mask)
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(
        processor,
        "generate_pptx",
        lambda pages, output_path, **kwargs: captured.setdefault("pages", pages),
    )

    page_count = processor.process_watermark_only_file(
        str(image_path),
        str(tmp_path / "watermark-only.pptx"),
    )

    assert page_count == 1
    assert captured["mask_boxes"] == [SAMPLE_GEMINI_BOX]
    assert captured["mask_kwargs"]["strict"] is True
    assert captured["mask_kwargs"]["clip_boxes"] == [SAMPLE_GEMINI_BOX]
    assert captured["pages"][0]["text_boxes"] == []
    assert captured["pages"][0]["image"].size == SAMPLE_IMAGE_SIZE


def test_watermark_only_conversion_merges_split_misspelled_gemini_watermark(monkeypatch, tmp_path):
    image_path = tmp_path / "page.jpg"
    image = Image.new("RGB", SAMPLE_IMAGE_SIZE, "white")
    image.save(image_path)
    captured = {}
    _, offset_x, offset_y = processor._bottom_right_roi(image)
    roi_boxes = [
        {
            **box,
            "x": box["x"] - offset_x,
            "y": box["y"] - offset_y,
        }
        for box in SPLIT_GEMINI_BOXES
    ]

    def capture_mask(size, boxes, **kwargs):
        captured["mask_boxes"] = boxes
        captured["mask_kwargs"] = kwargs
        return Image.new("L", size, 255)

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: roi_boxes)
    monkeypatch.setattr(processor, "create_mask_from_boxes", capture_mask)
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(
        processor,
        "generate_pptx",
        lambda pages, output_path, **kwargs: captured.setdefault("pages", pages),
    )

    processor.process_watermark_only_file(
        str(image_path),
        str(tmp_path / "watermark-only.pptx"),
    )

    assert len(captured["mask_boxes"]) == 1
    merged = captured["mask_boxes"][0]
    assert merged["watermark_kind"] == "gemini_notebook"
    assert merged["text"] == "Gemini Notebook"
    assert merged["x"] == 1128
    assert merged["y"] == 690
    assert merged["width"] == 132
    assert merged["height"] == 12
    assert captured["mask_kwargs"]["clip_boxes"] == [merged]


def _create_full_page_image_pdf(pdf_path, image_bytes, image_size, *, add_text=False):
    document = fitz.open()
    page = document.new_page(width=image_size[0], height=image_size[1])
    page.insert_image(page.rect, stream=image_bytes)
    if add_text:
        page.insert_text((20, 30), "extra vector text")
    document.save(pdf_path)
    document.close()


def test_watermark_only_pdf_preserves_native_pixels_and_exports_one_lossless_image(monkeypatch, tmp_path):
    native_size = (1376, 768)
    source_image = Image.new("RGB", native_size, "#335577")
    source_buffer = BytesIO()
    source_image.save(source_buffer, format="JPEG", quality=94, subsampling=0)
    source_bytes = source_buffer.getvalue()
    with Image.open(BytesIO(source_bytes)) as decoded_source:
        expected_native = decoded_source.convert("RGB").copy()
    pdf_path = tmp_path / "notebooklm.pdf"
    _create_full_page_image_pdf(pdf_path, source_bytes, native_size)
    captured = {}

    def find_watermark(image):
        captured["detection_size"] = image.size
        return {
            "x": image.width - 300,
            "y": image.height - 80,
            "width": 260,
            "height": 40,
            "text": "NotebookLM",
        }

    def create_detection_mask(size, _boxes, **_kwargs):
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle(
            (size[0] - 420, size[1] - 140, size[0] - 20, size[1] - 20),
            fill=255,
        )
        return mask

    def repair_native_image(image, mask, **kwargs):
        captured["inpaint_size"] = image.size
        captured["inpaint_kwargs"] = kwargs
        repaired = image.copy()
        repaired.paste("#88ddaa", mask=mask)
        return repaired

    monkeypatch.setattr(processor, "_find_bottom_right_notebooklm_watermark_box", find_watermark)
    monkeypatch.setattr(processor, "create_mask_from_boxes", create_detection_mask)
    monkeypatch.setattr(processor, "call_inpaint_api", repair_native_image)
    monkeypatch.setattr(
        processor,
        "generate_pptx",
        lambda pages, output_path, **kwargs: captured.update({"pages": pages, "pptx_kwargs": kwargs}),
    )

    page_count = processor.process_watermark_only_file(
        str(pdf_path),
        str(tmp_path / "native-output.pptx"),
        pdf_dpi=200,
        pdf_max_long_edge_px=4096,
    )

    assert page_count == 1
    assert captured["detection_size"][0] > native_size[0]
    assert captured["inpaint_size"] == native_size
    assert captured["inpaint_kwargs"]["crop_padding"] < 128
    assert captured["pptx_kwargs"]["background_image_format"] == "png"
    page = captured["pages"][0]
    assert page["image"].size == native_size
    assert page["background_image_format"] == "png"
    assert "background_image_bytes" not in page
    assert "overlay_images" not in page
    assert page["image"].getpixel((20, 20)) == expected_native.getpixel((20, 20))
    assert page["image"].getpixel((native_size[0] - 30, native_size[1] - 30)) != expected_native.getpixel(
        (native_size[0] - 30, native_size[1] - 30)
    )

    actual_output = tmp_path / "native-single-image-output.pptx"
    generate_pptx(captured["pages"], str(actual_output), background_image_format="png")
    with zipfile.ZipFile(actual_output) as archive:
        media_names = [name for name in archive.namelist() if name.startswith("ppt/media/")]
        assert len(media_names) == 1
        with Image.open(BytesIO(archive.read(media_names[0]))) as embedded:
            assert embedded.format == "PNG"
            assert embedded.size == native_size
            embedded_rgb = embedded.convert("RGB")
            assert embedded_rgb.getpixel((20, 20)) == expected_native.getpixel((20, 20))
            assert embedded_rgb.getpixel((native_size[0] - 30, native_size[1] - 30)) != expected_native.getpixel(
                (native_size[0] - 30, native_size[1] - 30)
            )
    presentation = Presentation(str(actual_output))
    assert len(presentation.slides[0].shapes) == 1


def test_watermark_only_complex_pdf_falls_back_to_lossless_full_page_png(monkeypatch, tmp_path):
    native_size = (720, 405)
    source_buffer = BytesIO()
    Image.new("RGB", native_size, "#335577").save(source_buffer, format="JPEG", quality=92)
    pdf_path = tmp_path / "hybrid.pdf"
    _create_full_page_image_pdf(pdf_path, source_buffer.getvalue(), native_size, add_text=True)
    captured = {}

    monkeypatch.setattr(processor, "_find_bottom_right_notebooklm_watermark_box", lambda _image: None)
    monkeypatch.setattr(
        processor,
        "generate_pptx",
        lambda pages, output_path, **kwargs: captured.update({"pages": pages, "pptx_kwargs": kwargs}),
    )

    processor.process_watermark_only_file(
        str(pdf_path),
        str(tmp_path / "fallback-output.pptx"),
        pdf_dpi=200,
        pdf_max_long_edge_px=4096,
    )

    page = captured["pages"][0]
    assert page["image"].size == (2000, 1125)
    assert "background_image_bytes" not in page
    assert page["background_image_format"] == "png"
    assert captured["pptx_kwargs"]["background_image_format"] == "png"
