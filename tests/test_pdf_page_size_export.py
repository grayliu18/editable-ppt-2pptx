from pathlib import Path
import sys
import zipfile
from xml.etree import ElementTree as ET

import fitz
from PIL import Image
from pptx import Presentation
from pptx.util import Pt
import pytest


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path = [item for item in sys.path if item != str(SRC_ROOT)]
sys.path.insert(0, str(SRC_ROOT))
sys.modules.pop("config", None)

import processor
import pptx_gen


def _create_pdf(pdf_path: Path, *, width_pt: float, height_pt: float) -> None:
    doc = fitz.open()
    doc.new_page(width=width_pt, height=height_pt)
    doc.save(pdf_path)
    doc.close()


class _TrackingPdfDocument:
    def __init__(self, document):
        self.document = document
        self.closed = False

    def __len__(self):
        return len(self.document)

    def __iter__(self):
        return iter(self.document)

    def close(self):
        self.closed = True
        close = getattr(self.document, "close", None)
        if close is not None:
            close()


class _FailingPdfPage:
    rect = fitz.Rect(0, 0, 720, 360)

    def get_pixmap(self, *, matrix):
        raise RuntimeError("render failed")


def _read_slide_size_emu(pptx_path: Path) -> tuple[int, int]:
    ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
    with zipfile.ZipFile(pptx_path) as archive:
        root = ET.fromstring(archive.read("ppt/presentation.xml"))
    slide_size = root.find("p:sldSz", ns)
    assert slide_size is not None
    return int(slide_size.attrib["cx"]), int(slide_size.attrib["cy"])


def test_process_file_preserves_pdf_page_size_in_pptx(tmp_path, monkeypatch):
    pdf_path = tmp_path / "input.pdf"
    output_path = tmp_path / "output.pptx"
    width_pt = 612.0
    height_pt = 792.0
    _create_pdf(pdf_path, width_pt=width_pt, height_pt=height_pt)

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: [])

    page_count = processor.process_file(
        str(pdf_path),
        str(output_path),
        remove_notebooklm_watermark=False,
    )

    assert page_count == 1
    assert output_path.exists()

    slide_width_emu, slide_height_emu = _read_slide_size_emu(output_path)

    assert slide_width_emu == int(Pt(width_pt))
    assert slide_height_emu == int(Pt(height_pt))


@pytest.mark.parametrize(
    ("width_pt", "height_pt", "dpi", "max_long_edge_px", "expected_size"),
    [
        (1512.0, 756.0, 200, 4096, (4096, 2048)),
        (1512.0, 756.0, 300, 6000, (6000, 3000)),
        (720.0, 360.0, 200, 4096, (2000, 1000)),
        (720.0, 360.0, 300, 6000, (3000, 1500)),
    ],
)
def test_pdf_to_images_caps_long_edge_without_changing_page_metadata(
    tmp_path,
    width_pt,
    height_pt,
    dpi,
    max_long_edge_px,
    expected_size,
):
    pdf_path = tmp_path / "render-size.pdf"
    _create_pdf(pdf_path, width_pt=width_pt, height_pt=height_pt)

    page_index, page_count, image, page_size_pt = next(
        processor.pdf_to_images(
            str(pdf_path),
            dpi=dpi,
            max_long_edge_px=max_long_edge_px,
        )
    )

    assert (page_index, page_count) == (0, 1)
    assert image.size == expected_size
    assert page_size_pt == {"width": width_pt, "height": height_pt}


@pytest.mark.parametrize(
    ("dpi", "max_long_edge_px"),
    [(0, 4096), (-1, 4096), (200, 0), (200, -1)],
)
def test_pdf_to_images_rejects_non_positive_render_options(
    tmp_path,
    dpi,
    max_long_edge_px,
):
    pdf_path = tmp_path / "invalid-options.pdf"
    _create_pdf(pdf_path, width_pt=720.0, height_pt=360.0)

    with pytest.raises(ValueError):
        next(
            processor.pdf_to_images(
                str(pdf_path),
                dpi=dpi,
                max_long_edge_px=max_long_edge_px,
            )
        )


def test_pdf_to_images_closes_document_when_generator_is_closed_early(
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "early-close.pdf"
    _create_pdf(pdf_path, width_pt=720.0, height_pt=360.0)
    document = _TrackingPdfDocument(fitz.open(pdf_path))
    monkeypatch.setattr(fitz, "open", lambda _path: document)
    pages = processor.pdf_to_images(str(pdf_path))

    next(pages)
    pages.close()
    try:
        assert document.closed is True
    finally:
        if not document.closed:
            document.close()


def test_pdf_to_images_closes_document_when_rendering_raises(monkeypatch):
    document = _TrackingPdfDocument([_FailingPdfPage()])
    monkeypatch.setattr(fitz, "open", lambda _path: document)

    with pytest.raises(RuntimeError, match="render failed"):
        list(processor.pdf_to_images("broken.pdf"))

    assert document.closed is True


def _read_first_text_font_size_pt(pptx_path: Path) -> float:
    prs = Presentation(str(pptx_path))
    for shape in prs.slides[0].shapes:
        if not getattr(shape, "has_text_frame", False):
            continue
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                if run.text:
                    assert run.font.size is not None
                    return run.font.size.pt
    raise AssertionError("No text run found in PPTX")


def test_process_file_hd_4k_pdf_preserves_pdf_page_size_and_normalized_font_size(tmp_path, monkeypatch):
    pdf_path = tmp_path / "input.pdf"
    output_path = tmp_path / "output.pptx"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    def fake_pdf_to_images(_pdf_path, dpi=200, *, max_long_edge_px=None):
        yield 0, 1, Image.new("RGB", (2000, 1125), "white"), {
            "width": 720.0,
            "height": 405.0,
        }

    monkeypatch.setattr(processor, "pdf_to_images", fake_pdf_to_images)
    monkeypatch.setattr(
        processor,
        "detect_text_regions",
        lambda image, **_kwargs: [
            {
                "x": 100,
                "y": 100,
                "width": 500,
                "height": 220,
                "text": "Scaled title",
                "font_size": 150,
                "font_name": "Arial",
                "font_color": "#111111",
            }
        ],
    )
    monkeypatch.setattr(processor, "submit_ai_image_removal", lambda image, mode, config: Image.new("RGB", (1672, 941), "white"))
    monkeypatch.setattr(processor, "upscale_ai_image_to_4k", lambda image, source_image, config: Image.new("RGB", (3840, 2160), "white"))

    page_count = processor.process_file(
        str(pdf_path),
        str(output_path),
        ai_background_mode="hd_4k",
        ai_image_removal_config={"enabled": True, "api_key": "sk-test", "max_concurrent": 1},
    )

    assert page_count == 1
    assert output_path.exists()

    slide_width_emu, slide_height_emu = _read_slide_size_emu(output_path)

    assert slide_width_emu == int(Pt(720.0))
    assert slide_height_emu == int(Pt(405.0))
    assert round(_read_first_text_font_size_pt(output_path), 1) == 72.0


@pytest.mark.parametrize(
    ("hd", "ai_background_mode", "expected"),
    [
        (False, "off", {"pdf_dpi": 200, "pdf_max_long_edge_px": 4096, "background_image_format": "jpeg"}),
        (False, "standard", {"pdf_dpi": 200, "pdf_max_long_edge_px": 4096, "background_image_format": "jpeg"}),
        (False, "hd_4k", {"pdf_dpi": 200, "pdf_max_long_edge_px": 6000, "background_image_format": "jpeg"}),
        (True, "off", {"pdf_dpi": 300, "pdf_max_long_edge_px": 6000, "background_image_format": "png"}),
        (True, "hd_4k", {"pdf_dpi": 300, "pdf_max_long_edge_px": 6000, "background_image_format": "png"}),
    ],
)
def test_resolve_export_options_keeps_quality_and_ai_mode_orthogonal(
    hd,
    ai_background_mode,
    expected,
):
    assert processor.resolve_export_options(hd=hd, ai_background_mode=ai_background_mode) == expected


def test_processor_pdf_entry_points_forward_max_long_edge(tmp_path, monkeypatch):
    pdf_path = tmp_path / "input.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    calls = []

    def fake_pdf_to_images(_pdf_path, dpi=200, *, max_long_edge_px=None):
        calls.append((dpi, max_long_edge_px))
        yield 0, 1, Image.new("RGB", (20, 10), "white"), {
            "width": 720.0,
            "height": 360.0,
        }

    def fake_watermark_pages(_input_path, *, pdf_dpi, pdf_max_long_edge_px):
        calls.append((pdf_dpi, pdf_max_long_edge_px))
        yield 0, 1, Image.new("RGB", (20, 10), "white"), {
            "width": 720.0,
            "height": 360.0,
        }, None

    monkeypatch.setattr(processor, "pdf_to_images", fake_pdf_to_images)
    monkeypatch.setattr(processor, "_iter_watermark_only_input_pages", fake_watermark_pages)
    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: [])
    monkeypatch.setattr(processor, "_find_bottom_right_notebooklm_watermark_box", lambda image: None)
    monkeypatch.setattr(processor, "generate_pptx", lambda *args, **kwargs: None)

    processor.process_file(
        str(pdf_path),
        str(tmp_path / "auto.pptx"),
        pdf_dpi=300,
        pdf_max_long_edge_px=6000,
        remove_notebooklm_watermark=False,
    )
    processor.process_watermark_only_file(
        str(pdf_path),
        str(tmp_path / "watermark.pptx"),
        pdf_dpi=300,
        pdf_max_long_edge_px=6000,
    )

    assert calls == [(300, 6000), (300, 6000)]


def test_generate_pptx_uses_pixel_dimensions_for_image_inputs(tmp_path):
    output_path = tmp_path / "image-output.pptx"
    image = Image.new("RGB", (960, 540), "white")

    pptx_gen.generate_pptx(
        [{"image": image, "text_boxes": []}],
        str(output_path),
    )

    slide_width_emu, slide_height_emu = _read_slide_size_emu(output_path)

    assert slide_width_emu == 960 * 9525
    assert slide_height_emu == 540 * 9525
