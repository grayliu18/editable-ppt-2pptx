from pathlib import Path
from copy import deepcopy
import sys
from types import SimpleNamespace
import zipfile
from xml.etree import ElementTree as ET

from PIL import Image
from pptx import Presentation
import pytest


WORKER_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

import pptx_gen
from pptx_gen import generate_pptx


def test_artwork_group_keeps_the_matched_editable_copy_over_the_background(tmp_path):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    sprite = tmp_path / "art.png"
    Image.new("RGBA", (50, 25), (0, 0, 0, 150)).save(sprite)
    title = dict(x=5, y=10, width=50, height=25, text="标题", font_size=12,
                 matched_export_font="Noto Serif SC", artwork_png=sprite)
    body = dict(x=15, y=50, width=50, height=25, text="正文", font_size=10)
    output = tmp_path / "page.pptx"
    generate_pptx([dict(image=Image.new("RGB", (400, 300)), text_boxes=[title, body])],
                  output, default_font_name="Noto Sans SC")
    background, group, ordinary = Presentation(output).slides[0].shapes
    assert background.shape_type == MSO_SHAPE_TYPE.PICTURE
    assert group.shape_type == MSO_SHAPE_TYPE.GROUP
    picture, editable = group.shapes
    assert picture.image.blob == sprite.read_bytes()
    assert editable.text == "标题" and editable._element.nvSpPr.cNvPr.get("hidden") == "1"
    assert editable.text_frame.paragraphs[0].runs[0].font.name == "Noto Serif SC"
    assert ordinary.text_frame.paragraphs[0].runs[0].font.name == "Noto Sans SC"


def test_generate_pptx_writes_newline_text_as_one_shape_with_multiple_paragraphs(tmp_path):
    output = tmp_path / "multiline.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [
                    {
                        "x": 20,
                        "y": 30,
                        "width": 200,
                        "height": 90,
                        "text": "First line\nSecond line\nThird line",
                        "font_size": 18,
                        "font_name": "Arial",
                        "font_color": "#111111",
                        "bold": False,
                        "italic": False,
                        "align": "left",
                    }
                ],
            }
        ],
        str(output),
        background_image_format="png",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]

    assert len(text_shapes) == 1
    assert [p.text for p in text_shapes[0].text_frame.paragraphs] == [
        "First line",
        "Second line",
        "Third line",
    ]


def test_generate_pptx_preserves_large_rich_text_size_differences_and_other_styles(tmp_path):
    output = tmp_path / "rich-text.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [
                    {
                        "x": 20,
                        "y": 30,
                        "width": 260,
                        "height": 90,
                        "text": "Green Black\nBold tail",
                        "font_size": 18,
                        "font_name": "Arial",
                        "font_color": "#111111",
                        "bold": False,
                        "italic": False,
                        "align": "left",
                        "rich_text_lines": [
                            [
                                {
                                    "text": "Green ",
                                    "font_size": 18,
                                    "font_name": "Arial",
                                    "font_color": "#00aa66",
                                    "bold": False,
                                    "italic": True,
                                    "align": "left",
                                },
                                {
                                    "text": "Black",
                                    "font_size": 20,
                                    "font_name": "Arial",
                                    "font_color": "#111111",
                                    "bold": False,
                                    "italic": False,
                                    "align": "left",
                                },
                            ],
                            [
                                {
                                    "text": "Bold tail",
                                    "font_size": 16,
                                    "font_name": "Arial",
                                    "font_color": "#333333",
                                    "bold": True,
                                    "italic": False,
                                    "align": "left",
                                }
                            ],
                        ],
                    }
                ],
            }
        ],
        str(output),
        background_image_format="png",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]

    assert len(text_shapes) == 1
    paragraphs = text_shapes[0].text_frame.paragraphs
    assert [p.text for p in paragraphs] == ["Green Black", "Bold tail"]
    assert [run.text for run in paragraphs[0].runs] == ["Green ", "Black"]
    assert str(paragraphs[0].runs[0].font.color.rgb) == "00AA66"
    assert str(paragraphs[0].runs[1].font.color.rgb) == "111111"
    assert [run.font.size.pt for p in paragraphs for run in p.runs] == [18, 20, 16]
    assert paragraphs[0].runs[0].font.italic is True
    assert paragraphs[1].runs[0].font.bold is True


@pytest.mark.parametrize("scale", [1, 0.4])
def test_generate_pptx_unifies_fractional_sizes_per_box_after_page_scaling(tmp_path, scale):
    output = tmp_path / "uniform-font-sizes.pptx"
    boxes = [
        {
            "x": 20, "y": 20, "width": 320, "height": 110,
            "text": "前后\n末行", "font_size": 30, "font_color": "#111111",
            "rich_text_lines": [
                [{"text": "前", "font_size": 30},
                 {"text": "后", "font_size": 30.4, "font_color": "#0066ff", "bold": True, "italic": True}],
                [{"text": "末", "font_size": 29.6}, {"text": "行"}],
            ],
        },
        {
            "x": 20, "y": 160, "width": 300, "height": 100,
            "text": "独立文本框\n第二行", "font_size": 18.5, "font_color": "#cc3300",
        },
    ]
    originals = deepcopy(boxes)
    generate_pptx(
        [{
            "image": Image.new("RGB", (400, 300), "white"),
            "source_page_size_pt": {"width": 300 * scale, "height": 225 * scale},
            "text_boxes": boxes,
        }],
        str(output),
    )

    prs = Presentation(str(output))
    shapes = [shape for shape in prs.slides[0].shapes if shape.has_text_frame]
    assert len(shapes) == 2
    for shape, box in zip(shapes, boxes):
        paragraphs = shape.text_frame.paragraphs
        assert shape.text == box["text"]
        assert {run.font.size.pt for p in paragraphs for run in p.runs} == {box["font_size"] * scale}
    first_runs = [run for p in shapes[0].text_frame.paragraphs for run in p.runs]
    assert [str(run.font.color.rgb) for run in first_runs] == ["111111", "0066FF", "111111", "111111"]
    assert [(run.font.bold, run.font.italic) for run in first_runs] == [
        (False, False), (True, True), (False, False), (False, False),
    ]
    assert {str(run.font.color.rgb) for p in shapes[1].text_frame.paragraphs for run in p.runs} == {"CC3300"}
    assert boxes == originals


@pytest.mark.parametrize(
    ("sizes", "texts", "expected"),
    [
        ([30, 30.4], ["甲", "乙"], [30.2, 30.2]),
        ([30, 33], ["甲乙丙", "丁"], [30.75, 30.75]),
        ([30, 34.5], ["甲", "乙"], [32.25, 32.25]),
        ([30, 34.51], ["甲", "乙"], [30, 34.51]),
        ([18, 30, 30.4], ["甲", "乙", "丙"], [18, 30, 30.4]),
    ],
)
@pytest.mark.parametrize("scale", [1, 0.4])
def test_generate_pptx_uses_inclusive_fifteen_percent_font_threshold(tmp_path, sizes, texts, expected, scale):
    output = tmp_path / "font-size-threshold.pptx"
    box = {
        "x": 20, "y": 20, "width": 320, "height": 180,
        "text": "\n".join(texts), "font_size": 30,
        "rich_text_lines": [
            [{"text": text, "font_size": size, "bold": True, "font_color": "#00aa66"}]
            for text, size in zip(texts, sizes)
        ],
    }
    originals = deepcopy(box)
    generate_pptx(
        [{
            "image": Image.new("RGB", (400, 300), "white"),
            "source_page_size_pt": {"width": 300 * scale, "height": 225 * scale},
            "text_boxes": [box],
        }],
        str(output),
    )
    shape = next(shape for shape in Presentation(str(output)).slides[0].shapes if shape.has_text_frame)
    runs = [run for p in shape.text_frame.paragraphs for run in p.runs]
    assert [run.text for run in runs] == texts
    assert [run.font.size.pt for run in runs] == pytest.approx([size * scale for size in expected], abs=0.011)
    assert all(run.font.bold and str(run.font.color.rgb) == "00AA66" for run in runs)
    assert box == originals


@pytest.mark.parametrize("sizes", [[30.4, 30.4], [18, 30, 30.4]])
def test_normalize_textbox_font_sizes_leaves_uniform_and_large_spreads_untouched(sizes):
    box = {
        "text": "Some text", "font_size": 30,
        "rich_text_lines": [[{"text": "ABC", "font_size": size} for size in sizes]],
    }
    assert pptx_gen.normalize_textbox_font_sizes(box) is box


def test_generate_pptx_uses_default_export_font_when_box_font_missing(tmp_path):
    output = tmp_path / "font-default.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (800, 450), "white"),
                "text_boxes": [
                    {
                        "x": 100,
                        "y": 100,
                        "width": 300,
                        "height": 80,
                        "text": "测试字体",
                        "font_size": 24,
                        "font_color": "#111111",
                    }
                ],
            }
        ],
        str(output),
        default_font_name="Source Han Sans CN",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]
    run = text_shapes[0].text_frame.paragraphs[0].runs[0]
    assert run.font.name == "Source Han Sans CN"


def test_generate_pptx_overrides_box_font_with_export_font(tmp_path):
    output = tmp_path / "font-override.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (800, 450), "white"),
                "text_boxes": [
                    {
                        "x": 100,
                        "y": 100,
                        "width": 300,
                        "height": 80,
                        "text": "测试字体",
                        "font_size": 24,
                        "font_name": "Arial",
                        "font_color": "#111111",
                    }
                ],
            }
        ],
        str(output),
        default_font_name="Source Han Sans CN",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]
    run = text_shapes[0].text_frame.paragraphs[0].runs[0]
    assert run.font.name == "Source Han Sans CN"


def test_generate_pptx_writes_export_font_to_east_asian_slot(tmp_path):
    output = tmp_path / "font-east-asian.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (800, 450), "white"),
                "text_boxes": [
                    {
                        "x": 100,
                        "y": 100,
                        "width": 300,
                        "height": 80,
                        "text": "测试字体",
                        "font_size": 24,
                        "font_color": "#111111",
                    }
                ],
            }
        ],
        str(output),
        default_font_name="Source Han Sans CN",
    )

    with zipfile.ZipFile(output) as pptx:
        slide_xml = pptx.read("ppt/slides/slide1.xml")

    root = ET.fromstring(slide_xml)
    namespace = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    run_props = root.findall(".//a:rPr", namespace)
    assert run_props
    first_run_props = run_props[0]
    assert first_run_props.find("a:latin", namespace).attrib["typeface"] == "Source Han Sans CN"
    assert first_run_props.find("a:ea", namespace).attrib["typeface"] == "Source Han Sans CN"
    assert first_run_props.find("a:cs", namespace).attrib["typeface"] == "Source Han Sans CN"


def test_generate_pptx_respects_per_box_word_wrap_flag(tmp_path):
    output = tmp_path / "word-wrap.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [
                    {
                        "x": 20,
                        "y": 30,
                        "width": 120,
                        "height": 60,
                        "text": "Wrapped review textbox content",
                        "font_size": 14,
                        "font_name": "Arial",
                        "font_color": "#111111",
                        "word_wrap": True,
                    },
                    {
                        "x": 20,
                        "y": 100,
                        "width": 120,
                        "height": 60,
                        "text": "Regular OCR line",
                        "font_size": 14,
                        "font_name": "Arial",
                        "font_color": "#111111",
                    },
                ],
            }
        ],
        str(output),
        background_image_format="png",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]

    assert len(text_shapes) == 2
    assert text_shapes[0].text_frame.word_wrap is True
    assert text_shapes[1].text_frame.word_wrap is False


def test_generate_pptx_applies_review_textbox_rotation(tmp_path):
    output = tmp_path / "rotated-textbox.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [
                    {
                        "x": 80,
                        "y": 90,
                        "width": 160,
                        "height": 50,
                        "text": "Rotated",
                        "font_size": 18,
                        "font_name": "Arial",
                        "font_color": "#111111",
                        "rotation": 37.5,
                    }
                ],
            }
        ],
        str(output),
        background_image_format="png",
    )

    prs = Presentation(str(output))
    text_shapes = [
        shape
        for shape in prs.slides[0].shapes
        if getattr(shape, "has_text_frame", False)
    ]

    assert len(text_shapes) == 1
    assert text_shapes[0].rotation == 37.5


def test_generate_pptx_removes_template_printer_settings(tmp_path):
    output = tmp_path / "sanitized.pptx"
    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [],
            }
        ],
        str(output),
        background_image_format="png",
    )

    rel_ns = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
    ct_ns = {"ct": "http://schemas.openxmlformats.org/package/2006/content-types"}

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        presentation_rels = ET.fromstring(archive.read("ppt/_rels/presentation.xml.rels"))
        content_types = ET.fromstring(archive.read("[Content_Types].xml"))

    assert "ppt/printerSettings/printerSettings1.bin" not in names
    assert not presentation_rels.findall(
        "rel:Relationship[@Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/printerSettings']",
        rel_ns,
    )
    assert not content_types.findall("ct:Default[@Extension='bin']", ct_ns)


def test_generate_pptx_retries_template_cleanup_when_output_is_temporarily_locked(tmp_path, monkeypatch):
    output = tmp_path / "temporary-lock.pptx"
    real_replace = pptx_gen.os.replace
    replace_calls = 0

    def flaky_replace(src, dst):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            raise PermissionError("simulated transient Windows file lock")
        return real_replace(src, dst)

    monkeypatch.setattr(pptx_gen.os, "replace", flaky_replace)
    monkeypatch.setattr(pptx_gen, "time", SimpleNamespace(sleep=lambda _seconds: None), raising=False)

    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [],
            }
        ],
        str(output),
        background_image_format="png",
    )

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())

    assert replace_calls == 2
    assert "ppt/printerSettings/printerSettings1.bin" not in names


def test_generate_pptx_regenerates_current_file_from_clean_template_after_two_replace_failures(tmp_path, monkeypatch):
    output = tmp_path / "clean-template-fallback.pptx"
    replace_calls = 0

    def locked_replace(_src, _dst):
        nonlocal replace_calls
        replace_calls += 1
        raise PermissionError("simulated persistent Windows file lock")

    monkeypatch.setattr(pptx_gen.os, "replace", locked_replace)
    monkeypatch.setattr(pptx_gen, "time", SimpleNamespace(sleep=lambda _seconds: None), raising=False)

    generate_pptx(
        [
            {
                "image": Image.new("RGB", (400, 300), "white"),
                "text_boxes": [],
            }
        ],
        str(output),
        background_image_format="png",
    )

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())

    assert replace_calls == 2
    assert "ppt/presentation.xml" in names
    assert not any(name.startswith("ppt/printerSettings/") for name in names)
