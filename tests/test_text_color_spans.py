from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pptx import Presentation


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

import ocr
from ocr_character_boxes import CharacterBoxDecoder, enable_character_boxes
from pptx_gen import generate_pptx
from style import _extract_text_color_runs
from textbox_merge import _merge_group, _merge_inline_group


FIXTURES = Path(__file__).parent / "fixtures"


def is_pink(color):
    red, green, blue = [int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return red > 200 and blue > 200 and green < 190


def synthetic_line(text, colors, background=(255, 255, 255)):
    image = np.full((28, len(text) * 24, 3), background[::-1], dtype=np.uint8)
    regions = []
    for i, (char, color) in enumerate(zip(text, colors)):
        x = i * 24
        if not char.isspace():
            image[5:23, x + 5:x + 19] = color[::-1]
        regions.append([[x + 11, 0], [x + 13, 0], [x + 13, 28], [x + 11, 28]])
    polygon = [[0, 0], [len(text) * 24, 0], [len(text) * 24, 28], [0, 28]]
    return image, polygon, regions


@pytest.mark.parametrize("background,colors", [
    ((255, 255, 255), [(15, 15, 15), (230, 30, 30), (15, 15, 15)]),
    ((15, 15, 50), [(240, 240, 240), (245, 130, 245), (240, 240, 240)]),
    ((255, 255, 255), [(15, 15, 15), (20, 150, 70), (20, 60, 210)]),
])
def test_samples_each_character_on_light_and_dark_backgrounds(background, colors):
    image, polygon, regions = synthetic_line("A%,", colors, background)
    runs = _extract_text_color_runs(image, "A%,", polygon, list("A%,"), regions)
    assert [run["text"] for run in runs] == ["A", "%", ","]
    assert [run["font_color"] for run in runs] == ["#%02x%02x%02x" % color for color in colors]


def test_whitespace_inherits_color_without_sampling_background():
    colors = [(10, 10, 10), (230, 30, 30), (10, 10, 10), (10, 10, 10)]
    image, polygon, regions = synthetic_line("AB C", colors)
    runs = _extract_text_color_runs(image, "AB C", polygon, list("AB C"), regions)
    assert [run["text"] for run in runs] == ["A", "B ", "C"]


def test_nearby_antialiased_shades_do_not_create_false_color_spans():
    colors = [(240, 240, 240), (235, 237, 240), (244, 240, 244)]
    image, polygon, regions = synthetic_line("ABC", colors, (15, 15, 50))
    runs = _extract_text_color_runs(image, "ABC", polygon, list("ABC"), regions)
    assert len(runs) == 1
    assert runs[0]["text"] == "ABC"


def test_invalid_alignment_does_not_guess_character_colors(caplog):
    image, polygon, regions = synthetic_line("AB", [(0, 0, 0), (230, 30, 30)])
    assert _extract_text_color_runs(image, "AB", polygon, ["A", "C"], regions) == []
    assert "alignment does not match" in caplog.text
    assert _extract_text_color_runs(image, "AB", polygon, ["A", "B"], regions[::-1]) == []
    assert "non-monotonic" in caplog.text


def test_decoder_separates_symbols_and_latin_characters_without_changing_ocr():
    original = [("A3.0%，", [40, [["A", "3", ".", "0"], ["%", "，"]], [[1, 7, 12, 16], [22, 29]], ["en&num", "symbol"]])]
    def decode(*args, **kwargs):
        return deepcopy(original), [0.98]
    adapter = CharacterBoxDecoder(decode)
    texts, scores = adapter(None, return_word_box=True)
    assert texts[0][0] == "A3.0%，"
    assert texts[0][1][1] == [[char] for char in "A3.0%，"]
    assert texts[0][1][2] == [[1], [7], [12], [16], [22], [29]]
    assert scores == [0.98]
    assert adapter(None, return_word_box=False) == (original, [0.98])


def test_decoder_adapter_is_scoped_to_the_ocr_instance():
    original = lambda *args, **kwargs: ([], [])
    a = SimpleNamespace(paddlex_pipeline=SimpleNamespace(text_rec_model=SimpleNamespace(post_op=original)))
    b = SimpleNamespace(paddlex_pipeline=SimpleNamespace(text_rec_model=SimpleNamespace(post_op=original)))
    enable_character_boxes(a)
    first = a.paddlex_pipeline.text_rec_model.post_op
    enable_character_boxes(a)
    assert a.paddlex_pipeline.text_rec_model.post_op is first
    assert b.paddlex_pipeline.text_rec_model.post_op is original


def test_decoder_rejects_inconsistent_character_positions():
    adapter = CharacterBoxDecoder(lambda *_args, **_kwargs: ([("AB", [20, [["A", "B"]], [[3]], ["en&num"]])], [0.9]))
    with pytest.raises(ValueError, match="alignment"):
        adapter(None, return_word_box=True)


@pytest.fixture
def source_boxes(monkeypatch):
    raw = json.loads((FIXTURES / "mixed-color-ocr.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ocr, "_predict_with_ocr_retries", lambda _path: [deepcopy(raw)])
    monkeypatch.setattr(ocr, "_clear_cuda_cache", lambda: None)
    image = Image.open(FIXTURES / "mixed-color-text.png").convert("RGB")
    return ocr.detect_text_regions(image, allow_mask_only=False)


def test_actual_screenshot_colors_only_the_emphasized_text(source_boxes):
    assert len(source_boxes) == 4
    highlighted = []
    for box in source_boxes:
        runs = box["rich_text_lines"][0]
        assert "".join(run["text"] for run in runs) == box["text"]
        highlighted.extend(run["text"] for run in runs if is_pink(run["font_color"]))
        assert all(not is_pink(run["font_color"]) for run in runs if run["text"] == ",")
    assert highlighted == ["3.0%", "0.6%", "市场需求不振"]


@pytest.mark.parametrize("path", ["ordinary", "inline_then_paragraph", "paragraph"])
def test_all_merge_paths_export_uniform_box_sizes_and_preserve_colors(source_boxes, tmp_path, path):
    originals = deepcopy(source_boxes)
    boxes = deepcopy(source_boxes)
    for index, box in enumerate(boxes):
        box["font_size"] = 30 if index % 2 == 0 else 33
    expected_size = sum(len(box["text"].replace(" ", "")) * box["font_size"] for box in boxes) / sum(
        len(box["text"].replace(" ", "")) for box in boxes
    )
    expected = [(char, run["font_color"].lower()) for box in boxes
                for line in box["rich_text_lines"] for run in line for char in run["text"] if not char.isspace()]
    if path == "inline_then_paragraph":
        boxes = [_merge_group([_merge_inline_group(boxes[:2]), _merge_inline_group(boxes[2:])])]
    elif path == "paragraph":
        boxes = [_merge_group(boxes)]
    output = tmp_path / f"{path}.pptx"
    generate_pptx([{"image": Image.new("RGB", (451, 179), (20, 15, 60)), "text_boxes": boxes}], str(output))
    prs = Presentation(str(output))
    actual = [(char, "#" + str(run.font.color.rgb).lower()) for shape in prs.slides[0].shapes if shape.has_text_frame
              for paragraph in shape.text_frame.paragraphs for run in paragraph.runs for char in run.text if not char.isspace()]
    assert actual == expected
    text_shapes = [shape for shape in prs.slides[0].shapes if shape.has_text_frame]
    assert len(text_shapes) == len(boxes)
    for shape, box in zip(text_shapes, boxes):
        sizes = {run.font.size.pt for paragraph in shape.text_frame.paragraphs for run in paragraph.runs}
        assert len(sizes) == 1
        assert sizes.pop() == pytest.approx(box["font_size"] if path == "ordinary" else expected_size, abs=0.011)
    assert source_boxes == originals


def test_recognition_polygons_keep_text_aligned_after_paddle_filters_a_detection(monkeypatch):
    image, polygon, regions = synthetic_line("AB", [(0, 0, 0), (230, 30, 30)])
    raw = {"dt_polys": [[[200, 0], [250, 0], [250, 28], [200, 28]], polygon],
           "rec_polys": [polygon], "rec_texts": ["AB"], "rec_scores": [0.99],
           "text_word": [["A", "B"]], "text_word_region": [regions],
           "textline_orientation_angles": [1, 0]}
    monkeypatch.setattr(ocr, "_predict_with_ocr_retries", lambda _path: [raw])
    monkeypatch.setattr(ocr, "_clear_cuda_cache", lambda: None)
    boxes, _, detected, _ = ocr._detect_text_regions_once(Image.fromarray(image[:, :, ::-1]), allow_mask_only=False)
    assert detected == 2
    assert boxes[0]["x"] == 0
    assert [run["text"] for run in boxes[0]["rich_text_lines"][0]] == ["A", "B"]


def test_quote_repair_preserves_text_and_color_alignment(monkeypatch):
    text = "“A  "
    image, polygon, regions = synthetic_line(text, [(0, 0, 0), (230, 30, 30), (0, 0, 0), (0, 0, 0)])
    raw = {"dt_polys": [polygon], "rec_texts": [text], "rec_scores": [0.99],
           "text_word": [list(text)], "text_word_region": [regions]}
    monkeypatch.setattr(ocr, "_predict_with_ocr_retries", lambda _path: [raw])
    monkeypatch.setattr(ocr, "_clear_cuda_cache", lambda: None)
    boxes, _, _, _ = ocr._detect_text_regions_once(Image.fromarray(image[:, :, ::-1]), allow_mask_only=False)
    assert boxes[0]["text"] == "“A”  "
    assert "".join(run["text"] for run in boxes[0]["rich_text_lines"][0]) == boxes[0]["text"]
