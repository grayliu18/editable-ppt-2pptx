from pathlib import Path
import sys


WORKER_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

import ocr


def box(text, x, y, width, height=40, score=0.95, **overrides):
    value = {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "text": text,
        "font_size": 18,
        "font_name": "Arial",
        "font_color": "#111111",
        "bold": False,
        "italic": False,
        "align": "left",
        "score": score,
    }
    value.update(overrides)
    return value


def test_recall_candidates_include_same_line_large_ocr_gap():
    boxes = [
        box("We", 100, 900, 80, height=70),
        box("must", 200, 902, 120, height=68),
        box("decouple", 360, 898, 260, height=72),
        box("etwoclasses.", 1220, 902, 340, height=70),
    ]

    candidates = ocr._build_recall_candidates(
        image_size=(1800, 1000),
        boxes=boxes,
        raw_boxes=boxes,
        max_crops=2,
    )

    assert candidates
    x1, y1, x2, y2 = candidates[0]["crop_box"]
    assert x1 <= 100
    assert x2 >= 1560
    assert y1 < 900
    assert y2 > 970


def test_merge_recalled_boxes_replaces_fragmented_line_with_longer_crop_text():
    existing = [
        box("We", 100, 900, 80, height=70),
        box("must", 200, 902, 120, height=68),
        box("decouple", 360, 898, 260, height=72),
        box("etwoclasses.", 1220, 902, 340, height=70),
        box("Other caption", 100, 100, 300, height=40),
    ]
    recalled = [
        box("We must", 95, 897, 230, height=78, score=0.98),
        box("decouple how the loss treats the two classes.", 355, 895, 1210, height=82, score=0.97),
    ]

    merged, stats = ocr._merge_recalled_boxes(existing, recalled, image_size=(1800, 1000))

    texts = [item["text"] for item in merged]
    assert texts == [
        "Other caption",
        "We must",
        "decouple how the loss treats the two classes.",
    ]
    assert stats["added"] == 2
    assert stats["removed"] == 4


def test_merge_recalled_boxes_skips_notebooklm_watermark_duplicates():
    existing = [box("Body", 100, 100, 300)]
    recalled = [box("NotebookLM", 1620, 950, 140, height=24)]

    merged, stats = ocr._merge_recalled_boxes(existing, recalled, image_size=(1800, 1000))

    assert [item["text"] for item in merged] == ["Body"]
    assert stats["added"] == 0


def test_merge_recalled_boxes_skips_gemini_notebook_watermark_duplicates():
    existing = [box("Body", 100, 100, 300)]
    recalled = [box("Gemini Notebook", 1620, 950, 160, height=24)]

    merged, stats = ocr._merge_recalled_boxes(existing, recalled, image_size=(1800, 1000))

    assert [item["text"] for item in merged] == ["Body"]
    assert stats["added"] == 0
