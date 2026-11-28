from pathlib import Path
import sys

import pytest
from PIL import Image


WORKER_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path = [item for item in sys.path if item != str(WORKER_ROOT)]
sys.path.insert(0, str(WORKER_ROOT))
sys.modules.pop("config", None)

import ocr


def test_retryable_ocr_assertion_retries_three_times(monkeypatch):
    attempts = 0
    releases = 0

    class FakeOcr:
        def predict(self, _path):
            nonlocal attempts
            attempts += 1
            raise AssertionError("1 != 6 for key class_ids!")

    def fake_release_ocr():
        nonlocal releases
        releases += 1
        return True

    monkeypatch.setattr(ocr, "get_ocr", lambda: FakeOcr())
    monkeypatch.setattr(ocr, "release_ocr", fake_release_ocr)

    with pytest.raises(AssertionError, match="class_ids"):
        ocr._predict_with_ocr_retries("dummy.png")

    assert attempts == 4
    assert releases == 3


def test_retryable_ocr_score_type_error_rebuilds_ocr_and_retries(monkeypatch):
    attempts = 0
    releases = 0

    class FakeOcr:
        def predict(self, _path):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TypeError("'>=' not supported between instances of 'list' and 'float'")
            return [{"dt_polys": [], "rec_texts": [], "rec_scores": []}]

    def fake_release_ocr():
        nonlocal releases
        releases += 1
        return True

    monkeypatch.setattr(ocr, "get_ocr", lambda: FakeOcr())
    monkeypatch.setattr(ocr, "release_ocr", fake_release_ocr)

    assert ocr._predict_with_ocr_retries("dummy.png") == [{"dt_polys": [], "rec_texts": [], "rec_scores": []}]
    assert attempts == 2
    assert releases == 1


def test_ocr_recall_skips_failed_crop(monkeypatch):
    image = Image.new("RGB", (200, 120), "white")
    original_boxes = [
        {
            "x": 10,
            "y": 10,
            "width": 40,
            "height": 20,
            "text": "kept",
            "font_size": 16,
        }
    ]
    raw_boxes = original_boxes + [
        {
            "x": 80,
            "y": 20,
            "width": 50,
            "height": 20,
            "text": "maybe",
            "font_size": 16,
            "score": 0.4,
        }
    ]

    monkeypatch.setattr(ocr, "OCR_RECALL_ENABLED", True)
    monkeypatch.setattr(ocr, "OCR_RECALL_MAX_CROPS_PER_PAGE", 1)
    monkeypatch.setattr(ocr, "OCR_RECALL_CROP_RETRY_LIMIT", 2)
    monkeypatch.setattr(
        ocr,
        "_build_recall_candidates",
        lambda **_kwargs: [{"crop_box": (70, 10, 150, 50)}],
    )

    attempts = 0

    def failing_detect(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise TypeError("'>=' not supported between instances of 'list' and 'float'")

    monkeypatch.setattr(ocr, "_detect_text_regions_once", failing_detect)

    assert ocr._recall_text_regions(
        image,
        original_boxes,
        raw_boxes,
        repair_edge_quotes=True,
    ) == original_boxes
    assert attempts == 3


def test_ocr_recall_uses_crop_result_after_retry_succeeds(monkeypatch):
    image = Image.new("RGB", (200, 120), "white")
    original_boxes = [
        {
            "x": 10,
            "y": 10,
            "width": 40,
            "height": 20,
            "text": "kept",
            "font_size": 16,
        }
    ]
    raw_boxes = original_boxes + [
        {
            "x": 80,
            "y": 20,
            "width": 50,
            "height": 20,
            "text": "maybe",
            "font_size": 16,
            "score": 0.4,
        }
    ]

    monkeypatch.setattr(ocr, "OCR_RECALL_ENABLED", True)
    monkeypatch.setattr(ocr, "OCR_RECALL_MAX_CROPS_PER_PAGE", 1)
    monkeypatch.setattr(ocr, "OCR_RECALL_CROP_RETRY_LIMIT", 2)
    monkeypatch.setattr(
        ocr,
        "_build_recall_candidates",
        lambda **_kwargs: [{"crop_box": (70, 10, 150, 50)}],
    )

    attempts = 0

    def flaky_detect(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TypeError("transient PaddleOCR crop failure")
        return (
            [
                {
                    "x": 3,
                    "y": 4,
                    "width": 20,
                    "height": 10,
                    "text": "recalled",
                    "font_size": 12,
                    "score": 0.9,
                }
            ],
            [],
            1,
            0,
        )

    monkeypatch.setattr(ocr, "_detect_text_regions_once", flaky_detect)
    monkeypatch.setattr(
        ocr,
        "_merge_recalled_boxes",
        lambda existing, recalled, *, image_size: (
            existing + recalled,
            {"added": len(recalled), "removed": 0, "skipped": 0},
        ),
    )

    result = ocr._recall_text_regions(
        image,
        original_boxes,
        raw_boxes,
        repair_edge_quotes=True,
    )

    assert attempts == 3
    assert result[-1]["text"] == "recalled"
    assert result[-1]["x"] == 73
    assert result[-1]["y"] == 14
