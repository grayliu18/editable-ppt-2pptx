from pathlib import Path
import sys

from PIL import Image


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ocr
import processor


def test_detect_text_regions_uses_requested_export_font(monkeypatch):
    font_names = []

    monkeypatch.setattr(
        ocr,
        "_predict_with_ocr_retries",
        lambda _path: [
            {
                "dt_polys": [
                    [(10, 10), (130, 10), (130, 50), (10, 50)],
                ],
                "rec_texts": ["测试字体"],
                "rec_scores": [0.99],
            }
        ],
    )
    monkeypatch.setattr(ocr, "_detect_bold", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(ocr, "_extract_text_color", lambda *_args, **_kwargs: "#111111")
    monkeypatch.setattr(ocr, "_detect_italic", lambda *_args, **_kwargs: False)

    def fake_fit_font_size(text, width, height, font_name=None, **_kwargs):
        font_names.append(font_name)
        return 24

    monkeypatch.setattr(processor, "fit_font_size_pt", fake_fit_font_size)

    boxes = ocr.detect_text_regions(
        Image.new("RGB", (200, 100), "white"),
        font_name="Source Han Sans CN",
        allow_mask_only=False,
    )

    assert font_names == ["Source Han Sans CN"]
    assert boxes[0]["font_name"] == "Source Han Sans CN"
    assert boxes[0]["font_size"] == 24
