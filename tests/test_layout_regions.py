from pathlib import Path
import sys
import types

from PIL import Image


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import layout_regions


def test_default_layout_model_prefers_pp_doclayout_v3_with_v2_fallback(monkeypatch):
    monkeypatch.delenv("OCR_TEXTBOX_MERGE_LAYOUT_MODEL", raising=False)

    assert layout_regions._configured_model_names() == [
        "PP-DocLayoutV3",
        "PP-DocLayoutV2",
        "PP-DocLayout_plus-L",
    ]


def test_get_layout_model_requests_gpu_when_cuda_is_available(monkeypatch):
    captured = {}

    class FakeLayoutDetection:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_cuda = types.SimpleNamespace(device_count=lambda: 1)
    fake_device = types.SimpleNamespace(cuda=fake_cuda)
    fake_paddle = types.SimpleNamespace(
        is_compiled_with_cuda=lambda: True,
        device=fake_device,
    )

    monkeypatch.setattr(layout_regions, "_layout_model", None)
    monkeypatch.setattr(layout_regions, "_configured_model_names", lambda: ["PP-DocLayout_plus-L"])
    monkeypatch.setitem(sys.modules, "paddle", fake_paddle)
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(LayoutDetection=FakeLayoutDetection))

    layout_regions.get_layout_model()

    assert captured["model_name"] == "PP-DocLayout_plus-L"
    assert captured["device"] == "gpu"


def test_get_layout_model_uses_paddlex_layout_analysis_for_v2(monkeypatch):
    captured = {}

    class FakePredictor:
        def predict(self, path):
            return [{"res": {"boxes": []}, "path": path}]

    def fake_create_predictor(**kwargs):
        captured.update(kwargs)
        return FakePredictor()

    fake_cuda = types.SimpleNamespace(device_count=lambda: 1)
    fake_device = types.SimpleNamespace(cuda=fake_cuda)
    fake_paddle = types.SimpleNamespace(
        is_compiled_with_cuda=lambda: True,
        device=fake_device,
    )

    monkeypatch.setattr(layout_regions, "_layout_model", None)
    monkeypatch.setattr(layout_regions, "_configured_model_names", lambda: ["PP-DocLayoutV2"])
    monkeypatch.setitem(sys.modules, "paddle", fake_paddle)
    monkeypatch.setitem(
        sys.modules,
        "paddlex",
        types.SimpleNamespace(create_predictor=fake_create_predictor),
    )

    model = layout_regions.get_layout_model()

    assert captured == {"model_name": "PP-DocLayoutV2", "device": "gpu"}
    assert model.predict("page.png") == [{"res": {"boxes": []}, "path": "page.png"}]


class FakeResult:
    def __init__(self, boxes):
        self.json = {"res": {"boxes": boxes}}


class FakeModel:
    def predict(self, _path, batch_size=1, layout_nms=True):
        assert batch_size == 1
        assert layout_nms is True
        return [
            FakeResult(
                [
                    {
                        "label": "text",
                        "score": 0.9,
                        "coordinate": [10.4, 20.2, 110.7, 70.8],
                    },
                    {
                        "label": "doc_title",
                        "score": 0.8,
                        "coordinate": [5, 1, 200, 18],
                    },
                ]
            )
        ]


def test_detect_layout_regions_normalizes_boxes(monkeypatch):
    monkeypatch.setattr(layout_regions, "get_layout_model", lambda: FakeModel())

    image = Image.new("RGB", (300, 200), "white")
    regions = layout_regions.detect_layout_regions(image)

    assert regions == [
        {
            "id": "layout-1",
            "label": "text",
            "score": 0.9,
            "x": 10,
            "y": 20,
            "width": 101,
            "height": 51,
            "order": 1,
        },
        {
            "id": "layout-2",
            "label": "doc_title",
            "score": 0.8,
            "x": 5,
            "y": 1,
            "width": 195,
            "height": 17,
            "order": 2,
        },
    ]


def test_detect_layout_regions_preserves_v2_reading_order(monkeypatch):
    class FakeV2Result:
        json = {
            "res": {
                "boxes": [
                    {
                        "label": "image",
                        "score": 0.6,
                        "coordinate": [0, 0, 200, 200],
                        "order": None,
                    },
                    {
                        "label": "text",
                        "score": 0.95,
                        "coordinate": [20, 40, 120, 80],
                        "order": 4,
                    },
                ]
            }
        }

    class FakeV2Model:
        def predict(self, _path):
            return iter([FakeV2Result()])

    monkeypatch.setattr(layout_regions, "get_layout_model", lambda: FakeV2Model())

    image = Image.new("RGB", (300, 200), "white")
    regions = layout_regions.detect_layout_regions(image)

    assert regions[0]["id"] == "layout-1"
    assert regions[0]["label"] == "image"
    assert regions[0]["order"] > 1_000_000
    assert regions[1] == {
        "id": "layout-2",
        "label": "text",
        "score": 0.95,
        "x": 20,
        "y": 40,
        "width": 100,
        "height": 40,
        "order": 4,
    }


def test_detect_layout_regions_returns_empty_on_predict_failure(monkeypatch):
    class BrokenModel:
        def predict(self, *_args, **_kwargs):
            raise RuntimeError("layout failed")

    monkeypatch.setattr(layout_regions, "get_layout_model", lambda: BrokenModel())

    image = Image.new("RGB", (300, 200), "white")
    assert layout_regions.detect_layout_regions(image) == []
