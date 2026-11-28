from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ocr


@pytest.mark.parametrize(('version', 'tier'), [('PP-OCRv6', 'medium'), ('PP-OCRv5', 'server')])
@pytest.mark.parametrize('gpu', [True, False])
def test_explicit_models_preserve_character_boxes_and_device_options(monkeypatch, version, tier, gpu):
    calls = []
    adapted = []
    instance = object()

    def make_ocr(**kwargs):
        calls.append(kwargs)
        return instance

    monkeypatch.setattr(ocr, '_ocr_instance', None)
    monkeypatch.setattr(ocr, 'OCR_MODEL_VERSION', version)
    monkeypatch.setattr(ocr, 'enable_character_boxes', adapted.append)
    monkeypatch.setitem(sys.modules, 'paddleocr', SimpleNamespace(PaddleOCR=make_ocr, __version__='3.7.0'))
    monkeypatch.setitem(sys.modules, 'paddle', SimpleNamespace(
        is_compiled_with_cuda=lambda: gpu,
        device=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: int(gpu))),
    ))
    assert ocr.get_ocr() is instance
    assert ocr.get_ocr() is instance
    assert len(calls) == 1
    assert calls[0]['text_detection_model_name'] == f'{version}_{tier}_det'
    assert calls[0]['text_recognition_model_name'] == f'{version}_{tier}_rec'
    assert calls[0]['return_word_box'] is True
    assert calls[0]['use_textline_orientation'] is True
    assert calls[0]['device'] == ('gpu' if gpu else 'cpu')
    assert adapted == [instance]
    if not gpu:
        assert calls[0]['enable_mkldnn'] is False


def test_invalid_model_version_fails_before_loading_models(monkeypatch):
    monkeypatch.setattr(ocr, '_ocr_instance', None)
    monkeypatch.setattr(ocr, 'OCR_MODEL_VERSION', 'PP-OCRv7')
    with pytest.raises(ValueError, match='OCR_MODEL_VERSION'):
        ocr.get_ocr()
