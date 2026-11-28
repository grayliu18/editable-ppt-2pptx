"""
Layout-only PaddleOCR wrapper for OCR textbox merge guidance.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_LAYOUT_MODEL = "PP-DocLayoutV3"
LAYOUT_FALLBACK_MODELS = ["PP-DocLayoutV2", "PP-DocLayout_plus-L"]
UNORDERED_LAYOUT_ORDER_BASE = 1_000_000

_layout_model = None
_layout_model_name = None
_dll_directory_handles = []


def _layout_engine() -> str | None:
    value = os.getenv("OCR_TEXTBOX_MERGE_LAYOUT_ENGINE", "").strip()
    return value or None


def _layout_timeout_seconds() -> float:
    raw = os.getenv("OCR_TEXTBOX_MERGE_LAYOUT_TIMEOUT_SECONDS", "60")
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 60.0


def _configured_model_names() -> list[str]:
    configured = os.getenv("OCR_TEXTBOX_MERGE_LAYOUT_MODEL", "").strip()
    if configured:
        return [configured]
    return [DEFAULT_LAYOUT_MODEL, *LAYOUT_FALLBACK_MODELS]


def _paddle_device() -> str:
    try:
        import paddle

        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu"
    except Exception:
        pass
    return "cpu"


def _is_layout_analysis_model(model_name: str) -> bool:
    return model_name == "PP-DocLayoutV2"


def _prepare_windows_torch_dll_path():
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    torch_lib = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "torch" / "lib"
    if not torch_lib.exists():
        return
    if any(str(torch_lib) == str(handle[0]) for handle in _dll_directory_handles):
        return
    try:
        _dll_directory_handles.append((torch_lib, os.add_dll_directory(str(torch_lib))))
    except OSError:
        pass


class _LayoutDetectionModel:
    def __init__(self, model):
        self.model = model

    def predict(self, image_path: str):
        return self.model.predict(image_path, batch_size=1, layout_nms=True)


class _LayoutAnalysisModel:
    def __init__(self, predictor):
        self.predictor = predictor

    def predict(self, image_path: str):
        return self.predictor.predict(image_path)


def get_layout_model():
    """Lazy-init Paddle layout model with V2 reading-order analysis first."""
    global _layout_model, _layout_model_name

    if _layout_model is not None:
        return _layout_model

    last_exc: Exception | None = None
    for model_name in _configured_model_names():
        kwargs = {"model_name": model_name, "device": _paddle_device()}
        try:
            if _is_layout_analysis_model(model_name):
                _prepare_windows_torch_dll_path()
                from paddlex import create_predictor

                _layout_model = _LayoutAnalysisModel(create_predictor(**kwargs))
            else:
                from paddleocr import LayoutDetection

                engine = _layout_engine()
                if engine:
                    kwargs["engine"] = engine
                _layout_model = _LayoutDetectionModel(LayoutDetection(**kwargs))
            _layout_model_name = model_name
            logger.info("Initialized PaddleOCR layout model: %s", model_name)
            return _layout_model
        except Exception as exc:
            last_exc = exc
            logger.warning("Failed to initialize layout model %s: %s", model_name, exc)

    if last_exc:
        raise last_exc
    raise RuntimeError("No PaddleOCR layout model configured")


def _extract_boxes(result_item) -> list[dict]:
    if isinstance(result_item, dict):
        return ((result_item.get("res") or {}).get("boxes")) or result_item.get("boxes") or []

    json_value = getattr(result_item, "json", None)
    if isinstance(json_value, dict):
        return ((json_value.get("res") or {}).get("boxes")) or json_value.get("boxes") or []

    return []


def _layout_order(raw: dict, fallback_order: int) -> int:
    if "order" not in raw:
        return fallback_order
    try:
        return int(raw["order"])
    except (TypeError, ValueError):
        return UNORDERED_LAYOUT_ORDER_BASE + fallback_order


def _normalize_box(raw: dict, index: int) -> dict | None:
    coords = raw.get("coordinate") or raw.get("bbox") or raw.get("box")
    if not coords or len(coords) < 4:
        return None

    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in coords[:4]]
    except (TypeError, ValueError):
        return None

    x1 = max(0, x1)
    y1 = max(0, y1)
    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "id": f"layout-{index}",
        "label": str(raw.get("label") or raw.get("block_label") or "unknown"),
        "score": float(raw.get("score", 1.0)),
        "x": x1,
        "y": y1,
        "width": max(1, x2 - x1),
        "height": max(1, y2 - y1),
        "order": _layout_order(raw, index),
    }


def _save_temp_image(image: Image.Image) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        temp_path = handle.name
    image.convert("RGB").save(temp_path, format="PNG")
    return temp_path


def _predict_layout(model, image_path: str):
    result = model.predict(image_path)
    if result is None:
        return []
    if isinstance(result, list):
        return result
    if isinstance(result, tuple):
        return list(result)
    if isinstance(result, dict):
        return [result]
    try:
        return list(result)
    except TypeError:
        return [result]


def _predict_layout_with_timeout(model, image_path: str):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_predict_layout, model, image_path)
    try:
        return future.result(timeout=_layout_timeout_seconds())
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def detect_layout_regions(image: Image.Image) -> list[dict]:
    """Return normalized layout regions; soft-fail to an empty list."""
    temp_path: str | None = None
    try:
        model = get_layout_model()
        temp_path = _save_temp_image(image)
        result = _predict_layout_with_timeout(model, temp_path)
    except concurrent.futures.TimeoutError:
        logger.warning("Layout detection timed out; keeping unmerged OCR text boxes")
        return []
    except Exception as exc:
        logger.warning("Layout detection failed; keeping unmerged OCR text boxes: %s", exc)
        return []
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    if not result:
        return []

    boxes = _extract_boxes(result[0])
    regions: list[dict] = []
    for raw in boxes:
        normalized = _normalize_box(raw, len(regions) + 1)
        if normalized:
            regions.append(normalized)
    return regions
