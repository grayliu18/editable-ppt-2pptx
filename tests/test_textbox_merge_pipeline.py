from pathlib import Path
import base64
import gc
from io import BytesIO
import sys
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

from PIL import Image
import pytest


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path = [item for item in sys.path if item != str(SRC_ROOT)]
sys.path.insert(0, str(SRC_ROOT))
sys.modules.pop("config", None)

import processor


def _body_box(text, x=20, y=30, **overrides):
    value = {
        "x": x,
        "y": y,
        "width": 120,
        "height": 20,
        "text": text,
        "font_size": 12,
        "font_name": "Arial",
        "font_color": "#111111",
        "bold": False,
        "italic": False,
        "align": "left",
    }
    value.update(overrides)
    return value


def _text_region():
    return {
        "id": "layout-1",
        "label": "text",
        "x": 0,
        "y": 0,
        "width": 220,
        "height": 120,
        "score": 1.0,
        "order": 1,
    }


def test_scale_text_boxes_for_ai_background_resizes_geometry_and_rich_text():
    box = _body_box(
        "Scaled",
        x=10,
        y=20,
        width=30,
        height=8,
        font_size=12,
        rich_text_lines=[[{"text": "Scaled", "font_size": 10, "font_name": "Arial"}]],
    )

    scaled = processor.scale_text_boxes_for_image([box], (100, 50), (200, 150))

    assert scaled[0]["x"] == 20
    assert scaled[0]["y"] == 60
    assert scaled[0]["width"] == 60
    assert scaled[0]["height"] == 24
    assert scaled[0]["font_size"] == 36
    assert scaled[0]["rich_text_lines"][0][0]["font_size"] == 30
    assert box["x"] == 10


def test_process_file_uses_ai_background_and_scales_ocr_boxes(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (100, 50), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    captured = {}
    ocr_boxes = [_body_box("A", x=10, y=10, width=20, height=10, font_size=5)]

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "submit_ai_image_removal", lambda image, mode, config: Image.new("RGB", (200, 100), "white"))
    monkeypatch.setattr(
        processor,
        "call_inpaint_api",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("IOPaint should not run when AI succeeds")),
    )
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: captured.setdefault("pages", pages))

    processor.process_file(
        str(image_path),
        str(output_path),
        ai_background_mode="standard",
        ai_image_removal_config={"enabled": True, "api_key": "sk-test", "max_concurrent": 1},
    )

    page = captured["pages"][0]
    assert page["image"].size == (200, 100)
    assert page["text_boxes"][0]["x"] == 20
    assert page["text_boxes"][0]["y"] == 20
    assert page["text_boxes"][0]["width"] == 40
    assert page["text_boxes"][0]["height"] == 20
    assert page["text_boxes"][0]["font_size"] == 10


def test_process_file_submits_hd_4k_ai_future_as_standard_and_upscales_later(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (100, 50), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    submitted_modes = []
    events = []

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: [])

    def fake_submit(image, mode, config):
        submitted_modes.append(mode)
        return Image.new("RGB", (200, 100), "white")

    def fake_upscale(image, source_image, config):
        events.append("upscale")
        return Image.new("RGB", (3840, 2160), "white")

    monkeypatch.setattr(processor, "submit_ai_image_removal", fake_submit)
    monkeypatch.setattr(processor, "upscale_ai_image_to_4k", fake_upscale)
    monkeypatch.setattr(
        processor,
        "call_inpaint_api",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("IOPaint should not run when AI succeeds")),
    )
    monkeypatch.setattr(processor, "generate_pptx", lambda *args, **kwargs: None)

    processor.process_file(
        str(image_path),
        str(output_path),
        ai_background_mode="hd_4k",
        ai_image_removal_config={"enabled": True, "api_key": "sk-test", "max_concurrent": 1},
    )

    assert submitted_modes == ["standard"]
    assert events == ["upscale"]


def test_process_file_waits_for_an_ai_result_before_submitting_beyond_limit(monkeypatch, tmp_path):
    input_path = tmp_path / "four-page.pdf"
    input_path.write_bytes(b"%PDF-1.4\n")
    output_path = tmp_path / "out.pptx"
    page_images = [Image.new("RGB", (100, 50), (page_num, 0, 0)) for page_num in range(1, 5)]
    releases = {page_num: threading.Event() for page_num in range(1, 5)}
    submitted = []
    events = []
    captured = {}
    two_submitted = threading.Event()
    third_submitted = threading.Event()

    class TrackingExecutor:
        def __init__(self, **kwargs):
            self._executor = ThreadPoolExecutor(**kwargs)

        def submit(self, fn, *args, **kwargs):
            page_num = args[0].getpixel((0, 0))[0]
            submitted.append(page_num)
            if len(submitted) == 2:
                two_submitted.set()
            if page_num == 3:
                third_submitted.set()
            return self._executor.submit(fn, *args, **kwargs)

        def shutdown(self, wait=True, *, cancel_futures=False):
            self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    def fake_pdf_to_images(_input_path, dpi=200):
        for index, image in enumerate(page_images):
            yield index, len(page_images), image, None

    def fake_submit(image, mode, config):
        page_num = image.getpixel((0, 0))[0]
        assert releases[page_num].wait(timeout=3)
        return image

    def fake_detect_text_regions(image, **_kwargs):
        events.append(f"detect-{image.getpixel((0, 0))[0]}")
        return []

    monkeypatch.setattr(processor, "pdf_to_images", fake_pdf_to_images)
    monkeypatch.setattr(processor, "detect_text_regions", fake_detect_text_regions)
    monkeypatch.setattr(processor, "submit_ai_image_removal", fake_submit)
    monkeypatch.setattr(processor, "_clear_paddle_cuda_cache", lambda: None)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, *args, **kwargs: captured.setdefault("pages", pages))
    monkeypatch.setattr(processor, "ThreadPoolExecutor", TrackingExecutor)

    worker = threading.Thread(
        target=processor.process_file,
        args=(str(input_path), str(output_path)),
        kwargs={
            "ai_background_mode": "standard",
            "ai_image_removal_config": {"enabled": True, "api_key": "sk-test", "max_concurrent": 2},
            "progress_callback": events.append,
        },
    )
    worker.start()

    try:
        assert two_submitted.wait(timeout=1)
        assert submitted == [1, 2]
        assert not third_submitted.wait(timeout=0.1)

        releases[1].set()
        assert third_submitted.wait(timeout=1)
    finally:
        for release in releases.values():
            release.set()
        worker.join(timeout=3)

    assert not worker.is_alive()
    assert submitted == [1, 2, 3, 4]
    assert events.index("AI 去字完成 1/4 页...") < events.index("detect-3")
    assert all(not any(key.startswith("_ai_") for key in page) for page in captured["pages"])


def test_process_file_releases_last_ai_source_before_pptx_generation(monkeypatch, tmp_path):
    input_path = tmp_path / "one-page.pdf"
    input_path.write_bytes(b"%PDF-1.4\n")
    output_path = tmp_path / "out.pptx"
    source_refs = []

    def fake_pdf_to_images(_input_path, dpi=200):
        source = Image.new("RGB", (100, 50), "white")
        source_refs.append(weakref.ref(source))
        yield 0, 1, source, None

    def assert_source_released(_pages, _output_path, **_kwargs):
        gc.collect()
        assert source_refs[0]() is None

    monkeypatch.setattr(processor, "pdf_to_images", fake_pdf_to_images)
    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: [])
    monkeypatch.setattr(
        processor,
        "submit_ai_image_removal",
        lambda image, mode, config: Image.new("RGB", (20, 10), "black"),
    )
    monkeypatch.setattr(processor, "_clear_paddle_cuda_cache", lambda: None)
    monkeypatch.setattr(processor, "generate_pptx", assert_source_released)

    processor.process_file(
        str(input_path),
        str(output_path),
        ai_background_mode="standard",
        ai_image_removal_config={"enabled": True, "api_key": "sk-test", "max_concurrent": 1},
    )


def test_resolve_ai_background_futures_reports_completed_pages():
    future_a = Future()
    future_b = Future()
    future_a.set_result(Image.new("RGB", (200, 100), "white"))
    future_b.set_result(Image.new("RGB", (300, 150), "white"))
    pages = [
        {
            "image": Image.new("RGB", (100, 50), "white"),
            "text_boxes": [_body_box("A", x=10, y=10, width=20, height=10)],
            "_ai_background_future": future_a,
            "_ai_source_image": Image.new("RGB", (100, 50), "white"),
            "_ai_source_size": (100, 50),
            "_ai_total_pages": 2,
        },
        {
            "image": Image.new("RGB", (100, 50), "white"),
            "text_boxes": [_body_box("B", x=20, y=10, width=10, height=10)],
            "_ai_background_future": future_b,
            "_ai_source_image": Image.new("RGB", (100, 50), "white"),
            "_ai_source_size": (100, 50),
            "_ai_total_pages": 2,
        },
    ]
    events = []

    processor._resolve_page_ai_background_futures(pages, progress_callback=events.append)

    assert [page["image"].size for page in pages] == [(200, 100), (300, 150)]
    assert pages[1]["text_boxes"][0]["x"] == 60
    assert any("AI 去字完成 1/2" in event for event in events)
    assert any("AI 去字完成 2/2" in event for event in events)


def test_resolve_ai_background_futures_marks_only_pending_wait_as_ai_waiting():
    future = Future()
    entered = threading.Event()
    release = threading.Event()
    events = []
    pages = [
        {
            "image": Image.new("RGB", (100, 50), "white"),
            "text_boxes": [],
            "_ai_background_future": future,
            "_ai_source_image": Image.new("RGB", (100, 50), "white"),
            "_ai_source_size": (100, 50),
            "_ai_total_pages": 1,
        },
    ]

    @contextmanager
    def ai_waiting_context():
        events.append("wait-enter")
        entered.set()
        try:
            yield
        finally:
            events.append("wait-exit")
            release.set()

    thread = threading.Thread(
        target=processor._resolve_page_ai_background_futures,
        args=(pages,),
        kwargs={"ai_waiting_context": ai_waiting_context},
    )
    thread.start()

    assert entered.wait(timeout=1)
    assert not release.is_set()
    future.set_result(Image.new("RGB", (200, 100), "white"))
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert events == ["wait-enter", "wait-exit"]
    assert pages[0]["image"].size == (200, 100)


def test_ai_failure_reports_source_page_even_if_an_earlier_page_is_pending(monkeypatch):
    pending = Future()
    failed = Future()
    failed.set_exception(RuntimeError("HTTP 403"))
    pages = [
        {"image": Image.new("RGB", (100, 50)), "_ai_background_future": future}
        for future in (pending, failed)
    ]
    events = []
    monkeypatch.setattr(processor, "call_inpaint_api", lambda *a, **kw: pytest.fail("unexpected local fallback"))
    with pytest.raises(processor.PageRemovalError, match=r"第 2/2 页 AI 去字失败.*HTTP 403"):
        processor._resolve_page_ai_background_futures(pages, progress_callback=events.append)
    assert not any("去字完成" in event for event in events)


def test_resolve_ai_background_futures_runs_hd_4k_upscale_after_ai_wait(monkeypatch):
    future = Future()
    future.set_result(Image.new("RGB", (1679, 937), "white"))
    events = []
    pages = [
        {
            "image": Image.new("RGB", (1835, 1024), "white"),
            "text_boxes": [],
            "_ai_background_future": future,
            "_ai_source_image": Image.new("RGB", (1835, 1024), "white"),
            "_ai_source_size": (1835, 1024),
            "_ai_total_pages": 1,
            "_ai_background_mode": "hd_4k",
            "_ai_image_removal_config": {"enabled": True},
        },
    ]

    @contextmanager
    def ai_waiting_context():
        events.append("wait-enter")
        try:
            yield
        finally:
            events.append("wait-exit")

    def page_runner(stage_kind, page_index, total_pages, run):
        events.append(f"runner-{stage_kind}-enter")
        result = run()
        events.append(f"runner-{stage_kind}-exit")
        return result

    def fake_upscale(image, source_image, config):
        events.append("upscale")
        return Image.new("RGB", (3840, 2160), "white")

    monkeypatch.setattr(processor, "upscale_ai_image_to_4k", fake_upscale)

    processor._resolve_page_ai_background_futures(
        pages,
        page_runner=page_runner,
        ai_waiting_context=ai_waiting_context,
    )

    assert events == [
        "runner-auto_convert-enter",
        "upscale",
        "runner-auto_convert-exit",
    ]
    assert pages[0]["image"].size == (3840, 2160)


def test_ai_background_scaling_waits_for_successful_llm_merge_result(monkeypatch):
    ai_future = Future()
    ai_future.set_result(Image.new("RGB", (200, 100), "white"))
    merge_future = Future()
    merged_box = _body_box(
        "Merged",
        x=10,
        y=5,
        width=30,
        height=10,
        font_size=6,
        rich_text_lines=[[{"text": "Merged", "font_size": 4}]],
    )
    merge_future.set_result([merged_box])
    page = {
        "image": Image.new("RGB", (100, 50), "white"),
        "text_boxes": [_body_box("OCR")],
        "_text_boxes_future": merge_future,
        "_fallback_text_boxes": [_body_box("Fallback")],
        "_ai_background_future": ai_future,
        "_ai_source_size": (100, 50),
        "_ai_total_pages": 1,
    }
    scale_calls = []
    real_scale = processor.scale_text_boxes_for_image

    def track_scale(text_boxes, source_size, target_size):
        scale_calls.append((source_size, target_size))
        return real_scale(text_boxes, source_size, target_size)

    monkeypatch.setattr(processor, "scale_text_boxes_for_image", track_scale)

    processor._resolve_page_ai_background_futures([page])
    processor._resolve_page_merge_futures([page])

    assert scale_calls == [((100, 50), (200, 100))]
    assert page["text_boxes"][0]["x"] == 20
    assert page["text_boxes"][0]["font_size"] == 12
    assert page["text_boxes"][0]["rich_text_lines"][0][0]["font_size"] == 8
    assert not any(key.startswith("_ai_") for key in page)


def test_ai_background_scaling_applies_once_to_llm_fallback_after_exception(monkeypatch):
    ai_future = Future()
    ai_future.set_result(Image.new("RGB", (300, 150), "white"))
    merge_future = Future()
    merge_future.set_exception(RuntimeError("llm failed"))
    fallback_box = _body_box(
        "Fallback",
        x=8,
        y=6,
        width=20,
        height=10,
        font_size=5,
        rich_text_lines=[[{"text": "Fallback", "font_size": 3}]],
    )
    page = {
        "image": Image.new("RGB", (100, 50), "white"),
        "text_boxes": [_body_box("OCR")],
        "_text_boxes_future": merge_future,
        "_fallback_text_boxes": [fallback_box],
        "_ai_background_future": ai_future,
        "_ai_source_size": (100, 50),
        "_ai_total_pages": 1,
    }
    scale_calls = []
    real_scale = processor.scale_text_boxes_for_image

    def track_scale(text_boxes, source_size, target_size):
        scale_calls.append((source_size, target_size))
        return real_scale(text_boxes, source_size, target_size)

    monkeypatch.setattr(processor, "scale_text_boxes_for_image", track_scale)

    processor._resolve_page_ai_background_futures([page])
    processor._resolve_page_merge_futures([page])

    assert scale_calls == [((100, 50), (300, 150))]
    assert page["text_boxes"][0]["x"] == 24
    assert page["text_boxes"][0]["font_size"] == 15
    assert page["text_boxes"][0]["rich_text_lines"][0][0]["font_size"] == 9
    assert not any(key.startswith("_ai_") for key in page)


def test_ai_failure_stops_submitting_pages_and_preserves_existing_output(monkeypatch, tmp_path):
    output = tmp_path / "out.pptx"
    output.write_bytes(b"existing presentation")
    pages = [(i, 2, Image.new("RGB", (400, 300)), None) for i in range(2)]
    calls = []

    def fail_edit(image, mode, config):
        calls.append(mode)
        raise RuntimeError("edit service failed")

    monkeypatch.setattr(processor, "pdf_to_images", lambda *a, **kw: iter(pages))
    monkeypatch.setattr(processor, "detect_text_regions", lambda *a, **kw: [])
    monkeypatch.setattr(processor, "submit_ai_image_removal", fail_edit)
    with pytest.raises(processor.PageRemovalError, match=r"第 1/2 页 AI 去字失败.*edit service failed"):
        processor.process_file(
            str(tmp_path / "two.pdf"), str(output), ai_background_mode="standard",
            ai_image_removal_config={"api_key": "example", "model": "my-edit-model", "max_concurrent": 1},
        )
    assert calls == ["standard"]
    assert output.read_bytes() == b"existing presentation"


def test_process_file_uses_original_boxes_for_mask_and_merged_boxes_for_ppt(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30), _body_box("B", y=55)]
    captured = {}

    def capture_mask(size, boxes, source_image=None, **_kwargs):
        captured["mask_boxes"] = boxes
        return Image.new("L", size, 0)

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "create_mask_from_boxes", capture_mask)
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: captured.setdefault("pages", pages))

    processor.process_file(
        str(image_path),
        str(output_path),
        ocr_textbox_merge_beta=True,
    )

    assert captured["mask_boxes"] == ocr_boxes
    assert captured["pages"][0]["text_boxes"][0]["text"] == "A\nB"


def test_process_file_passes_configured_inpaint_controls(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30)]
    captured = {}

    def capture_inpaint(image, mask, **kwargs):
        captured["inpaint_kwargs"] = kwargs
        return image

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, **kwargs: Image.new("L", size, 255))
    monkeypatch.setattr(processor, "call_inpaint_api", capture_inpaint)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: None)

    processor.process_file(
        str(image_path),
        str(output_path),
        inpaint_max_size=1200,
        inpaint_crop_padding=160,
    )

    assert captured["inpaint_kwargs"]["max_size"] == 1200
    assert captured["inpaint_kwargs"]["crop_padding"] == 160


def test_process_file_falls_back_to_original_boxes_when_layout_empty(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30), _body_box("B", y=55)]
    captured = {}

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [])
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: captured.setdefault("pages", pages))

    processor.process_file(
        str(image_path),
        str(output_path),
        ocr_textbox_merge_beta=True,
    )

    assert captured["pages"][0]["text_boxes"] == ocr_boxes


def test_process_file_uses_configured_llm_decider_for_soft_merge(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [
        _body_box("First wrapped line", x=20, y=30, width=180),
        _body_box("continuation", x=46, y=55, width=120, align="center"),
    ]
    captured = {}

    def fake_decider(candidates):
        candidate = candidates[0]
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "line_ids": [line["id"] for line in candidate["lines"]],
            }
        ]

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "get_llm_merge_decider", lambda: fake_decider)
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: captured.setdefault("pages", pages))

    processor.process_file(
        str(image_path),
        str(output_path),
        ocr_textbox_merge_beta=True,
    )

    assert captured["pages"][0]["text_boxes"][0]["text"] == "First wrapped line\ncontinuation"
    assert captured["pages"][0]["text_boxes"][0]["merge_strategy"] == "llm_assisted_ocr_textbox_merge"


def test_process_file_continues_next_page_inpaint_while_llm_merge_is_pending(monkeypatch, tmp_path):
    input_path = tmp_path / "two-page.pdf"
    input_path.write_bytes(b"%PDF-1.4\n")
    output_path = tmp_path / "out.pptx"
    page_images = [
        Image.new("RGB", (400, 300), "white"),
        Image.new("RGB", (400, 300), "white"),
    ]
    for index, image in enumerate(page_images, start=1):
        image.info["page_num"] = index
    llm_started = threading.Event()
    release_llm = threading.Event()
    second_page_inpaint_started = threading.Event()
    events = []
    captured = {}

    def fake_pdf_to_images(_input_path, dpi=200):
        for index, image in enumerate(page_images):
            yield index, len(page_images), image, None

    def fake_detect_text_regions(image, **_kwargs):
        page_num = image.info["page_num"]
        return [_body_box(f"P{page_num} A", y=30), _body_box(f"P{page_num} B", y=55)]

    def fake_merge(
        text_boxes,
        layout_regions,
        page_size,
        layout_seconds,
        *,
        page_num=None,
        llm_merge_decider=None,
        llm_merge_mode="candidate_llm",
        page_image_data_url=None,
    ):
        events.append(f"merge-start-{page_num}")
        if page_num == 1:
            llm_started.set()
            assert release_llm.wait(timeout=2)
        events.append(f"merge-finish-{page_num}")
        return [{**text_boxes[0], "text": f"merged page {page_num}"}]

    def fake_inpaint(image, mask, **kwargs):
        page_num = image.info["page_num"]
        events.append(f"inpaint-{page_num}")
        if page_num == 2:
            second_page_inpaint_started.set()
        return image

    monkeypatch.setattr(processor, "pdf_to_images", fake_pdf_to_images)
    monkeypatch.setattr(processor, "detect_text_regions", fake_detect_text_regions)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "_merge_export_text_boxes_with_layout", fake_merge)
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", fake_inpaint)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: captured.setdefault("pages", pages))

    worker = threading.Thread(
        target=processor.process_file,
        args=(str(input_path), str(output_path)),
        kwargs={"ocr_textbox_merge_beta": True, "llm_merge_config": {"llm_concurrency": 1}},
    )
    worker.start()

    try:
        assert llm_started.wait(timeout=1)
        assert second_page_inpaint_started.wait(timeout=1)
    finally:
        release_llm.set()
        worker.join(timeout=2)

    assert not worker.is_alive()
    assert events.index("inpaint-2") < events.index("merge-finish-1")
    assert [page["text_boxes"][0]["text"] for page in captured["pages"]] == [
        "merged page 1",
        "merged page 2",
    ]


def test_llm_concurrency_parser_caps_values_above_twenty():
    assert processor._llm_concurrency_from_config({"llm_concurrency": 30}) == 20


def test_llm_vision_image_data_url_preserves_aspect_ratio_and_caps_long_edge():
    data_url = processor._llm_vision_image_data_url(Image.new("RGB", (2000, 1000), "white"))

    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.mode == "RGB"
        assert decoded.size == (1024, 512)


def test_ai_image_removal_concurrency_parser_caps_values_above_twenty():
    assert processor._ai_image_removal_concurrency_from_config({"max_concurrent": 30}) == 20


def test_process_file_exports_llm_usage_snapshot(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30), _body_box("B", y=55)]
    usage = {}

    class FakeDecider:
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        prompt_cache_hit_tokens = 0
        prompt_cache_miss_tokens = 0
        reasoning_tokens = 0

    def fake_merge(
        text_boxes,
        layout_regions,
        page_size,
        layout_seconds,
        *,
        page_num=None,
        llm_merge_decider=None,
        llm_merge_mode="candidate_llm",
        page_image_data_url=None,
    ):
        llm_merge_decider.prompt_tokens = 130000
        llm_merge_decider.completion_tokens = 10000
        llm_merge_decider.total_tokens = 140000
        llm_merge_decider.prompt_cache_hit_tokens = 100000
        llm_merge_decider.prompt_cache_miss_tokens = 20000
        return text_boxes

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "get_llm_merge_decider", lambda: FakeDecider())
    monkeypatch.setattr(processor, "_merge_export_text_boxes_with_layout", fake_merge)
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: None)

    processor.process_file(
        str(image_path),
        str(output_path),
        ocr_textbox_merge_beta=True,
        llm_usage_output=usage,
    )

    assert usage == {
        "prompt_tokens": 130000,
        "completion_tokens": 10000,
        "total_tokens": 140000,
        "prompt_cache_hit_tokens": 100000,
        "prompt_cache_miss_tokens": 20000,
        "reasoning_tokens": 0,
    }


def test_process_file_reports_textbox_merge_progress_when_enabled(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30), _body_box("B", y=55)]
    progress_updates = []

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: None)

    processor.process_file(
        str(image_path),
        str(output_path),
        progress_callback=progress_updates.append,
        ocr_textbox_merge_beta=True,
    )

    assert "正在合并第 1/1 页文本框..." in progress_updates
    assert progress_updates.index("正在识别第 1/1 页文字...") < progress_updates.index("正在合并第 1/1 页文本框...")


def test_process_file_does_not_report_textbox_merge_progress_when_disabled(monkeypatch, tmp_path):
    image_path = tmp_path / "page.png"
    Image.new("RGB", (400, 300), "white").save(image_path)
    output_path = tmp_path / "out.pptx"
    ocr_boxes = [_body_box("A", y=30), _body_box("B", y=55)]
    progress_updates = []

    monkeypatch.setattr(processor, "detect_text_regions", lambda image, **_kwargs: ocr_boxes)
    monkeypatch.setattr(processor, "detect_layout_regions", lambda image: [_text_region()])
    monkeypatch.setattr(processor, "create_mask_from_boxes", lambda size, boxes, source_image=None, **kwargs: Image.new("L", size, 0))
    monkeypatch.setattr(processor, "call_inpaint_api", lambda image, mask, **kwargs: image)
    monkeypatch.setattr(processor, "generate_pptx", lambda pages, output_path, **kwargs: None)

    processor.process_file(
        str(image_path),
        str(output_path),
        progress_callback=progress_updates.append,
        ocr_textbox_merge_beta=False,
    )

    assert "正在合并第 1/1 页文本框..." not in progress_updates


def test_failed_4k_upscale_reports_page_and_cause(monkeypatch):
    edited = Future()
    edited.set_result(Image.new("RGB", (160, 90)))
    pages = [
        {"image": Image.new("RGB", (160, 90))},
        {"image": Image.new("RGB", (160, 90)), "_ai_background_future": edited, "_ai_background_mode": "hd_4k"},
    ]

    def fail_upscale(*args):
        raise FileNotFoundError("model weights missing")

    monkeypatch.setattr(processor, "upscale_ai_image_to_4k", fail_upscale)
    with pytest.raises(processor.PageRemovalError, match=r"第 2/2 页 4K 放大失败.*model weights missing"):
        processor._resolve_page_ai_background_futures(pages)
