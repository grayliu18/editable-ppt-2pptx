import base64
from io import BytesIO
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import requests


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path = [item for item in sys.path if item != str(SRC_ROOT)]
sys.path.insert(0, str(SRC_ROOT))

import ai_image_removal


class _JsonResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)
        self.url = "https://api.example.test/v1/images/edits"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return self._payload


class _ImageResponse:
    def __init__(self, image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        self.content = buffer.getvalue()

    def raise_for_status(self):
        return None


def _image_b64(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _config(**overrides):
    base = {
        "enabled": True,
        "api_key": "sk-test",
        "base_url": "https://api.example.test/v1",
        "model": "my-edit-model",
        "timeout_seconds": 150,
        "retry_count": 1,
    }
    base.update(overrides)
    return base


def test_choose_upscayl_scale_uses_smallest_factor_that_covers_4k_target():
    assert ai_image_removal._choose_upscayl_scale((2048, 1152), (3840, 2160)) == 2
    assert ai_image_removal._choose_upscayl_scale((1679, 937), (3840, 2160)) == 3
    assert ai_image_removal._choose_upscayl_scale((1100, 620), (3840, 2160)) == 4
    assert ai_image_removal._choose_upscayl_scale((3840, 2160), (3840, 2160)) == 1


def test_target_4k_size_uses_nearest_supported_bucket():
    assert ai_image_removal._target_4k_size_for_image(Image.new("RGB", (2750, 1536))) == (3840, 2160)
    assert ai_image_removal._target_4k_size_for_image(Image.new("RGB", (1536, 2750))) == (2160, 3840)


def test_returned_aspect_ratio_rejects_deviation_at_30_percent():
    source = Image.new("RGB", (1000, 1000), "white")

    ai_image_removal._validate_returned_aspect_ratio(source, Image.new("RGB", (1299, 1000), "white"))

    with pytest.raises(ai_image_removal.AIImageAspectRatioMismatchError, match="deviation=30.0%"):
        ai_image_removal._validate_returned_aspect_ratio(source, Image.new("RGB", (1300, 1000), "white"))


def test_image_edits_rejects_bad_aspect_ratio_without_resubmitting(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return _JsonResponse({"data": [{"b64_json": _image_b64(Image.new("RGB", (100, 100)))}]})

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    with pytest.raises(ai_image_removal.AIImageAspectRatioMismatchError):
        ai_image_removal.submit_ai_image_removal(Image.new("RGB", (160, 90)), "standard", _config())
    assert calls == ["https://api.example.test/v1/images/edits"]


def test_default_4k_upscaler_backend_keeps_windows_on_upscayl_and_linux_on_cuda():
    assert ai_image_removal._default_4k_upscaler_backend("nt") == "upscayl"
    assert ai_image_removal._default_4k_upscaler_backend("posix") == "realesrgan_cuda"


def test_resolve_4k_upscaler_backend_allows_config_and_env_overrides(monkeypatch):
    assert ai_image_removal._resolve_4k_upscaler_backend({}, os_name="posix") == "realesrgan_cuda"
    assert ai_image_removal._resolve_4k_upscaler_backend({"hd_4k_upscaler_backend": "upscayl"}, os_name="posix") == "upscayl"

    monkeypatch.setenv("HD_4K_UPSCALER_BACKEND", "upscayl")
    assert ai_image_removal._resolve_4k_upscaler_backend({}, os_name="posix") == "upscayl"


def test_upscale_ai_image_to_4k_uses_cuda_runner_by_default_on_linux(monkeypatch):
    calls = []

    def fake_cuda(image, target_size, config):
        calls.append(("cuda", image.size, target_size))
        return Image.new("RGB", target_size, "white")

    def fake_upscayl(image, target_size, config):
        calls.append(("upscayl", image.size, target_size))
        return Image.new("RGB", target_size, "white")

    monkeypatch.setattr(ai_image_removal.os, "name", "posix")
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_realesrgan_cuda", fake_cuda)
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_upscayl", fake_upscayl)

    generated = ai_image_removal.upscale_ai_image_to_4k(
        Image.new("RGB", (1679, 937), "white"),
        Image.new("RGB", (1835, 1024), "white"),
        {},
    )

    assert generated.size == (3840, 2160)
    assert calls == [("cuda", (1679, 937), (3840, 2160))]


def test_upscale_ai_image_to_4k_keeps_upscayl_default_on_windows(monkeypatch):
    calls = []

    def fake_cuda(image, target_size, config):
        calls.append(("cuda", image.size, target_size))
        return Image.new("RGB", target_size, "white")

    def fake_upscayl(image, target_size, config):
        calls.append(("upscayl", image.size, target_size))
        return Image.new("RGB", target_size, "white")

    monkeypatch.setattr(ai_image_removal.os, "name", "nt")
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_realesrgan_cuda", fake_cuda)
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_upscayl", fake_upscayl)

    generated = ai_image_removal.upscale_ai_image_to_4k(
        Image.new("RGB", (1679, 937), "white"),
        Image.new("RGB", (1835, 1024), "white"),
        {},
    )

    assert generated.size == (3840, 2160)
    assert calls == [("upscayl", (1679, 937), (3840, 2160))]


def test_default_upscayl_paths_prefer_repo_bundle(monkeypatch, tmp_path):
    src_root = tmp_path / "src"
    src_root.mkdir()
    bundle_root = tmp_path / "upscayl"
    exe_name = "upscayl-bin.exe" if ai_image_removal.os.name == "nt" else "upscayl-bin"
    exe_path = bundle_root / "bin" / exe_name
    model_path = bundle_root / "models"
    exe_path.parent.mkdir(parents=True)
    model_path.mkdir(parents=True)
    exe_path.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ai_image_removal, "__file__", str(src_root / "ai_image_removal.py"))

    default_exe, default_models = ai_image_removal._default_upscayl_paths()

    assert default_exe == exe_path
    assert default_models == model_path


def test_default_upscayl_paths_support_linux_bundle(monkeypatch, tmp_path):
    src_root = tmp_path / "src"
    src_root.mkdir()
    bundle_root = tmp_path / "upscayl"
    exe_path = bundle_root / "bin" / "upscayl-bin"
    model_path = bundle_root / "models"
    exe_path.parent.mkdir(parents=True)
    model_path.mkdir(parents=True)
    exe_path.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(ai_image_removal, "__file__", str(src_root / "ai_image_removal.py"))

    default_exe, default_models = ai_image_removal._default_upscayl_paths(os_name="posix")

    assert default_exe == exe_path
    assert default_models == model_path


def test_submit_ai_image_removal_retries_once_after_timeout(monkeypatch):
    calls = {"post": 0, "timeouts": [], "sleeps": []}
    usage = {}

    def fake_post(url, **kwargs):
        calls["post"] += 1
        calls["timeouts"].append(kwargs.get("timeout"))
        if calls["post"] == 1:
            raise requests.Timeout("slow response")
        return _JsonResponse({"data": [{"url": "https://files.example.test/out.png"}]})

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(ai_image_removal.time, "sleep", lambda seconds: calls["sleeps"].append(seconds))
    monkeypatch.setattr(
        ai_image_removal.requests,
        "get",
        lambda url, **kwargs: _ImageResponse(Image.new("RGB", (300, 200), "white")),
    )

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (100, 80), "white"),
        "standard",
        _config(),
        usage_output=usage,
    )

    assert generated.size == (300, 200)
    assert calls["post"] == 2
    assert calls["timeouts"] == [150, 150]
    assert calls["sleeps"] == [3]
    assert usage == {
        "pages": 1,
        "attempts": 2,
        "retry_attempts": 1,
    }


def test_submit_ai_image_removal_does_not_retry_failed_status(monkeypatch):
    payloads = [
        {"status": "failed", "error": "generate failed"},
        {"data": [{"url": "https://files.example.test/out.png"}]},
    ]
    sleeps = []

    def fake_post(url, **kwargs):
        return _JsonResponse(payloads.pop(0))

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(ai_image_removal.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(RuntimeError, match="generate failed"):
        ai_image_removal.submit_ai_image_removal(
            Image.new("RGB", (100, 80), "white"),
            "standard",
            _config(),
        )

    assert len(payloads) == 1
    assert sleeps == []


def test_image_edits_propagates_last_timeout_after_retry(monkeypatch):
    calls = []

    def timeout(url, **kwargs):
        calls.append(url)
        raise requests.Timeout("edit timed out")

    monkeypatch.setattr(ai_image_removal.requests, "post", timeout)
    monkeypatch.setattr(ai_image_removal.time, "sleep", lambda seconds: None)
    with pytest.raises(requests.Timeout, match="edit timed out"):
        ai_image_removal.submit_ai_image_removal(Image.new("RGB", (100, 80)), "standard", _config())
    assert calls == ["https://api.example.test/v1/images/edits"] * 2


def test_submit_ai_image_removal_uses_three_and_six_second_retry_delays(monkeypatch):
    calls = []
    sleeps = []
    usage = {}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if url == "https://api.example.test/v1/images/edits" and len(calls) < 3:
            raise requests.ConnectionError("connection aborted")
        if url == "https://api.example.test/v1/images/edits":
            return _JsonResponse({"data": [{"url": "https://files.example.test/out.png"}]})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(ai_image_removal.time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(
        ai_image_removal.requests,
        "get",
        lambda url, **kwargs: _ImageResponse(Image.new("RGB", (320, 256), "white")),
    )

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (100, 80), "white"),
        "standard",
        _config(retry_count=2),
        usage_output=usage,
    )

    assert generated.size == (320, 256)
    assert [call[0] for call in calls] == [
        "https://api.example.test/v1/images/edits",
        "https://api.example.test/v1/images/edits",
        "https://api.example.test/v1/images/edits",
    ]
    assert sleeps == [3, 6]
    assert usage == {
        "pages": 1,
        "attempts": 3,
        "retry_attempts": 2,
    }


def test_submit_ai_image_removal_resizes_large_reference_image_before_openai_payload(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _JsonResponse({"data": [{"b64_json": _image_b64(Image.new("RGB", (1000, 500), "white"))}]})

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (3000, 1500), "white"),
        "standard",
        _config(normal_max_long_edge=1000),
    )

    with Image.open(calls[0][1]["files"]["image"][1]) as sent_image:
        assert sent_image.size == (1000, 500)
    assert generated.size == (1000, 500)


def test_submit_ai_image_removal_http_error_includes_response_body(monkeypatch):
    class ErrorResponse(_JsonResponse):
        def __init__(self):
            super().__init__({"error": "Invalid size, please check the size"}, status_code=400)
            self.text = '{"error":"Invalid size, please check the size"}'

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error", response=self)

    monkeypatch.setattr(ai_image_removal.requests, "post", lambda *args, **kwargs: ErrorResponse())

    with pytest.raises(RuntimeError, match="Invalid size"):
        ai_image_removal.submit_ai_image_removal(
            Image.new("RGB", (3000, 1500), "white"),
            "standard",
            _config(retry_count=0),
        )


def test_submit_ai_image_removal_openai_compatible_posts_image_edit_and_reads_b64(monkeypatch):
    captured = {}
    upscale_calls = []

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _JsonResponse({"data": [{"b64_json": _image_b64(Image.new("RGB", (320, 180), "white"))}]})

    def fake_upscale(image, target_size, config):
        upscale_calls.append((image.size, target_size))
        return Image.new("RGB", target_size, "white")

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_upscayl", fake_upscale)

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (1835, 1024), "white"),
        "hd_4k",
        _config(
            base_url="https://api.example.test/v1",
            hd_4k_upscaler_backend="upscayl",
        ),
    )

    assert generated.size == (3840, 2160)
    assert captured["url"] == "https://api.example.test/v1/images/edits"
    assert captured["timeout"] == 150
    assert captured["data"]["model"] == "my-edit-model"
    assert captured["data"]["size"] == "auto"
    assert "NotebookLM 或 Gemini Notebook 品牌水印" in captured["data"]["prompt"]
    assert "image" in captured["files"]
    assert upscale_calls == [((320, 180), (3840, 2160))]


def test_upscale_image_with_upscayl_fixes_wdn_model_and_keeps_runtime_overrides(monkeypatch, tmp_path):
    exe_path = tmp_path / "bin" / ("upscayl-bin.exe" if ai_image_removal.os.name == "nt" else "upscayl-bin")
    model_path = tmp_path / "models"
    exe_path.parent.mkdir(parents=True)
    model_path.mkdir(parents=True)
    exe_path.write_text("stub", encoding="utf-8")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        output_path = Path(command[command.index("-o") + 1])
        Image.new("RGB", (200, 120), "white").save(output_path)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("UPSCAYL_EXECUTABLE_PATH", str(exe_path))
    monkeypatch.setenv("UPSCAYL_MODEL_PATH", str(model_path))
    monkeypatch.setenv("UPSCAYL_MODEL_NAME", "upscayl-standard-4x")
    monkeypatch.setenv("UPSCAYL_GPU_ID", "1")
    monkeypatch.setenv("UPSCAYL_TIMEOUT_SECONDS", "12")
    monkeypatch.setattr(ai_image_removal.subprocess, "run", fake_run)

    generated = ai_image_removal._upscale_image_with_upscayl(Image.new("RGB", (80, 48), "white"), (200, 120), {})

    assert generated.size == (200, 120)
    assert captured["command"][0] == str(exe_path)
    assert captured["command"][captured["command"].index("-m") + 1] == str(model_path)
    assert captured["command"][captured["command"].index("-n") + 1] == "RealESRGAN_General_WDN_x4_v3"
    assert captured["command"][captured["command"].index("-g") + 1] == "1"
    assert captured["timeout"] == 12


def test_upscale_image_with_realesrgan_cuda_fixes_wdn_fp16_and_tile(monkeypatch, tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "realesr-general-wdn-x4v3.pth"
    site_path = tmp_path / "site"
    python_path.write_text("stub", encoding="utf-8")
    model_path.write_text("stub", encoding="utf-8")
    site_path.mkdir()
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        output_path = Path(command[command.index("--output") + 1])
        Image.new("RGB", (240, 144), "white").save(output_path)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("REALESRGAN_CUDA_PYTHON", str(python_path))
    monkeypatch.setenv("REALESRGAN_CUDA_MODEL_PATH", str(model_path))
    monkeypatch.setenv("REALESRGAN_CUDA_SITE_PACKAGES", str(site_path))
    monkeypatch.setenv("REALESRGAN_CUDA_MODEL_NAME", "RealESRGAN_x4plus")
    monkeypatch.setenv("REALESRGAN_CUDA_PRECISION", "fp32")
    monkeypatch.setenv("REALESRGAN_CUDA_TILE", "1024")
    monkeypatch.setenv("REALESRGAN_CUDA_TIMEOUT_SECONDS", "19")
    monkeypatch.setattr(ai_image_removal.subprocess, "run", fake_run)

    generated = ai_image_removal._upscale_image_with_realesrgan_cuda(
        Image.new("RGB", (80, 48), "white"),
        (200, 120),
        {},
    )

    assert generated.size == (200, 120)
    assert captured["command"][0] == str(python_path)
    assert captured["command"][captured["command"].index("--model") + 1] == "realesr-general-x4v3"
    assert captured["command"][captured["command"].index("--model-path") + 1] == str(model_path)
    assert captured["command"][captured["command"].index("--tile") + 1] == "512"
    assert captured["command"][captured["command"].index("--outscale") + 1] == "3"
    assert captured["command"][captured["command"].index("--site-packages") + 1] == str(site_path)
    assert "--fp32" not in captured["command"]
    assert captured["timeout"] == 19


def test_upscale_image_with_realesrgan_cuda_ignores_non_wdn_model_path(monkeypatch, tmp_path):
    python_path = tmp_path / "python"
    site_path = tmp_path / "site"
    default_model_path = tmp_path / "weights" / "realesr-general-wdn-x4v3.pth"
    stale_model_path = tmp_path / "RealESRGAN_x4plus.pth"
    python_path.write_text("stub", encoding="utf-8")
    site_path.mkdir()
    default_model_path.parent.mkdir()
    default_model_path.write_text("stub", encoding="utf-8")
    stale_model_path.write_text("stub", encoding="utf-8")
    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        output_path = Path(command[command.index("--output") + 1])
        Image.new("RGB", (240, 144), "white").save(output_path)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(
        ai_image_removal,
        "_default_realesrgan_cuda_paths",
        lambda: (python_path, site_path, default_model_path),
    )
    monkeypatch.setenv("REALESRGAN_CUDA_MODEL_PATH", str(stale_model_path))
    monkeypatch.setattr(ai_image_removal.subprocess, "run", fake_run)

    generated = ai_image_removal._upscale_image_with_realesrgan_cuda(
        Image.new("RGB", (80, 48), "white"),
        (200, 120),
        {},
    )

    assert generated.size == (200, 120)
    assert captured["command"][captured["command"].index("--model-path") + 1] == str(default_model_path)


def test_upscale_image_with_realesrgan_cuda_retries_tile_process_failure_with_smaller_tile(monkeypatch, tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "realesr-general-wdn-x4v3.pth"
    site_path = tmp_path / "site"
    python_path.write_text("stub", encoding="utf-8")
    model_path.write_text("stub", encoding="utf-8")
    site_path.mkdir()
    tiles = []

    def fake_run(command, **_kwargs):
        tile = command[command.index("--tile") + 1]
        tiles.append(tile)
        if tile == "512":
            return subprocess.CompletedProcess(
                command,
                1,
                "",
                "UnboundLocalError: local variable 'output_tile' referenced before assignment",
            )
        output_path = Path(command[command.index("--output") + 1])
        Image.new("RGB", (240, 144), "white").save(output_path)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setenv("REALESRGAN_CUDA_PYTHON", str(python_path))
    monkeypatch.setenv("REALESRGAN_CUDA_MODEL_PATH", str(model_path))
    monkeypatch.setenv("REALESRGAN_CUDA_SITE_PACKAGES", str(site_path))
    monkeypatch.setenv("REALESRGAN_CUDA_TILE", "1024")
    monkeypatch.setattr(ai_image_removal.subprocess, "run", fake_run)

    generated = ai_image_removal._upscale_image_with_realesrgan_cuda(
        Image.new("RGB", (80, 48), "white"),
        (200, 120),
        {},
    )

    assert generated.size == (200, 120)
    assert tiles == ["512", "256"]


def test_submit_ai_image_removal_openai_compatible_uses_auto_size_for_arbitrary_reference_ratio(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _JsonResponse({"data": [{"b64_json": _image_b64(Image.new("RGB", (1200, 670), "white"))}]})

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (2750, 1536), "white"),
        "standard",
        _config(),
    )

    assert generated.size == (1200, 670)
    assert captured["url"] == "https://api.example.test/v1/images/edits"
    assert captured["data"]["size"] == "auto"
    assert "json" not in captured
    assert "image" in captured["files"]


@pytest.mark.parametrize("base", [
    "https://api.example.test", "https://api.example.test/v1/", "https://api.example.test/v1/images/edits",
])
def test_image_edits_url(base):
    assert ai_image_removal._image_edits_url(base) == "https://api.example.test/v1/images/edits"


def test_generations_url_is_rejected_before_upload(monkeypatch):
    monkeypatch.setattr(ai_image_removal.requests, "post", lambda *args, **kw: pytest.fail("unexpected upload"))
    with pytest.raises(ValueError, match="images/edits"):
        ai_image_removal.submit_ai_image_removal(
            Image.new("RGB", (100, 80)), "standard",
            _config(base_url="https://api.example.test/v1/images/generations"),
        )


def test_missing_edit_model_is_rejected_before_upload(monkeypatch):
    monkeypatch.setattr(ai_image_removal.requests, "post", lambda *args, **kw: pytest.fail("unexpected upload"))
    with pytest.raises(ValueError, match="model ID"):
        ai_image_removal.submit_ai_image_removal(Image.new("RGB", (100, 80)), "standard", _config(model=" "))


def test_submit_ai_image_removal_hd_4k_runs_local_upscale_through_runner(monkeypatch):
    runner_calls = []
    upscale_calls = []

    def fake_post(url, **kwargs):
        return _JsonResponse({"data": [{"url": "https://files.example.test/out.png"}]})

    def fake_upscale(image, target_size, config):
        upscale_calls.append((image.size, target_size))
        return Image.new("RGB", target_size, "white")

    def local_upscale_runner(run):
        runner_calls.append("enter")
        result = run()
        runner_calls.append("exit")
        return result

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(
        ai_image_removal.requests,
        "get",
        lambda url, **kwargs: _ImageResponse(Image.new("RGB", (1679, 937), "white")),
    )
    monkeypatch.setattr(ai_image_removal, "_upscale_image_with_upscayl", fake_upscale)

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (1835, 1024), "white"),
        "hd_4k",
        _config(hd_4k_upscaler_backend="upscayl"),
        local_upscale_runner=local_upscale_runner,
    )

    assert generated.size == (3840, 2160)
    assert runner_calls == ["enter", "exit"]
    assert upscale_calls == [((1679, 937), (3840, 2160))]


def test_submit_ai_image_removal_standard_does_not_call_local_upscale_runner(monkeypatch):
    runner_calls = []

    def fake_post(url, **kwargs):
        return _JsonResponse({"data": [{"url": "https://files.example.test/out.png"}]})

    monkeypatch.setattr(ai_image_removal.requests, "post", fake_post)
    monkeypatch.setattr(
        ai_image_removal.requests,
        "get",
        lambda url, **kwargs: _ImageResponse(Image.new("RGB", (300, 200), "white")),
    )

    generated = ai_image_removal.submit_ai_image_removal(
        Image.new("RGB", (100, 80), "white"),
        "standard",
        _config(),
        local_upscale_runner=lambda run: runner_calls.append("runner") or run(),
    )

    assert generated.size == (300, 200)
    assert runner_calls == []


def test_image_edits_keeps_versioned_api_prefix():
    assert ai_image_removal._image_edits_url("https://api.example.test/team/v2/") == (
        "https://api.example.test/team/v2/images/edits"
    )


def test_image_edits_does_not_forward_slide_after_redirect(monkeypatch):
    def redirect(url, **kwargs):
        assert not kwargs["allow_redirects"]
        return _JsonResponse({}, status_code=307)

    monkeypatch.setattr(ai_image_removal.requests, "post", redirect)
    with pytest.raises(RuntimeError, match="HTTP 307"):
        ai_image_removal.submit_ai_image_removal(Image.new("RGB", (100, 80)), "standard", _config())
