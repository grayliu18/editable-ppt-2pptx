"""AI full-page text removal using standard OpenAI-compatible image APIs."""

from __future__ import annotations

import base64
import logging
import math
import os
import shutil
import subprocess
import threading
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests
from PIL import Image

logger = logging.getLogger(__name__)
_USAGE_LOCKS: dict[int, threading.Lock] = {}

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_PROMPT = (
    "沿字形逐字擦除图中所有可读文字，包括各语种文字、数字、标点、公式和水印文字。"
    "只擦掉笔画及沿笔画成形的描边、发光和投影，用文字直接遮住的那一层补齐这些位置。\n\n"
    "每段文字擦净后，原有衬底应完整地空出来。即使衬底极浅、半透明或只承载一行字，也要保留它的填充、边框和投影。"
    "与文字相邻或相接的小图标、装饰、线条和图表标记也保留在原位。直接写在背景上的字，擦掉后露出原背景。\n\n"
    "逐处对照原图，确认文字已清空，所有原有非文字元素的数量、位置、大小和外观一致。只输出处理后的图像。\n\n"
    "若右下角有 NotebookLM 或 Gemini Notebook 品牌水印，连同配套水印标记一起去掉。"
)
HD_4K_SUPPORTED_SIZES: tuple[tuple[int, int], ...] = (
    (2880, 2880),
    (3840, 2160),
    (2160, 3840),
    (3504, 2336),
    (2336, 3504),
    (3840, 1648),
    (1648, 3840),
    (1280, 3840),
    (3840, 1280),
    (3840, 1920),
    (1920, 3840),
)
PROVIDER_RETRY_DELAYS_SECONDS = (3, 6)
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETURNED_ASPECT_RATIO_DEVIATION = 0.30
HD_4K_UPSCALER_BACKENDS = {"upscayl", "realesrgan_cuda"}
UPSCAYL_WDN_MODEL_NAME = "RealESRGAN_General_WDN_x4_v3"
REALESRGAN_WDN_MODEL_NAME = "realesr-general-x4v3"
REALESRGAN_WDN_MODEL_FILENAME = "realesr-general-wdn-x4v3.pth"
REALESRGAN_WDN_TILE = 512
HD_4K_UPSCALER_BACKEND_ALIASES = {
    "upscayl": "upscayl",
    "upscayl_cli": "upscayl",
    "realesrgan": "realesrgan_cuda",
    "real_esrgan": "realesrgan_cuda",
    "realesrgan_cuda": "realesrgan_cuda",
    "real_esrgan_cuda": "realesrgan_cuda",
    "pytorch_realesrgan_cuda": "realesrgan_cuda",
    "cuda": "realesrgan_cuda",
}
RETRYABLE_REQUEST_EXCEPTIONS = (
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
    requests.exceptions.SSLError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
    requests.exceptions.RetryError,
)


class AIImageAspectRatioMismatchError(RuntimeError):
    """Raised when a provider returns an image with an unusable aspect ratio."""


def _provider_retry_delay_seconds(attempt: int) -> int:
    if attempt <= 1:
        return PROVIDER_RETRY_DELAYS_SECONDS[0]
    if attempt <= len(PROVIDER_RETRY_DELAYS_SECONDS):
        return PROVIDER_RETRY_DELAYS_SECONDS[attempt - 1]
    return PROVIDER_RETRY_DELAYS_SECONDS[-1]


def _is_retryable_provider_error(exc: Exception) -> bool:
    if isinstance(exc, RETRYABLE_REQUEST_EXCEPTIONS + (TimeoutError,)):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc)
        return any(f"HTTP {status}" in message for status in RETRYABLE_HTTP_STATUS_CODES)
    return False


def _reference_image_for_request(image: Image.Image, max_long_edge: int | None) -> Image.Image:
    prepared = image.convert("RGB")
    if max_long_edge and max_long_edge > 0:
        target_size = _fit_size(prepared.size[0], prepared.size[1], int(max_long_edge))
        if target_size != prepared.size:
            prepared = _resize_image(prepared, target_size)
    return prepared


def _fit_size(width: int, height: int, max_long_edge: int, *, upscale: bool = False) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return max_long_edge, max_long_edge
    long_edge = max(width, height)
    if long_edge <= max_long_edge and not upscale:
        return width, height
    scale = max_long_edge / float(long_edge)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _closest_supported_size(width: int, height: int, sizes: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return sizes[0]
    source_ratio = width / float(height)
    return min(
        sizes,
        key=lambda size: (
            abs(math.log((size[0] / float(size[1])) / source_ratio)),
            -(size[0] * size[1]),
        ),
    )


def _openai_compatible_size_for_image(config: dict[str, Any]) -> str:
    size = str(config.get("openai_size") or "").strip().lower()
    return size or "auto"


def _validate_returned_aspect_ratio(source_image: Image.Image, returned_image: Image.Image) -> None:
    source_width, source_height = source_image.size
    returned_width, returned_height = returned_image.size
    source_ratio = source_width / float(source_height)
    returned_ratio = returned_width / float(returned_height)
    deviation = abs(returned_ratio - source_ratio) / source_ratio
    if deviation >= MAX_RETURNED_ASPECT_RATIO_DEVIATION:
        raise AIImageAspectRatioMismatchError(
            "AI image aspect ratio mismatch: "
            f"source={source_width}x{source_height} "
            f"returned={returned_width}x{returned_height} "
            f"deviation={deviation:.1%} "
            f"threshold={MAX_RETURNED_ASPECT_RATIO_DEVIATION:.0%}"
        )


def _target_4k_size_for_image(image: Image.Image) -> tuple[int, int]:
    return _closest_supported_size(image.size[0], image.size[1], HD_4K_SUPPORTED_SIZES)


def _choose_upscayl_scale(source_size: tuple[int, int], target_size: tuple[int, int]) -> int:
    source_w, source_h = source_size
    target_w, target_h = target_size
    if source_w <= 0 or source_h <= 0:
        return 4
    needed = max(target_w / float(source_w), target_h / float(source_h))
    if needed <= 1:
        return 1
    for scale in (2, 3, 4):
        if needed <= scale:
            return scale
    return 4


def _default_4k_upscaler_backend(os_name: str | None = None) -> str:
    return "upscayl" if (os_name or os.name) == "nt" else "realesrgan_cuda"


def _resolve_4k_upscaler_backend(config: dict[str, Any], os_name: str | None = None) -> str:
    raw_backend = _config_or_env(config, "hd_4k_upscaler_backend", "HD_4K_UPSCALER_BACKEND")
    if raw_backend is None:
        return _default_4k_upscaler_backend(os_name)
    backend = str(raw_backend).strip().lower().replace("-", "_")
    resolved = HD_4K_UPSCALER_BACKEND_ALIASES.get(backend, backend)
    if resolved not in HD_4K_UPSCALER_BACKENDS:
        allowed = ", ".join(sorted(HD_4K_UPSCALER_BACKENDS))
        raise RuntimeError(f"Unsupported HD 4K upscaler backend '{raw_backend}'. Expected one of: {allowed}")
    return resolved


def _resize_image(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    if image.size == target_size:
        return image
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize(target_size, resampling)


def _first_existing_path(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _default_upscayl_paths(os_name: str | None = None) -> tuple[Path, Path]:
    platform_name = os_name or os.name
    src_root = Path(__file__).resolve().parent
    repo_root = src_root.parent
    executable_name = "upscayl-bin.exe" if platform_name == "nt" else "upscayl-bin"

    executable_candidates = [
        repo_root / "upscayl" / "bin" / executable_name,
        src_root / "upscayl" / "bin" / executable_name,
    ]
    model_candidates = [
        repo_root / "upscayl" / "models",
        src_root / "upscayl" / "models",
    ]

    if platform_name != "nt":
        for system_executable in ("/usr/local/bin/upscayl-bin", "/usr/bin/upscayl-bin", "/opt/upscayl/bin/upscayl-bin"):
            executable_candidates.append(Path(system_executable))
        path_executable = shutil.which("upscayl-bin")
        if path_executable:
            executable_candidates.append(Path(path_executable))
        model_candidates.extend([
            Path("/usr/local/share/upscayl/models"),
            Path("/usr/share/upscayl/models"),
            Path("/opt/upscayl/models"),
        ])

    return _first_existing_path(executable_candidates), _first_existing_path(model_candidates)


def _default_realesrgan_cuda_paths() -> tuple[Path, Path, Path]:
    runtime_root = Path(__file__).resolve().parent.parent / "realesrgan"
    python_path = Path(os.getenv("REALESRGAN_CUDA_PYTHON") or sys_executable())
    site_packages = runtime_root / "site"
    model_path = runtime_root / "weights" / REALESRGAN_WDN_MODEL_FILENAME
    return python_path, site_packages, model_path


def sys_executable() -> str:
    import sys
    return sys.executable


def _config_or_env(config: dict[str, Any], key: str, env_name: str) -> Any:
    value = config.get(key)
    if value is not None and str(value).strip():
        return value
    env_value = os.getenv(env_name)
    if env_value is not None and env_value.strip():
        return env_value.strip()
    return None


def _int_config_or_env(config: dict[str, Any], key: str, env_name: str, default: int, *, minimum: int = 1) -> int:
    value = _config_or_env(config, key, env_name)
    if value is None:
        return default
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


def _upscale_image_with_upscayl(image: Image.Image, target_size: tuple[int, int], config: dict[str, Any]) -> Image.Image:
    scale = _choose_upscayl_scale(image.size, target_size)
    if scale <= 1:
        return _resize_image(image, target_size)

    default_exe, default_models = _default_upscayl_paths()
    exe_path = Path(str(_config_or_env(config, "upscayl_executable_path", "UPSCAYL_EXECUTABLE_PATH") or default_exe)).expanduser()
    model_path = Path(str(_config_or_env(config, "upscayl_model_path", "UPSCAYL_MODEL_PATH") or default_models)).expanduser()
    gpu_id = str(_config_or_env(config, "upscayl_gpu_id", "UPSCAYL_GPU_ID") or 0)
    timeout_value = _config_or_env(config, "upscayl_timeout_seconds", "UPSCAYL_TIMEOUT_SECONDS") or 300
    try:
        timeout = max(1, int(timeout_value))
    except (TypeError, ValueError):
        timeout = 300
    if not exe_path.exists():
        raise RuntimeError(f"Upscayl executable not found: {exe_path}")
    if not model_path.exists():
        raise RuntimeError(f"Upscayl model path not found: {model_path}")

    with TemporaryDirectory(prefix="2pptx-upscayl-") as tmp_dir:
        input_path = Path(tmp_dir) / "input.png"
        output_path = Path(tmp_dir) / "output.png"
        image.convert("RGB").save(input_path, format="PNG")
        command = [
            str(exe_path),
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "-z",
            "4",
            "-s",
            str(scale),
            "-n",
            UPSCAYL_WDN_MODEL_NAME,
            "-m",
            str(model_path),
            "-g",
            gpu_id,
            "-f",
            "png",
        ]
        completed = subprocess.run(
            command,
            cwd=str(exe_path.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"Upscayl failed with exit code {completed.returncode}: {detail}")
        if not output_path.exists():
            raise RuntimeError("Upscayl did not produce an output image")
        upscaled = Image.open(output_path).convert("RGB").copy()
    final_image = _resize_image(upscaled, target_size)
    logger.info(
        "Upscayl super-resolution finished: source=%sx%s scale=%sx raw=%sx%s target=%sx%s",
        image.size[0],
        image.size[1],
        scale,
        upscaled.size[0],
        upscaled.size[1],
        target_size[0],
        target_size[1],
    )
    return final_image


def _upscale_image_with_realesrgan_cuda(
    image: Image.Image,
    target_size: tuple[int, int],
    config: dict[str, Any],
) -> Image.Image:
    scale = _choose_upscayl_scale(image.size, target_size)
    if scale <= 1:
        return _resize_image(image, target_size)

    default_python, default_site_packages, default_model_path = _default_realesrgan_cuda_paths()
    python_path = Path(
        str(_config_or_env(config, "realesrgan_cuda_python", "REALESRGAN_CUDA_PYTHON") or default_python)
    ).expanduser()
    explicit_site_packages = _config_or_env(
        config, "realesrgan_cuda_site_packages", "REALESRGAN_CUDA_SITE_PACKAGES"
    )
    site_packages = Path(str(explicit_site_packages or default_site_packages)).expanduser()
    configured_model_path = Path(
        str(_config_or_env(config, "realesrgan_cuda_model_path", "REALESRGAN_CUDA_MODEL_PATH") or default_model_path)
    ).expanduser()
    if configured_model_path.name != REALESRGAN_WDN_MODEL_FILENAME:
        logger.warning(
            "Ignoring non-WDN Real-ESRGAN model path %s; using %s",
            configured_model_path,
            default_model_path,
        )
        model_path = default_model_path
    else:
        model_path = configured_model_path
    gpu_id = _int_config_or_env(config, "realesrgan_cuda_gpu_id", "REALESRGAN_CUDA_GPU_ID", 0, minimum=0)
    timeout = _int_config_or_env(
        config,
        "realesrgan_cuda_timeout_seconds",
        "REALESRGAN_CUDA_TIMEOUT_SECONDS",
        300,
    )
    runner_path = Path(__file__).resolve().parent / "realesrgan_cuda_runner.py"

    if not python_path.exists():
        raise RuntimeError(f"Real-ESRGAN CUDA Python not found: {python_path}")
    if not model_path.exists():
        raise RuntimeError(f"Real-ESRGAN CUDA model not found: {model_path}")
    if explicit_site_packages is not None and not site_packages.exists():
        raise RuntimeError(f"Real-ESRGAN CUDA site-packages path not found: {site_packages}")
    if not runner_path.exists():
        raise RuntimeError(f"Real-ESRGAN CUDA runner not found: {runner_path}")

    with TemporaryDirectory(prefix="2pptx-realesrgan-cuda-") as tmp_dir:
        input_path = Path(tmp_dir) / "input.png"
        output_path = Path(tmp_dir) / "output.png"
        image.convert("RGB").save(input_path, format="PNG")
        tile_candidates = [REALESRGAN_WDN_TILE]
        if REALESRGAN_WDN_TILE > 256:
            tile_candidates.append(256)
        for attempt_index, tile_value in enumerate(tile_candidates):
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                pass
            command = [
                str(python_path),
                str(runner_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--model",
                REALESRGAN_WDN_MODEL_NAME,
                "--model-path",
                str(model_path),
                "--outscale",
                str(scale),
                "--tile",
                str(tile_value),
                "--gpu-id",
                str(gpu_id),
            ]
            if site_packages.exists():
                command.extend(["--site-packages", str(site_packages)])
            completed = subprocess.run(
                command,
                cwd=str(runner_path.parent),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            detail = "\n".join(
                part for part in ((completed.stderr or "").strip(), (completed.stdout or "").strip()) if part
            )
            if completed.returncode == 0:
                break
            detail_lower = detail.lower()
            can_retry_smaller_tile = (
                attempt_index + 1 < len(tile_candidates)
                and ("output_tile" in detail_lower or "out of memory" in detail_lower)
            )
            if can_retry_smaller_tile:
                logger.warning(
                    "Real-ESRGAN CUDA failed with tile=%s; retrying with tile=%s: %s",
                    tile_value,
                    tile_candidates[attempt_index + 1],
                    detail,
                )
                continue
            raise RuntimeError(f"Real-ESRGAN CUDA failed with exit code {completed.returncode}: {detail}")
        if not output_path.exists():
            raise RuntimeError("Real-ESRGAN CUDA did not produce an output image")
        upscaled = Image.open(output_path).convert("RGB").copy()
    final_image = _resize_image(upscaled, target_size)
    logger.info(
        "Real-ESRGAN CUDA super-resolution finished: model=%s source=%sx%s scale=%sx raw=%sx%s target=%sx%s",
        REALESRGAN_WDN_MODEL_NAME,
        image.size[0],
        image.size[1],
        scale,
        upscaled.size[0],
        upscaled.size[1],
        target_size[0],
        target_size[1],
    )
    return final_image


def upscale_ai_image_to_4k(
    image: Image.Image,
    source_image: Image.Image,
    config: dict[str, Any],
    local_upscale_runner=None,
) -> Image.Image:
    def run_upscale():
        target_size = _target_4k_size_for_image(source_image)
        backend = _resolve_4k_upscaler_backend(config)
        if backend == "upscayl":
            return _upscale_image_with_upscayl(image, target_size, config)
        if backend == "realesrgan_cuda":
            return _upscale_image_with_realesrgan_cuda(image, target_size, config)
        raise RuntimeError(f"Unsupported HD 4K upscaler backend: {backend}")

    if local_upscale_runner:
        return local_upscale_runner(run_upscale)
    return run_upscale()


def _image_from_payload(payload: dict[str, Any], *, timeout: int) -> Image.Image:
    data = payload.get("data") or []
    if not data or not isinstance(data[0], dict):
        raise RuntimeError("Image edits response did not contain an image")
    result = data[0]
    if result.get("b64_json"):
        content = base64.b64decode(result["b64_json"])
    elif result.get("url"):
        response = requests.get(result["url"], timeout=timeout)
        _raise_for_status_with_body(response)
        content = response.content
    else:
        raise RuntimeError("Image edits response did not include b64_json or url")
    with Image.open(BytesIO(content)) as image:
        return image.convert("RGB")


def _response_body_excerpt(response: Any, limit: int = 800) -> str:
    text = str(getattr(response, "text", "") or "")
    if not text:
        content = getattr(response, "content", b"") or b""
        if isinstance(content, bytes):
            text = content.decode("utf-8", errors="replace")
        else:
            text = str(content)
    text = " ".join(text.strip().split())
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def _raise_for_status_with_body(response: Any) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        exc_response = getattr(exc, "response", None) or response
        status_code = getattr(exc_response, "status_code", None)
        url = str(getattr(exc_response, "url", "") or getattr(response, "url", "") or "")
        body = _response_body_excerpt(exc_response)
        detail_parts = []
        if status_code:
            detail_parts.append(f"HTTP {status_code}")
        if url:
            detail_parts.append(url)
        if body:
            detail_parts.append(body)
        detail = " - ".join(detail_parts) or str(exc)
        raise RuntimeError(detail) from exc


def _merge_usage_output(usage_output: dict[str, Any] | None, local_usage: dict[str, Any]) -> None:
    if usage_output is None:
        return
    lock = _USAGE_LOCKS.setdefault(id(usage_output), threading.Lock())
    with lock:
        usage_output["pages"] = int(usage_output.get("pages") or 0) + int(local_usage.get("pages") or 0)
        usage_output["attempts"] = int(usage_output.get("attempts") or 0) + int(local_usage.get("attempts") or 0)
        usage_output["retry_attempts"] = int(usage_output.get("retry_attempts") or 0) + int(local_usage.get("retry_attempts") or 0)


def _image_edits_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("AI_REMOVAL_BASE_URL must be an absolute HTTP(S) URL")
    path = parts.path.rstrip("/") or "/v1"
    if not path.endswith("/images/edits"):
        if "/images/" in path:
            raise ValueError("Set AI_REMOVAL_BASE_URL to the API base URL or the images/edits endpoint")
        path += "/images/edits"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _submit_image_edit(
    url: str, image: Image.Image, *, model: str, prompt: str, size: str, api_key: str, timeout: int,
) -> Image.Image:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    buffer.seek(0)
    response = requests.post(
        url,
        data={
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": "1",
        },
        files={"image": ("image.png", buffer, "image/png")},
        allow_redirects=False,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    _raise_for_status_with_body(response)
    if 300 <= response.status_code < 400:
        raise RuntimeError(f"Image edits endpoint returned HTTP {response.status_code}; configure the final API base URL")
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(str(payload["error"]))
    return _image_from_payload(payload, timeout=timeout)


def submit_ai_image_removal(
    image: Image.Image,
    mode: str,
    config: dict[str, Any],
    usage_output: dict[str, Any] | None = None,
    local_upscale_runner=None,
) -> Image.Image:
    """Submit one page to a standard OpenAI-compatible image API and return the cleaned image."""

    if not config or not bool(config.get("enabled", True)):
        raise RuntimeError("AI image removal is disabled")
    api_key = str(config.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("AI image removal API key is missing")
    model = str(config.get("model") or "").strip()
    if not model:
        raise ValueError("AI image removal requires an image edit model ID")
    url = _image_edits_url(str(config.get("base_url") or DEFAULT_BASE_URL).strip())

    use_local_4k_upscale = mode == "hd_4k"
    prompt = str(config.get("prompt_template") or DEFAULT_PROMPT).strip()
    timeout = int(config.get("timeout_seconds") or 150)
    retry_value = config.get("retry_count")
    retry_count = max(0, min(3, int(retry_value if retry_value is not None else 1)))
    reference_max_long_edge = int(config.get("normal_max_long_edge") or 2048)
    reference_image = _reference_image_for_request(image, reference_max_long_edge)
    if reference_image.size != image.size:
        logger.info(
            "AI image removal reference image resized before upload: source=%sx%s upload=%sx%s max_long_edge=%s",
            image.size[0],
            image.size[1],
            reference_image.size[0],
            reference_image.size[1],
            reference_max_long_edge,
        )
    started = time.perf_counter()
    max_attempts = retry_count + 1
    for attempts in range(1, max_attempts + 1):
        try:
            generated = _submit_image_edit(
                url, reference_image, model=model, prompt=prompt,
                size=_openai_compatible_size_for_image(config), api_key=api_key, timeout=timeout,
            )
            _validate_returned_aspect_ratio(image, generated)
            break
        except Exception as exc:
            if attempts == max_attempts or not _is_retryable_provider_error(exc):
                raise
            delay = _provider_retry_delay_seconds(attempts)
            logger.warning("Image edits attempt %s/%s failed, retrying in %ss: %s", attempts, max_attempts, delay, exc)
            time.sleep(delay)

    local_usage = {
        "pages": 1,
        "attempts": attempts,
        "retry_attempts": max(0, attempts - 1),
    }
    _merge_usage_output(usage_output, local_usage)
    if use_local_4k_upscale:
        generated = upscale_ai_image_to_4k(
            generated,
            image,
            config,
            local_upscale_runner=local_upscale_runner,
        )
    logger.info(
        "AI image removal succeeded: mode=%s source=%sx%s output=%sx%s seconds=%.2f",
        mode,
        image.size[0],
        image.size[1],
        generated.size[0],
        generated.size[1],
        time.perf_counter() - started,
    )
    return generated
