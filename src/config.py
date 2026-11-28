"""Standalone configuration loader for 2pptx."""

from __future__ import annotations

import os
from pathlib import Path


def _load_env_file(path: Path, *, overwrite: bool = False) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if overwrite or key not in os.environ:
            os.environ[key] = val.strip()


_REPO_ROOT = Path(__file__).resolve().parent.parent
_load_env_file(_REPO_ROOT / ".env")

# Local IOPaint service
IOPAINT_API_URL = os.getenv("IOPAINT_API_URL", "http://127.0.0.1:8080/api/v1/inpaint")

# OCR settings
MIN_OCR_SCORE = float(os.getenv("MIN_OCR_SCORE", "0.7"))
OCR_MODEL_VERSION = os.getenv("OCR_MODEL_VERSION", "PP-OCRv6").strip()
OCR_RECALL_ENABLED = os.getenv("OCR_RECALL_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
OCR_RECALL_MAX_CROPS_PER_PAGE = int(os.getenv("OCR_RECALL_MAX_CROPS_PER_PAGE", "2") or "2")
OCR_RECALL_MIN_SCORE = float(os.getenv("OCR_RECALL_MIN_SCORE", "0.55") or "0.55")
PIL_MAX_IMAGE_PIXELS = int(os.getenv("PIL_MAX_IMAGE_PIXELS", "400000000"))
