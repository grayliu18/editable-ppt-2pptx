"""
LLM-assisted OCR textbox merge decisions using an OpenAI-compatible API.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_MERGE_MODE = "candidate_llm"
MERGE_MODES = {"candidate_llm", "full_page_llm", "full_page_vision_llm", "disabled"}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class OpenAITextboxMergeDecider:
    """Return LLM-approved line groups for conservative OCR merge candidates."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        vision_model: str | None = None,
        timeout_seconds: float = 20.0,
        max_tokens: int = 1200,
        temperature: float = 0.3,
        session: Any | None = None,
        raise_on_error: bool = False,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.vision_model = str(vision_model or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.session = session
        self.raise_on_error = raise_on_error
        self._thread_local = threading.local()
        self.request_count = 0
        self.candidate_count = 0
        self.merge_group_count = 0
        self.error_count = 0
        self.total_seconds = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.prompt_cache_hit_tokens = 0
        self.prompt_cache_miss_tokens = 0
        self.reasoning_tokens = 0
        self._stats_lock = threading.Lock()

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _request_session(self):
        if self.session is not None:
            return self.session
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def _record_usage(self, payload: dict) -> None:
        usage = _usage_from_response(payload)
        with self._stats_lock:
            self.prompt_tokens += usage["prompt_tokens"]
            self.completion_tokens += usage["completion_tokens"]
            self.total_tokens += usage["total_tokens"]
            self.prompt_cache_hit_tokens += usage["prompt_cache_hit_tokens"]
            self.prompt_cache_miss_tokens += usage["prompt_cache_miss_tokens"]
            self.reasoning_tokens += usage["reasoning_tokens"]

    def usage_snapshot(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
                "prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
                "reasoning_tokens": self.reasoning_tokens,
            }

    def __call__(self, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []

        with self._stats_lock:
            self.candidate_count += len(candidates)
        started = time.perf_counter()
        try:
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _system_prompt()},
                    {"role": "user", "content": _user_prompt(candidates)},
                ],
                "stream": False,
                "response_format": {"type": "json_object"},
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }
            response = self._request_session().post(
                self.chat_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=self.timeout_seconds,
            )
            with self._stats_lock:
                self.request_count += 1
            response.raise_for_status()
            payload = response.json()
            self._record_usage(payload)
            decisions = _parse_response_json(payload)
            with self._stats_lock:
                self.merge_group_count += len(decisions)
            return decisions
        except Exception as exc:
            with self._stats_lock:
                self.error_count += 1
            if self.raise_on_error:
                raise
            logger.warning("LLM textbox merge decision failed; keeping rule-based merge result: %s", exc)
            return []
        finally:
            with self._stats_lock:
                self.total_seconds += time.perf_counter() - started

    def _decide_page_groups(
        self,
        page_payload: dict,
        *,
        model: str,
        system_prompt: str,
        user_content: str | list[dict],
        failure_label: str,
        raise_on_error: bool | None = None,
    ) -> list[dict]:
        lines = page_payload.get("lines") if isinstance(page_payload, dict) else None
        if not isinstance(lines, list) or len(lines) < 2:
            return []

        with self._stats_lock:
            self.candidate_count += len(lines)
        started = time.perf_counter()
        try:
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
                "response_format": {"type": "json_object"},
                "max_tokens": max(self.max_tokens, 2000),
                "temperature": self.temperature,
            }
            response = self._request_session().post(
                self.chat_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=self.timeout_seconds,
            )
            with self._stats_lock:
                self.request_count += 1
            response.raise_for_status()
            payload = response.json()
            self._record_usage(payload)
            decisions = _parse_full_page_response_json(payload)
            with self._stats_lock:
                self.merge_group_count += len(decisions)
            return decisions
        except Exception as exc:
            with self._stats_lock:
                self.error_count += 1
            should_raise = self.raise_on_error if raise_on_error is None else raise_on_error
            if should_raise:
                raise
            logger.warning("%s failed; keeping previous merge result: %s", failure_label, exc)
            return []
        finally:
            with self._stats_lock:
                self.total_seconds += time.perf_counter() - started

    def decide_page_groups(self, page_payload: dict) -> list[dict]:
        return self._decide_page_groups(
            page_payload,
            model=self.model,
            system_prompt=_full_page_system_prompt(),
            user_content=_full_page_user_prompt(page_payload),
            failure_label="LLM full-page textbox grouping",
        )

    def decide_page_groups_with_image(self, page_payload: dict, image_data_url: str) -> list[dict]:
        if not self.vision_model:
            raise ValueError("This textbox merge provider has no vision model configured")
        if not str(image_data_url or "").startswith("data:image/jpeg;base64,"):
            raise ValueError("Vision textbox merge requires an inline JPEG data URL")
        try:
            return self._decide_page_groups(
                page_payload,
                model=self.vision_model,
                system_prompt=_full_page_vision_system_prompt(),
                user_content=_full_page_vision_user_content(page_payload, image_data_url),
                failure_label="LLM full-page vision textbox grouping",
                raise_on_error=True,
            )
        except Exception:
            if self.raise_on_error:
                raise
            logger.warning("Vision textbox merge failed; falling back to text-only full-page grouping")
            return [
                dict(decision, _vision_fallback=True)
                for decision in self.decide_page_groups(page_payload)
            ]


class FailoverTextboxMergeDecider:
    """Use one ordered endpoint pool for both merge modes."""

    _USAGE_FIELDS = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "reasoning_tokens",
    )

    def __init__(self, providers: list[tuple[OpenAITextboxMergeDecider, int]]):
        self.providers = providers
        self.candidate_count = 0
        self._stats_lock = threading.Lock()

    @property
    def request_count(self) -> int:
        return sum(provider.request_count for provider, _ in self.providers)

    @property
    def merge_group_count(self) -> int:
        return sum(provider.merge_group_count for provider, _ in self.providers)

    @property
    def error_count(self) -> int:
        return sum(provider.error_count for provider, _ in self.providers)

    @property
    def total_seconds(self) -> float:
        return sum(provider.total_seconds for provider, _ in self.providers)

    def usage_snapshot(self) -> dict[str, int]:
        return {
            field: sum(provider.usage_snapshot()[field] for provider, _ in self.providers)
            for field in self._USAGE_FIELDS
        }

    def _run(
        self,
        method_name: str,
        *args: Any,
        providers: list[tuple[OpenAITextboxMergeDecider, int]] | None = None,
    ) -> tuple[bool, list[dict]]:
        errors: list[str] = []
        selected_providers = providers if providers is not None else self.providers
        for provider, retry_count in selected_providers:
            for attempt in range(retry_count + 1):
                try:
                    method = getattr(provider, method_name)
                    return True, method(*args)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{provider.base_url} attempt {attempt + 1}: {exc}")
                    logger.warning(
                        "LLM textbox merge endpoint failed; trying next attempt: url=%s attempt=%s/%s error=%s",
                        provider.base_url,
                        attempt + 1,
                        retry_count + 1,
                        exc,
                    )
        if errors:
            logger.warning("All LLM textbox merge endpoints failed; keeping previous merge result: %s", "; ".join(errors))
        return False, []

    def __call__(self, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []
        with self._stats_lock:
            self.candidate_count += len(candidates)
        return self._run("__call__", candidates)[1]

    def decide_page_groups(self, page_payload: dict) -> list[dict]:
        lines = page_payload.get("lines") if isinstance(page_payload, dict) else None
        if not isinstance(lines, list) or len(lines) < 2:
            return []
        with self._stats_lock:
            self.candidate_count += len(lines)
        return self._run("decide_page_groups", page_payload)[1]

    def decide_page_groups_with_image(self, page_payload: dict, image_data_url: str) -> list[dict]:
        lines = page_payload.get("lines") if isinstance(page_payload, dict) else None
        if not isinstance(lines, list) or len(lines) < 2:
            return []
        with self._stats_lock:
            self.candidate_count += len(lines)

        vision_providers = [
            (provider, retry_count)
            for provider, retry_count in self.providers
            if provider.vision_model
        ]
        succeeded, decisions = self._run(
            "decide_page_groups_with_image",
            page_payload,
            image_data_url,
            providers=vision_providers,
        )
        if succeeded:
            return decisions

        logger.warning("Vision textbox merge failed or is not configured; falling back to text-only full-page grouping")
        text_decisions = self._run("decide_page_groups", page_payload)[1]
        return [dict(decision, _vision_fallback=True) for decision in text_decisions]


def _config_value(config: dict | None, key: str) -> str | None:
    if not config:
        return None
    value = config.get(key)
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _usage_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _usage_from_response(payload: dict) -> dict[str, int]:
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
            "reasoning_tokens": 0,
        }

    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}

    return {
        "prompt_tokens": _usage_int(usage.get("prompt_tokens")),
        "completion_tokens": _usage_int(usage.get("completion_tokens")),
        "total_tokens": _usage_int(usage.get("total_tokens")),
        "prompt_cache_hit_tokens": _usage_int(usage.get("prompt_cache_hit_tokens")),
        "prompt_cache_miss_tokens": _usage_int(usage.get("prompt_cache_miss_tokens")),
        "reasoning_tokens": _usage_int(details.get("reasoning_tokens")),
    }


def get_llm_merge_decider(config: dict | None = None) -> OpenAITextboxMergeDecider | FailoverTextboxMergeDecider | None:
    mode = _config_value(config, "merge_mode") or DEFAULT_MERGE_MODE
    if mode in {"disabled", "rule_only"}:
        return None

    raw_providers = config.get("providers") if isinstance(config, dict) else None
    configured_providers = [
        provider
        for provider in (raw_providers or [])
        if isinstance(provider, dict)
        and provider.get("enabled") is not False
        and str(provider.get("api_key") or "").strip()
    ]
    configured_api_key = _config_value(config, "api_key")
    enabled_by_config = bool(configured_api_key or configured_providers)
    if not enabled_by_config and not _env_flag("OCR_TEXTBOX_MERGE_LLM_ENABLED", default=False):
        return None

    if configured_providers:
        default_timeout = float(_config_value(config, "timeout_seconds") or 20.0)
        default_retry = max(0, min(3, int(_config_value(config, "retry_count") or 0)))
        deciders: list[tuple[OpenAITextboxMergeDecider, int]] = []
        for provider in configured_providers:
            retry_count = max(0, min(3, int(provider.get("retry_count", default_retry))))
            deciders.append(
                (
                    OpenAITextboxMergeDecider(
                        api_key=str(provider["api_key"]).strip(),
                        base_url=str(provider.get("base_url") or DEFAULT_BASE_URL).strip(),
                        model=str(provider.get("model") or DEFAULT_MODEL).strip(),
                        vision_model=str(provider.get("vision_model") or "").strip() or None,
                        timeout_seconds=float(provider.get("timeout_seconds") or default_timeout),
                        max_tokens=_env_int("OCR_TEXTBOX_MERGE_LLM_MAX_TOKENS", 1200),
                        temperature=_env_float("OCR_TEXTBOX_MERGE_LLM_TEMPERATURE", 0.3),
                        raise_on_error=True,
                    ),
                    retry_count,
                )
            )
        return FailoverTextboxMergeDecider(deciders)

    api_key = (
        configured_api_key
        or os.getenv("OCR_TEXTBOX_MERGE_LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not api_key:
        logger.warning("OCR textbox merge LLM is enabled but no API key is configured")
        return None

    return OpenAITextboxMergeDecider(
        api_key=api_key,
        base_url=(
            _config_value(config, "base_url")
            or os.getenv("OCR_TEXTBOX_MERGE_LLM_BASE_URL", DEFAULT_BASE_URL)
        ),
        model=(
            _config_value(config, "model")
            or os.getenv("OCR_TEXTBOX_MERGE_LLM_MODEL", DEFAULT_MODEL)
        ),
        vision_model=(
            _config_value(config, "vision_model")
            or os.getenv("OCR_TEXTBOX_MERGE_LLM_VISION_MODEL")
        ),
        timeout_seconds=_env_float("OCR_TEXTBOX_MERGE_LLM_TIMEOUT_SECONDS", 20.0),
        max_tokens=_env_int("OCR_TEXTBOX_MERGE_LLM_MAX_TOKENS", 1200),
        temperature=_env_float("OCR_TEXTBOX_MERGE_LLM_TEMPERATURE", 0.3),
    )


def _system_prompt() -> str:
    return """
You are an OCR textbox merge judge for PowerPoint export.
You must output only valid JSON.

Task:
Given candidate OCR lines that are already in the same local visual area, decide which consecutive lines should be merged into one editable PowerPoint textbox.

Rules:
- Only use the provided line ids.
- Only merge consecutive line ids from the same candidate.
- Use layout_label, layout_order, and layout_box as visual context; lines in one candidate are already from the same local layout area.
- Merge wrapped sentences, wrapped explanatory labels, and parenthetical examples that continue the same phrase.
- Merge a short heading with following explanatory lines when they share the same local callout, diagram note, or table cell.
- Merge a step heading with its following explanatory lines when they form one step; keep different steps as separate merge groups.
- Merge all consecutive lines of one chat/message paragraph when they form a single paragraph, even if the paragraph spans many lines.
- Merge bilingual table-cell labels such as a Chinese name followed by its parenthetical English translation.
- When a parenthetical example immediately follows wrapped explanatory lines, keep the example in the same merge group.
- For short diagram labels, merge subject/context lines with the following predicate/result line when they describe one action.
- Keep separate slide titles, independent diagram node labels, different table cells, bullet/list items, or unrelated short labels split.
- Do not rewrite, translate, normalize, or correct any text.

EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-1", "line_ids": ["line-1", "line-2"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-cn-1",
  "lines": [
    {"id": "line-1", "text": "\u5c06\u68c0\u7d22\u5230\u7684\u5757\u4f5c\u4e3a\u4e0a\u4e0b"},
    {"id": "line-2", "text": "\u6587\u589e\u5f3aPrompt,LLM"},
    {"id": "line-3", "text": "\u751f\u6210\u9644\u5e26\u5f15\u7528\u7684\u56de\u7b54\u3002"}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-cn-1", "line_ids": ["line-1", "line-2", "line-3"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-cn-2",
  "lines": [
    {"id": "line-1", "text": "\u63a5\u6536Query,\u57fa\u4e8eTF-IDF"},
    {"id": "line-2", "text": "/BM25\u7b97\u6cd5\u5339\u914d\u5173\u952e\u8bcd"},
    {"id": "line-3", "text": "(\u5982Alexander\u548c"},
    {"id": "line-4", "text": "Diogenes)\u3002"}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-cn-2", "line_ids": ["line-1", "line-2", "line-3", "line-4"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-callout-1",
  "layout_label": "image",
  "lines": [
    {"id": "line-1", "text": "\u672f\u8bed\u6b67\u4e49"},
    {"id": "line-2", "text": "As index grows, Fluid means liquid in"},
    {"id": "line-3", "text": "general text, but liquid/gas in physics."}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-callout-1", "line_ids": ["line-1", "line-2", "line-3"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-step-1",
  "lines": [
    {"id": "line-1", "text": "\u7b2c\u4e00\u6b65:AI\u521d\u7b5b"},
    {"id": "line-2", "text": "\u7528AI\u5feb\u901f\u5b9a\u4f4d\u60c5\u7eea\u7c7b\u522b\u3001\u63d0\u53d6\u5371\u673a\u8bcd,"},
    {"id": "line-3", "text": "\u533a\u5206\u201c\u666e\u901a\u70e6\u607c\u201d\u548c\u201c\u5371\u673a\u4fe1\u53f7\u201d"},
    {"id": "line-4", "text": "\u7b2c\u4e8c\u6b65:\u4eba\u5de5\u590d\u6838"},
    {"id": "line-5", "text": "\u7ed3\u5408\u540c\u5b66\u7684\u65e5\u5e38\u8868\u73b0\u3001\u4e0a\u4e0b\u6587\u8bed\u5883\u4fee"},
    {"id": "line-6", "text": "\u6b63AI\u7684\u8bef\u5224\u3002\u8fd9\u4e00\u6b65\u6bd4AI\u5206\u6790\u66f4\u91cd\u8981!"}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-step-1", "line_ids": ["line-1", "line-2", "line-3"]},
    {"candidate_id": "cand-step-1", "line_ids": ["line-4", "line-5", "line-6"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-message-1",
  "lines": [
    {"id": "line-1", "text": "\u5929\u662f\u7070\u7684,\u98ce\u662f\u51b7\u7684,\u505a\u4ec0\u4e48\u90fd\u63d0\u4e0d\u8d77"},
    {"id": "line-2", "text": "\u52b2,\u8fde\u4ee5\u524d\u559c\u6b22\u7684\u4e8b\u60c5,\u73b0\u5728\u4e5f\u89c9\u5f97\u6ca1"},
    {"id": "line-3", "text": "\u4ec0\u4e48\u610f\u601d\u3002\u665a\u4e0a\u603b\u662f\u7741\u7740\u773c\u775b\u5230\u5929\u4eae,"}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-message-1", "line_ids": ["line-1", "line-2", "line-3"]}
  ]
}

EXAMPLE INPUT:
{
  "candidate_id": "cand-table-1",
  "layout_label": "table",
  "lines": [
    {"id": "line-1", "text": "\u68c0\u7d22\u8fc7\u6ee4"},
    {"id": "line-2", "text": "(Retrieval"},
    {"id": "line-3", "text": "Filtering)"}
  ]
}
EXAMPLE JSON OUTPUT:
{
  "merge_groups": [
    {"candidate_id": "cand-table-1", "line_ids": ["line-1", "line-2", "line-3"]}
  ]
}
""".strip()


def _user_prompt(candidates: list[dict]) -> str:
    payload = {
        "instruction": "Return JSON with merge_groups only. Omit singleton lines.",
        "candidates": candidates,
    }
    return "Candidate OCR lines as JSON:\n" + json.dumps(payload, ensure_ascii=False)


def _full_page_system_prompt() -> str:
    return """
You are a whole-page OCR textbox grouping judge for PowerPoint export.
You must output only valid JSON.

Task:
Given every OCR text line on one slide page, decide which lines should be merged into the same editable PowerPoint textbox.

Rules:
- Return JSON with a top-level "groups" array only.
- Each group must contain "ids", "reason", and "confidence".
- Only use ids from the provided lines.
- Omit singleton lines.
- Merge wrapped sentences, wrapped labels, wrapped slide title lines in the same title/doc_title layout block, card titles with their own body text, step headings with their own explanation, table-cell translations, and long chat/message paragraphs.
- Preserve independent slide titles, page numbers, watermarks, independent cards, independent bullets, independent diagram node labels, and unrelated neighboring labels.
- It is OK to merge lines that have different font size, color, or boldness when they are one semantic textbox; the exporter will preserve rich text runs.
- Use x/y/width/height, visual_order, layout_label, layout_order, and style fields as visual evidence.
- Prefer fewer, coherent textboxes only when the lines clearly belong together.
- Do not rewrite, translate, normalize, or correct any text.

EXAMPLE JSON OUTPUT:
{
  "groups": [
    {
      "ids": ["line-2", "line-3", "line-4"],
      "reason": "same card title and wrapped body",
      "confidence": 0.91
    }
  ]
}
""".strip()


def _full_page_user_prompt(page_payload: dict) -> str:
    payload = {
        "instruction": "Return JSON with groups only. Omit singleton lines.",
        "page": page_payload,
    }
    return "Whole-page OCR lines as JSON:\n" + json.dumps(payload, ensure_ascii=False)


def _full_page_vision_system_prompt() -> str:
    return """
You are a precision-first multimodal OCR textbox grouping judge for PowerPoint export.
You must output only valid JSON.

Inputs:
1. The original slide page image before text removal.
2. OCR lines with ids, text, exact coordinates, styles, layout regions, and visual order.

The OCR JSON is the source of truth for ids, text, and exact coordinates.
Use the image only as additional visual evidence for text containers, cards, columns, table cells, chat bubbles, dividers, arrows, backgrounds, indentation, and alignment.

Primary goal:
Avoid incorrect merges. Missing a possible merge is better than merging unrelated text.

Rules:
- Return JSON with a top-level "groups" array only.
- Every group must contain "ids", "merge_kind", "reason", and numeric "confidence".
- Only use ids from the provided OCR lines and omit singleton lines.
- The image may contain text that has no provided line id. Ignore that text.
- Merge lines only when they clearly belong to the same original visual textbox or the same continuously wrapped text block.
- Semantic relatedness alone is not sufficient evidence for merging.
- Never merge across different cards, columns, table cells, chat bubbles, background shapes, dividers, bullets, diagram nodes, or alignment groups.
- Keep headings separate from body text, except a step heading may merge with its own directly attached explanation when the image clearly shows one step block.
- Allowed merge_kind values are: wrapped_paragraph, wrapped_title, wrapped_label, step_block, table_cell_translation, chat_message.
- Do not rewrite, translate, normalize, correct, or return replacement text.
- If uncertain, omit the group.

EXAMPLE JSON OUTPUT:
{
  "groups": [
    {
      "ids": ["line-2", "line-3", "line-4"],
      "merge_kind": "wrapped_paragraph",
      "reason": "same visual text container and continuous wrapped sentence",
      "confidence": 0.91
    }
  ]
}
""".strip()


def _full_page_vision_user_content(page_payload: dict, image_data_url: str) -> list[dict]:
    payload = {
        "instruction": "Use the image as visual evidence and return JSON with groups only. Omit singleton lines.",
        "page": page_payload,
    }
    return [
        {
            "type": "text",
            "text": "Whole-page OCR lines as JSON:\n" + json.dumps(payload, ensure_ascii=False),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_data_url,
                "detail": "low",
            },
        },
    ]


def _parse_response_json(payload: dict) -> list[dict]:
    content = (
        ((payload.get("choices") or [{}])[0].get("message") or {}).get("content")
        if isinstance(payload, dict)
        else None
    )
    if not content:
        return []

    parsed = json.loads(str(content).strip())
    merge_groups = parsed.get("merge_groups", [])
    if not isinstance(merge_groups, list):
        return []

    decisions: list[dict] = []
    for group in merge_groups:
        if not isinstance(group, dict):
            continue
        candidate_id = group.get("candidate_id")
        line_ids = group.get("line_ids")
        if not isinstance(candidate_id, str) or not isinstance(line_ids, list):
            continue
        decisions.append(
            {
                "candidate_id": candidate_id,
                "line_ids": [line_id for line_id in line_ids if isinstance(line_id, str)],
            }
        )
    return decisions


def _parse_full_page_response_json(payload: dict) -> list[dict]:
    content = (
        ((payload.get("choices") or [{}])[0].get("message") or {}).get("content")
        if isinstance(payload, dict)
        else None
    )
    if not content:
        return []

    parsed = json.loads(str(content).strip())
    groups = parsed.get("groups", [])
    if not isinstance(groups, list):
        return []

    decisions: list[dict] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        ids = group.get("ids")
        if not isinstance(ids, list):
            ids = group.get("line_ids")
        if not isinstance(ids, list):
            continue
        line_ids = [line_id for line_id in ids if isinstance(line_id, str)]
        if len(line_ids) < 2:
            continue
        confidence = group.get("confidence")
        if isinstance(confidence, (int, float)):
            normalized_confidence = float(confidence)
        else:
            normalized_confidence = None
        reason = group.get("reason")
        merge_kind = group.get("merge_kind")
        decision = {
            "ids": line_ids,
            "reason": reason if isinstance(reason, str) else "",
            "confidence": normalized_confidence,
        }
        if isinstance(merge_kind, str):
            decision["merge_kind"] = merge_kind
        decisions.append(decision)
    return decisions
