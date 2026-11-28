from pathlib import Path
import sys
import threading


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import llm_textbox_merge
from llm_textbox_merge import (
    FailoverTextboxMergeDecider,
    OpenAITextboxMergeDecider,
    _system_prompt,
    get_llm_merge_decider,
)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, url, *, headers, json, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"merge_groups":[{"candidate_id":"cand-1",'
                                '"line_ids":["line-1","line-2"]}]}'
                            )
                        }
                    }
                ]
            }
        )


def test_openai_decider_uses_openai_compatible_json_request():
    session = FakeSession()
    decider = OpenAITextboxMergeDecider(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        timeout_seconds=9,
        session=session,
    )

    decisions = decider(
        [
            {
                "candidate_id": "cand-1",
                "lines": [
                    {"id": "line-1", "text": "A"},
                    {"id": "line-2", "text": "B"},
                ],
            }
        ]
    )

    assert decisions == [{"candidate_id": "cand-1", "line_ids": ["line-1", "line-2"]}]
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://api.openai.com/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["json"]["model"] == "gpt-4o-mini"
    assert call["json"]["temperature"] == 0.3
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert call["json"]["stream"] is False
    assert call["timeout"] == 9
    assert "json" in call["json"]["messages"][0]["content"].lower()


def test_openai_decider_can_request_full_page_groups():
    class FullPageSession(FakeSession):
        def post(self, url, *, headers, json, timeout):
            self.calls.append(
                {
                    "url": url,
                    "headers": headers,
                    "json": json,
                    "timeout": timeout,
                }
            )
            return FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"groups":[{"ids":["line-1","line-2","line-3"],'
                                    '"reason":"same card","confidence":0.91}]}'
                                )
                            }
                        }
                    ]
                }
            )

    session = FullPageSession()
    decider = OpenAITextboxMergeDecider(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        timeout_seconds=9,
        session=session,
    )

    decisions = decider.decide_page_groups(
        {
            "page_width": 1280,
            "page_height": 720,
            "lines": [
                {"id": "line-1", "text": "Heading", "x": 100, "y": 100},
                {"id": "line-2", "text": "Body line one", "x": 100, "y": 150},
                {"id": "line-3", "text": "Body line two", "x": 100, "y": 190},
            ],
        }
    )

    assert decisions == [
        {
            "ids": ["line-1", "line-2", "line-3"],
            "reason": "same card",
            "confidence": 0.91,
        }
    ]
    call = session.calls[0]
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert "whole-page" in call["json"]["messages"][0]["content"]
    assert "lines" in call["json"]["messages"][1]["content"]


def test_openai_decider_can_request_full_page_groups_with_low_detail_image():
    class VisionSession(FakeSession):
        def post(self, url, *, headers, json, timeout):
            self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"groups":[{"ids":["line-1","line-2"],'
                                    '"merge_kind":"wrapped_paragraph","reason":"same block",'
                                    '"confidence":0.92}]}'
                                )
                            }
                        }
                    ]
                }
            )

    session = VisionSession()
    decider = OpenAITextboxMergeDecider(
        api_key="test-key",
        model="gpt-4o-mini",
        vision_model="gpt-4o",
        session=session,
    )
    decisions = decider.decide_page_groups_with_image(
        {
            "page_width": 1280,
            "page_height": 720,
            "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
        },
        "data:image/jpeg;base64,ZmFrZQ==",
    )

    assert decisions == [
        {
            "ids": ["line-1", "line-2"],
            "merge_kind": "wrapped_paragraph",
            "reason": "same block",
            "confidence": 0.92,
        }
    ]
    call = session.calls[0]
    assert call["json"]["model"] == "gpt-4o"
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert "precision-first" in call["json"]["messages"][0]["content"]
    user_content = call["json"]["messages"][1]["content"]
    assert user_content[0]["type"] == "text"
    assert "lines" in user_content[0]["text"]
    assert user_content[1] == {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64,ZmFrZQ==",
            "detail": "low",
        },
    }


def test_single_vision_decider_falls_back_to_text_only_after_request_error():
    class VisionThenTextSession(FakeSession):
        def post(self, url, *, headers, json, timeout):
            self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            if json["model"] == "gpt-4o":
                raise RuntimeError("vision unavailable")
            return FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"groups":[{"ids":["line-1","line-2"],'
                                    '"reason":"wrapped","confidence":0.9}]}'
                                )
                            }
                        }
                    ]
                }
            )

    session = VisionThenTextSession()
    decider = OpenAITextboxMergeDecider(
        api_key="test-key",
        model="gpt-4o-mini",
        vision_model="gpt-4o",
        session=session,
    )

    decisions = decider.decide_page_groups_with_image(
        {
            "page_width": 1280,
            "page_height": 720,
            "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
        },
        "data:image/jpeg;base64,ZmFrZQ==",
    )

    assert decisions == [
        {
            "ids": ["line-1", "line-2"],
            "reason": "wrapped",
            "confidence": 0.9,
            "_vision_fallback": True,
        }
    ]
    assert [call["json"]["model"] for call in session.calls] == [
        "gpt-4o",
        "gpt-4o-mini",
    ]


def test_full_page_prompt_allows_wrapped_slide_title_lines():
    prompt = llm_textbox_merge._full_page_system_prompt()

    assert "wrapped slide title lines" in prompt
    assert "same title/doc_title layout block" in prompt
    assert "independent slide titles" in prompt


def test_openai_decider_accumulates_token_usage():
    class UsageSession(FakeSession):
        def __init__(self):
            super().__init__()
            self.payloads = [
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"merge_groups":[{"candidate_id":"cand-1",'
                                    '"line_ids":["line-1","line-2"]}]}'
                                )
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                        "prompt_cache_hit_tokens": 30,
                        "prompt_cache_miss_tokens": 70,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"groups":[{"ids":["line-1","line-2"],'
                                    '"reason":"wrapped","confidence":0.9}]}'
                                )
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 50,
                        "total_tokens": 250,
                        "prompt_cache_hit_tokens": 120,
                        "prompt_cache_miss_tokens": 80,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    },
                },
            ]

        def post(self, url, *, headers, json, timeout):
            self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return FakeResponse(self.payloads.pop(0))

    decider = OpenAITextboxMergeDecider(api_key="test-key", session=UsageSession())

    decider(
        [
            {
                "candidate_id": "cand-1",
                "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
            }
        ]
    )
    decider.decide_page_groups(
        {
            "page_width": 1280,
            "page_height": 720,
            "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
        }
    )

    assert decider.prompt_tokens == 300
    assert decider.completion_tokens == 70
    assert decider.total_tokens == 370
    assert decider.prompt_cache_hit_tokens == 150
    assert decider.prompt_cache_miss_tokens == 150
    assert decider.reasoning_tokens == 3


def test_openai_decider_uses_thread_local_sessions_for_parallel_requests(monkeypatch):
    created_sessions = []
    barrier = threading.Barrier(2)

    class RecordingSession(FakeSession):
        def __init__(self):
            super().__init__()
            created_sessions.append(self)

        def post(self, url, *, headers, json, timeout):
            barrier.wait(timeout=2)
            return super().post(url, headers=headers, json=json, timeout=timeout)

    monkeypatch.setattr(llm_textbox_merge.requests, "Session", RecordingSession)
    decider = OpenAITextboxMergeDecider(api_key="test-key")

    def run_decider():
        decider(
            [
                {
                    "candidate_id": "cand-1",
                    "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
                }
            ]
        )

    threads = [threading.Thread(target=run_decider) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)

    assert all(not thread.is_alive() for thread in threads)
    assert len(created_sessions) == 2
    assert created_sessions[0] is not created_sessions[1]


def test_system_prompt_guides_step_sections_and_long_message_paragraphs():
    prompt = _system_prompt()

    assert "step heading" in prompt
    assert "chat/message paragraph" in prompt
    assert "\u7b2c\u4e00\u6b65:AI\u521d\u7b5b" in prompt
    assert "\u5929\u662f\u7070\u7684" in prompt


def test_get_llm_merge_decider_requires_enabled_flag_and_api_key(monkeypatch):
    monkeypatch.delenv("OCR_TEXTBOX_MERGE_LLM_ENABLED", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OCR_TEXTBOX_MERGE_LLM_API_KEY", raising=False)

    assert get_llm_merge_decider() is None

    monkeypatch.setenv("OCR_TEXTBOX_MERGE_LLM_ENABLED", "true")
    assert get_llm_merge_decider() is None

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    decider = get_llm_merge_decider()
    assert isinstance(decider, OpenAITextboxMergeDecider)
    assert decider.model == "gpt-4o-mini"
    assert decider.base_url == "https://api.openai.com/v1"
    assert decider.temperature == 0.3


def test_get_llm_merge_decider_uses_explicit_config_without_env_flag(monkeypatch):
    monkeypatch.delenv("OCR_TEXTBOX_MERGE_LLM_ENABLED", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OCR_TEXTBOX_MERGE_LLM_API_KEY", raising=False)

    decider = get_llm_merge_decider(
        {
            "api_key": "explicit-key",
            "base_url": "https://api.example.com/openai/",
            "model": "custom-merge-model",
        }
    )

    assert isinstance(decider, OpenAITextboxMergeDecider)
    assert decider.api_key == "explicit-key"
    assert decider.base_url == "https://api.example.com/openai"
    assert decider.model == "custom-merge-model"


def test_textbox_merge_provider_pool_fails_over_in_configured_order():
    class FailingSession:
        def post(self, *args, **kwargs):
            raise RuntimeError("primary unavailable")

    primary = OpenAITextboxMergeDecider(
        api_key="primary-key",
        base_url="https://primary.example/v1",
        session=FailingSession(),
        raise_on_error=True,
    )
    backup_session = FakeSession()
    backup = OpenAITextboxMergeDecider(
        api_key="backup-key",
        base_url="https://backup.example/v1",
        session=backup_session,
        raise_on_error=True,
    )
    decider = FailoverTextboxMergeDecider([(primary, 0), (backup, 0)])

    decisions = decider(
        [
            {
                "candidate_id": "cand-1",
                "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
            }
        ]
    )

    assert decisions == [{"candidate_id": "cand-1", "line_ids": ["line-1", "line-2"]}]
    assert len(backup_session.calls) == 1
    assert decider.error_count == 1
    assert decider.candidate_count == 1


def test_vision_provider_pool_falls_back_to_text_only_provider_after_errors():
    class FailingSession:
        def post(self, *args, **kwargs):
            raise RuntimeError("vision unavailable")

    class FullPageSession(FakeSession):
        def post(self, url, *, headers, json, timeout):
            self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"groups":[{"ids":["line-1","line-2"],'
                                    '"reason":"wrapped","confidence":0.9}]}'
                                )
                            }
                        }
                    ]
                }
            )

    vision = OpenAITextboxMergeDecider(
        api_key="vision-key",
        model="gpt-4o-mini",
        vision_model="gpt-4o",
        session=FailingSession(),
        raise_on_error=True,
    )
    text_session = FullPageSession()
    text = OpenAITextboxMergeDecider(
        api_key="text-key",
        model="gpt-4o-mini",
        session=text_session,
        raise_on_error=True,
    )
    decider = FailoverTextboxMergeDecider([(vision, 0), (text, 0)])

    decisions = decider.decide_page_groups_with_image(
        {
            "page_width": 1280,
            "page_height": 720,
            "lines": [{"id": "line-1", "text": "A"}, {"id": "line-2", "text": "B"}],
        },
        "data:image/jpeg;base64,ZmFrZQ==",
    )

    assert decisions == [
        {
            "ids": ["line-1", "line-2"],
            "reason": "wrapped",
            "confidence": 0.9,
            "_vision_fallback": True,
        }
    ]
    assert text_session.calls[0]["json"]["model"] == "gpt-4o-mini"
    assert isinstance(text_session.calls[0]["json"]["messages"][1]["content"], str)


def test_get_llm_merge_decider_builds_retrying_provider_pool():
    decider = get_llm_merge_decider(
        {
            "merge_mode": "candidate_llm",
            "timeout_seconds": "120",
            "retry_count": "2",
            "providers": [
                {
                    "id": "primary",
                    "enabled": True,
                    "base_url": "https://primary.example/v1",
                    "model": "primary-model",
                    "vision_model": "primary-vision-model",
                    "api_key": "primary-key",
                    "timeout_seconds": 90,
                    "retry_count": 1,
                },
                {
                    "id": "backup",
                    "enabled": True,
                    "base_url": "https://backup.example/v1",
                    "model": "backup-model",
                    "api_key": "backup-key",
                    "timeout_seconds": 120,
                    "retry_count": 2,
                },
            ],
        }
    )

    assert isinstance(decider, FailoverTextboxMergeDecider)
    assert [provider.base_url for provider, _ in decider.providers] == [
        "https://primary.example/v1",
        "https://backup.example/v1",
    ]
    assert [retry_count for _, retry_count in decider.providers] == [1, 2]
    assert [provider.timeout_seconds for provider, _ in decider.providers] == [90.0, 120.0]
    assert decider.providers[0][0].vision_model == "primary-vision-model"
    assert decider.providers[1][0].vision_model is None
