"""Тесты парсинга ответов модели: <think>, fence, маркеры, пустой ответ."""

from __future__ import annotations

import pytest

from bonsai_compressor.errors import LLMError
from bonsai_compressor.llm_client import (
    LLMClient,
    clean_model_content,
    extract_section,
    strip_code_fence,
    strip_thinking,
)


def test_strip_thinking() -> None:
    assert strip_thinking("<think>\n</think>hello") == "hello"
    assert strip_thinking("<think>reason</think> answer") == " answer"
    assert strip_thinking("<THINK>x</THINK>y") == "y"  # case-insensitive


def test_strip_multiple_think_blocks() -> None:
    text = "<think>a</think>real<think>b</think>"
    assert strip_thinking(text) == "real"


def test_strip_code_fence() -> None:
    assert strip_code_fence("```\nhello\n```") == "hello"
    assert strip_code_fence("```json\n[1]\n```") == "[1]"
    assert strip_code_fence("plain") == "plain"


def test_clean_model_content() -> None:
    raw = "<think>\n</think>\n```\n[CHUNK_SUMMARY]\nx\n[/CHUNK_SUMMARY]\n```"
    assert "[CHUNK_SUMMARY]" in clean_model_content(raw)


def test_extract_section_with_markers() -> None:
    assert extract_section("[CHUNK_SUMMARY]abc[/CHUNK_SUMMARY]", "CHUNK_SUMMARY") == "abc"


def test_extract_section_without_markers_returns_whole() -> None:
    assert extract_section("just text", "CHUNK_SUMMARY") == "just text"


def test_extract_section_missing_close() -> None:
    assert extract_section("[CHUNK_SUMMARY]abc", "CHUNK_SUMMARY") == "abc"


def test_extract_section_strips_fence_and_think() -> None:
    raw = "<think>x</think>\n```\n[FINAL_RESIDUE]\ncontent\n[/FINAL_RESIDUE]\n```"
    assert extract_section(raw, "FINAL_RESIDUE") == "content"


def test_chat_retries_on_empty(monkeypatch) -> None:
    client = LLMClient(base_url="http://127.0.0.1:8080")
    calls: list[str] = []

    def fake_once(system, user, max_tokens, temperature, top_p=None, repeat_penalty=None):
        calls.append(user)
        if len(calls) == 1:
            from bonsai_compressor.llm_client import ChatResult

            return ChatResult(content="")  # пусто после очистки
        from bonsai_compressor.llm_client import ChatResult

        return ChatResult(content="residue")

    monkeypatch.setattr(client, "_chat_once", fake_once)
    result = client.chat("sys", "user", 100)
    assert result.content == "residue"
    assert len(calls) == 2
    assert "повторная" in calls[1].lower() or "Повторная" in calls[1]


def test_chat_raises_after_two_empty(monkeypatch) -> None:
    client = LLMClient(base_url="http://127.0.0.1:8080")

    def fake_once(system, user, max_tokens, temperature, top_p=None, repeat_penalty=None):
        from bonsai_compressor.llm_client import ChatResult

        return ChatResult(content="")

    monkeypatch.setattr(client, "_chat_once", fake_once)
    with pytest.raises(LLMError):
        client.chat("sys", "user", 100)
