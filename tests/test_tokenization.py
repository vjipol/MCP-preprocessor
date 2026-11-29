"""Тесты счётчика токенов: LRU-кэш, fallback-оценка."""

from __future__ import annotations

from bonsai_compressor.errors import LLMError
from bonsai_compressor.tokenization import TokenCounter, TokenCount


class _CountingClient:
    def __init__(self) -> None:
        self.tokenize_calls = 0

    def tokenize(self, text: str) -> list[int]:
        self.tokenize_calls += 1
        return list(range(len(text) // 4))


class _BrokenClient:
    def tokenize(self, text: str) -> list[int]:
        raise LLMError("сервер недоступен")


def test_exact_count() -> None:
    client = _CountingClient()
    counter = TokenCounter(client=client)
    assert counter.count("aaaa").tokens == 1
    assert not counter.count("aaaa").fallback


def test_lru_cache_avoids_repeat_calls() -> None:
    client = _CountingClient()
    counter = TokenCounter(client=client, cache_size=16)
    counter.count("aaaa")
    counter.count("aaaa")
    counter.count("aaaa")
    assert client.tokenize_calls == 1


def test_cache_keys_are_hashes_not_texts() -> None:
    """Регрессия: ключи кэша — sha256, а не сами тексты (память долгоживущего
    MCP-процесса не растёт пропорционально объёму документов)."""
    counter = TokenCounter(client=None, cache_size=4)
    big = "y" * 100_000
    for i in range(10):
        counter.count(f"{big}-{i}")

    assert len(counter._cache) <= 4  # noqa: SLF001
    assert all(
        len(key) == 64 and all(ch in "0123456789abcdef" for ch in key)
        for key in counter._cache
    )  # noqa: SLF001


def test_cache_evicts_least_recently_used() -> None:
    client = _CountingClient()
    counter = TokenCounter(client=client, cache_size=2)

    counter.count("a")   # miss
    counter.count("b")   # miss
    counter.count("a")   # hit: «a» становится самой свежей
    counter.count("c")   # miss — вытесняется самая старая «b»

    assert client.tokenize_calls == 3
    counter.count("a")   # «a» ещё в кэше — вызова нет
    assert client.tokenize_calls == 3
    counter.count("b")   # miss: «b» была вытеснена
    assert client.tokenize_calls == 4


def test_fallback_when_server_down() -> None:
    counter = TokenCounter(client=_BrokenClient(), chars_per_token=4.0)
    result = counter.count("a" * 40)
    assert result.fallback is True
    assert result.tokens == 10


def test_fallback_when_no_client() -> None:
    counter = TokenCounter(client=None, chars_per_token=4.0)
    result = counter.count("a" * 20)
    assert result.fallback is True
    assert result.tokens == 5


def test_empty_text_zero_tokens() -> None:
    counter = TokenCounter(client=None)
    assert counter.count("").tokens == 0
    assert counter.count("").fallback is False
