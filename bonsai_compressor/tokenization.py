"""Точный подсчёт токенов Bonsai через POST /tokenize.

LRU-кэш для повторяющихся текстов (нужно при итеративном chunking) ключуется
sha256-хэшем текста, а не самим текстом: документ может быть в МБ, и кэш на
4096 записей с текстовыми ключами раздувался бы до сотен МБ в долгоживущем
MCP-процессе. Если llama-server недоступен — используется fallback-оценка по
символам (~4 символа/токен), и факт fallback явно помечается в результате.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .errors import LLMError
from .state import sha256_text


@dataclass
class TokenCount:
    """Результат подсчёта токенов с флагом fallback."""

    tokens: int
    fallback: bool = False


class TokenCounter:
    """Счётчик токенов с локальным LRU-кэшем и fallback-оценкой."""

    def __init__(
        self,
        client=None,
        cache_size: int = 4096,
        chars_per_token: float = 4.0,
    ):
        # `client` должен иметь метод tokenize(text) -> list[int] (см. LLMClient).
        self._client = client
        self._cache_size = max(1, cache_size)
        self._chars_per_token = max(0.1, chars_per_token)
        self._cache: "OrderedDict[str, TokenCount]" = OrderedDict()

    # ------------------------------------------------------------------ public

    def count(self, text: str) -> TokenCount:
        """Точное число токенов, либо fallback-оценка (помеченная fallback=True)."""
        if not text:
            return TokenCount(0)
        # Ключ — sha256 текста: LRU не удерживает сами тексты (память).
        key = sha256_text(text)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        result = self._compute(text)
        self._store(key, result)
        return result

    def count_tokens(self, text: str) -> int:
        return self.count(text).tokens

    def estimate(self, text: str) -> int:
        """Грубая оценка по символам без обращения к серверу (pre-check)."""
        return self._estimate(text)

    # ------------------------------------------------------------------ internals

    def _compute(self, text: str) -> TokenCount:
        if self._client is None:
            return TokenCount(self._estimate(text), fallback=True)
        try:
            tokens = self._client.tokenize(text)
            return TokenCount(len(tokens))
        except (LLMError, OSError, ConnectionError, TimeoutError):
            return TokenCount(self._estimate(text), fallback=True)

    def _estimate(self, text: str) -> int:
        return max(0, round(len(text) / self._chars_per_token))

    def _store(self, key: str, result: TokenCount) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            self._cache[key] = result
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
