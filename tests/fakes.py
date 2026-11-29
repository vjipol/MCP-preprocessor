"""Фейковые LLM/токенизатор и вспомогательные конструкторы для тестов."""

from __future__ import annotations

import re

from bonsai_compressor.document import document_from_text
from bonsai_compressor.errors import LLMError
from bonsai_compressor.llm_client import ChatResult
from bonsai_compressor.tokenization import TokenCount

# Регрессионная проверка: в system-промпте не должно оставаться
# непрокинутых плейсхолдеров вида {target_tokens}.
_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")


class FakeCounter:
    """Детерминированный счётчик токенов: 1 токен == chars_per_token символов."""

    def __init__(self, chars_per_token: int = 4) -> None:
        self.chars_per_token = chars_per_token
        self.calls = 0

    def count(self, text: str) -> TokenCount:
        self.calls += 1
        n = len(text) // self.chars_per_token if text else 0
        return TokenCount(n)

    def estimate(self, text: str) -> int:
        return len(text) // self.chars_per_token if text else 0


class FailingCounter(FakeCounter):
    """Счётчик, который «недоступен» и всегда уходит в fallback."""

    def count(self, text: str) -> TokenCount:
        self.calls += 1
        return TokenCount((len(text) // 4) if text else 0, fallback=True)


class FakeClient:
    """Фейковый LLM-клиент: residue пропорционален входу, без реальных вызовов."""

    def __init__(self, residue_ratio: float = 0.1, fail_after: int | None = None) -> None:
        self.residue_ratio = residue_ratio
        self.fail_after = fail_after
        self.calls: list[dict] = []

    def tokenize(self, text: str) -> list[int]:
        return list(range(len(text) // 4))

    def chat(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        if _PLACEHOLDER_RE.search(system_prompt):
            raise AssertionError(
                f"Непрокинутый плейсхолдер в system-промпте: {system_prompt!r}"
            )
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise LLMError("модель недоступна", chunk_index=len(self.calls))
        self.calls.append(
            {
                "system": system_prompt,
                "user": user_content,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "repeat_penalty": repeat_penalty,
            }
        )
        marker = "FINAL_RESIDUE" if "[FINAL_RESIDUE]" in system_prompt else "CHUNK_SUMMARY"
        out = "X" * max(20, int(len(user_content) * self.residue_ratio))
        return ChatResult(
            content=f"[{marker}]\n{out}\n[/{marker}]",
            prompt_tokens=100,
            completion_tokens=50,
            prompt_tps=100.0,
            gen_tps=50.0,
            wall_time_sec=0.1,
        )


def make_doc(text: str, source: str = "<text>"):
    return document_from_text(text, source)


def repeat_blocks(header: str, body: str, n: int, blank: bool = True) -> str:
    """Собрать текст из n одинаковых структурных блоков (для chunking-тестов)."""
    sep = "\n\n" if blank else "\n"
    parts = []
    for i in range(n):
        parts.append(header.format(i=i))
        parts.append(body.format(i=i))
    return sep.join(parts)
