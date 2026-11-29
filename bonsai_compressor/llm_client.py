"""HTTP-клиент к локальному llama-server (Bonsai-8B).

Используются только локальные endpoint'ы:
  POST /tokenize              — точная токенизация Bonsai (ТЗ п.9)
  POST /v1/chat/completions   — независимая обработка каждого чанка (ТЗ п.10)
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field

import requests

from .errors import LLMError


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    wall_time_sec: float = 0.0
    finish_reason: str = ""
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Очистка ответа модели (ТЗ: модель может выдавать пустой <think></think>).
# --------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"^\s*```[^\n]*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Удалить любые <think>...</think> блоки из ответа модели."""
    if not text:
        return ""
    return _THINK_RE.sub("", text)


def strip_code_fence(text: str) -> str:
    """Снять ```-fence, если ответ целиком обёрнут в один код-блок."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1).strip() if match else text.strip()


def clean_model_content(text: str) -> str:
    """Срезать think-блоки, затем снять fence, затем убрать пробельные края."""
    return strip_code_fence(strip_thinking(text)).strip()


def extract_section(content: str, marker: str) -> str:
    """Извлечь содержимое между [MARKER] и [/MARKER].

    Если маркеры отсутствуют — вернуть весь текст целиком.
    """
    text = clean_model_content(content)
    open_tag = f"[{marker}]"
    close_tag = f"[/{marker}]"
    start = text.find(open_tag)
    if start == -1:
        return text
    start += len(open_tag)
    end = text.find(close_tag, start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


# --------------------------------------------------------------------------
# Оценка вырождения генерации (повтор 8-грамм).
# --------------------------------------------------------------------------

DEGENERATION_THRESHOLD = 0.05
_NGRAM_WORDS = 8
_MIN_WORDS = 32


def degenerate_score(text: str) -> float:
    """Доля самого частого 8-граммного повтора: max_count / уникальные 8-граммы.

    Слова — в нижнем регистре, `\\w+`. Для текста короче 32 слов возвращает 0.0.
    Калибровано на Bonsai-8B Q1_0: вырожденные генерации дают 1.7-8.5,
    нормальный residue ~0.008.
    """
    words = re.findall(r"\w+", text.lower())
    if len(words) < _MIN_WORDS:
        return 0.0
    total = len(words) - _NGRAM_WORDS + 1
    if total <= 0:
        return 0.0
    counts = Counter(tuple(words[i : i + _NGRAM_WORDS]) for i in range(total))
    unique = len(counts)
    if unique == 0:
        return 0.0
    return counts.most_common(1)[0][1] / unique


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        timeout_sec: int = 900,
        retries: int = 3,
        retry_backoff_sec: float = 2.0,
    ):
        if not base_url.startswith(("http://127.0.0.1", "http://localhost", "https://127.0.0.1", "https://localhost")):
            raise LLMError(
                f"base_url должен указывать на localhost (ТЗ п.22), получено: {base_url}"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.retries = max(1, retries)
        self.retry_backoff_sec = retry_backoff_sec
        self._session = requests.Session()

    # ------------------------------------------------------------------ health

    def health(self) -> bool:
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    # --------------------------------------------------------------- tokenize

    def tokenize(self, text: str) -> list[int]:
        """Точная токенизация Bonsai через /tokenize."""
        if not text:
            return []
        resp = self._request("POST", "/tokenize", json={"content": text, "add_special": False})
        data = resp.json()
        tokens = data.get("tokens")
        if not isinstance(tokens, list):
            raise LLMError(f"Неожиданный ответ /tokenize: {str(data)[:200]}")
        return tokens

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    # ------------------------------------------------------------------ chat

    def chat(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        """Один независимый запрос к Bonsai. История между вызовами не передаётся.

        Ответ очищается от <think>-блоков и fence. Пустой после очистки ответ
        приводит к одной повторной попытке с уточнением, затем LLMError.
        """
        result = self._chat_once(
            system_prompt, user_content, max_tokens, temperature, top_p, repeat_penalty
        )
        if result.content:
            return result

        clarification = (
            "\n\n(Повторная попытка: предыдущий ответ оказался пустым после очистки. "
            "Верни компактный структурированный residue в требуемом формате.)"
        )
        retried = self._chat_once(
            system_prompt,
            user_content + clarification,
            max_tokens,
            temperature,
            top_p,
            repeat_penalty,
        )
        if retried.content:
            return retried
        raise LLMError("Модель вернула пустой residue после повторной попытки")

    def _chat_once(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        temperature: float,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "stream": False,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if repeat_penalty is not None:
            payload["repeat_penalty"] = repeat_penalty
        started = time.monotonic()
        resp = self._request("POST", "/v1/chat/completions", json=payload)
        wall = time.monotonic() - started
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"Невалидный JSON от /v1/chat/completions: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"Пустой ответ модели: {str(data)[:300]}")
        raw = (choices[0].get("message") or {}).get("content") or ""
        content = clean_model_content(raw)
        finish_reason = choices[0].get("finish_reason") or ""

        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        return ChatResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
            completion_tokens=int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
            prompt_tps=float(timings.get("prompt_per_second") or 0.0),
            gen_tps=float(timings.get("predicted_per_second") or 0.0),
            wall_time_sec=wall,
            finish_reason=finish_reason,
        )

    # ----------------------------------------------------------------- core

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        """Запрос с ограниченным числом повторов при временных ошибках (ТЗ п.24)."""
        kwargs.setdefault("timeout", self.timeout_sec)
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self._session.request(method, f"{self.base_url}{path}", **kwargs)
                if resp.status_code >= 500:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code >= 400:
                    # 4xx — ошибка запроса, повтор бессмысленен
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                return resp
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
            except LLMError as exc:
                last_error = exc
                if "HTTP 4" in str(exc):
                    raise
            if attempt < self.retries:
                time.sleep(self.retry_backoff_sec * attempt)
        raise LLMError(
            f"llama-server недоступен после {self.retries} попыток: {last_error}. "
            f"Проверьте, что сервер запущен (scripts/start_server.ps1)."
        )
