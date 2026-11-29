"""Оркестратор пайплайна компрессии (ТЗ п.17).

read → tokenize → chunk → последовательно Bonsai по чанкам (независимые запросы,
без общей chat history) → сбор residue → при необходимости иерархический merge →
final compression → итоговый residue.

Если input_tokens < config.compression.min_input_tokens, модель не вызывается и
возвращается исходный текст с skipped_reason="input_below_threshold".

Второй режим — точечный поиск (`query`, инструменты query_file / query_text):
агент задаёт запрос, каждый чанк фильтруется промптом SELECT_SYSTEM_PROMPT,
нерелевантные чанки отбрасываются, из релевантных собирается единый точечный
ответ. Пустой запрос — редирект на обычную компрессию.

Финальный проход защищён от схлопывания: если модель вернула заглушку («...»,
пустой ответ, только заголовки секций) или подозрительно короткий текст при
объёмном входе, делается одна попытка с эскалацией параметров, а если и она
негодна — отдаётся склейка chunk-residue с `final_fallback: true` (см.
`_final_pass`). Если склейка residue не влезает в контекст модели даже после
merge (несжимаемые residue), финальный вызов не делается вовсе: та же склейка
возвращается с `final_fallback_reason="context_overflow"` — oversized-промпт
дал бы HTTP 400 и уронил весь прогон. Деградация генерации (повторы)
ловится отдельно — `llm_client.degenerate_score` в `_chat_with_guard`.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field

from .chunking import chunk_text
from .document import Document
from .errors import LLMError
from .llm_client import (
    DEGENERATION_THRESHOLD,
    ChatResult,
    clean_model_content,
    degenerate_score,
    extract_section,
)
from .prompts import (
    CHUNK_MARKER,
    CHUNK_SYSTEM_PROMPT,
    CHUNK_USER_TEMPLATE,
    FINAL_MARKER,
    FINAL_SYSTEM_PROMPT,
    FINAL_USER_TEMPLATE,
    MERGE_SYSTEM_PROMPT,
    MERGE_USER_TEMPLATE,
    NOT_RELEVANT_SENTINEL,
    QUERY_FINAL_SYSTEM_PROMPT,
    QUERY_FINAL_USER_TEMPLATE,
    RELEVANT_MARKER,
    SELECT_SYSTEM_PROMPT,
    SELECT_USER_TEMPLATE,
)
from .state import sha256_text

# Оценка накладных расходов system+user промпта финального прохода (токенов).
_FINAL_OVERHEAD_TOKENS = 512

# Максимум проходов группового сжатия релевантных фрагментов в query-режиме.
_MAX_REDUCE_PASSES = 4

# Осмысленность финального residue. Модель иногда схлопывает финальный проход
# в заглушку («...», пустой ответ, только заголовки секций) или отдаёт пару слов
# при объёмном входе — degeneration guard такое не ловит (у «...» < 32 слов,
# degenerate_score = 0.0). При входе ≥ _FINAL_GUARD_INPUT_TOKENS токенов
# результат короче _FINAL_MIN_TOKENS считается сбоем финального прохода.
_FINAL_MIN_TOKENS = 40
_FINAL_GUARD_INPUT_TOKENS = 150

# «Пустые» символы (точки, тире, подчёркивания), заголовки секций без
# содержимого ("Scope:" / "Facts:") и токены-маркеры ("[CHUNK_SUMMARY]") — из
# них состоит заглушка, которой модель иногда заменяет финальный residue.
_FILLER_RE = re.compile(r"[.…\s\-–—_*=~]+")
_EMPTY_SECTION_LINE_RE = re.compile(r"^[^\n:]{0,64}:\s*$", re.MULTILINE)
_MARKER_TOKEN_RE = re.compile(r"\[/?[A-ZА-ЯЁ_]{2,}\]")


def final_placeholder_reason(content: str) -> str | None:
    """Сводится ли содержимое финального прохода к заглушке.

    Возвращает причину (`empty` / `placeholder`) или None, если контент
    непустой и содержит что-то, кроме точек, тире, маркеров и заголовков
    секций. Точный ответ `[NOT_RELEVANT]` заглушкой не считается: это
    осмысленный сигнал «по запросу ничего нет» (обрабатывается в query).
    """
    text = (content or "").strip()
    if not text:
        return "empty"
    if text == NOT_RELEVANT_SENTINEL:
        return None
    core = _EMPTY_SECTION_LINE_RE.sub("", text)
    core = _MARKER_TOKEN_RE.sub("", core)
    if not _FILLER_RE.sub("", core):
        return "placeholder"
    return None


@dataclass
class FinalOutcome:
    """Итог финального прохода: residue модели либо склейка chunk-residue.

    `fallback=True` означает, что модель схлопнула финальный residue в
    заглушку (в т.ч. после повторной попытки), поэтому вместо мусора отдана
    склейка входных residue'ов (`final_fallback_reason` — почему).
    """

    content: str
    chat: ChatResult | None = None
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fallback: bool = False
    fallback_reason: str | None = None


def normalize_query(query: str | None) -> str:
    """Нормализовать запрос агента: trim + схлопывание пробельных серий.

    Используется и для проверки «пустой запрос», и в ключе кэша/чекпоинта —
    поэтому `"a  b"` и `" a b "` считаются одним и тем же запросом.
    """
    return " ".join((query or "").split())


def is_relevant_answer(content: str) -> bool:
    """Релевантен ли ответ модели по чанку.

    Приоритет — явные маркеры: есть [RELEVANT] → релевантно; иначе есть
    [NOT_RELEVANT] → не релевантно; маркеров нет — считаем релевантным любой
    непустой ответ (модель ответила по существу, но забыла обёртку).
    """
    cleaned = clean_model_content(content)
    if not cleaned:
        return False
    if f"[{RELEVANT_MARKER}]" in cleaned:
        return True
    return NOT_RELEVANT_SENTINEL not in cleaned


@dataclass
class CompressResult:
    source: str
    input_tokens: int
    chunks: int
    chunk_target_tokens: int
    overlap_tokens: int
    residue_tokens_before_final: int
    final_residue_tokens: int
    model: str
    context: int
    compression_ratio: float
    content: str
    cache_hit: bool = False
    skipped_reason: str | None = None
    final_residue_exceeded: bool = False
    final_fallback: bool = False
    final_fallback_reason: str | None = None
    tokenization_fallback: bool = False
    chunk_sizes: list[int] = field(default_factory=list)
    chunk_residue_sizes: list[int] = field(default_factory=list)
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    wall_time_sec: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    degenerate_retries: int = 0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "input_tokens": self.input_tokens,
            "chunks": self.chunks,
            "chunk_target_tokens": self.chunk_target_tokens,
            "overlap_tokens": self.overlap_tokens,
            "residue_tokens_before_final": self.residue_tokens_before_final,
            "final_residue_tokens": self.final_residue_tokens,
            "model": self.model,
            "context": self.context,
            "compression_ratio": round(self.compression_ratio, 2),
            "content": self.content,
            "cache_hit": self.cache_hit,
            "skipped_reason": self.skipped_reason,
            "final_residue_exceeded": self.final_residue_exceeded,
            "final_fallback": self.final_fallback,
            "final_fallback_reason": self.final_fallback_reason,
            "tokenization_fallback": self.tokenization_fallback,
            "chunk_sizes": self.chunk_sizes,
            "chunk_residue_sizes": self.chunk_residue_sizes,
            "prompt_tps": round(self.prompt_tps, 2),
            "gen_tps": round(self.gen_tps, 2),
            "wall_time_sec": round(self.wall_time_sec, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "degenerate_retries": self.degenerate_retries,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompressResult":
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in fields})


@dataclass
class QueryResult:
    """Результат точечного поиска (query) по документу."""

    source: str
    query: str
    input_tokens: int
    chunks: int
    matched_chunks: int
    chunk_relevance: list[bool]
    residue_tokens: int
    compression_ratio: float
    content: str
    not_found: bool = False
    cache_hit: bool = False
    redirected_to_compression: bool = False
    final_fallback: bool = False
    final_fallback_reason: str | None = None
    model: str = ""
    context: int = 0
    chunk_target_tokens: int = 0
    overlap_tokens: int = 0
    chunk_sizes: list[int] = field(default_factory=list)
    chunk_residue_sizes: list[int] = field(default_factory=list)
    wall_time_sec: float = 0.0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    degenerate_retries: int = 0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "query": self.query,
            "redirected_to_compression": self.redirected_to_compression,
            "not_found": self.not_found,
            "final_fallback": self.final_fallback,
            "final_fallback_reason": self.final_fallback_reason,
            "input_tokens": self.input_tokens,
            "chunks": self.chunks,
            "matched_chunks": self.matched_chunks,
            "chunk_relevance": self.chunk_relevance,
            "residue_tokens": self.residue_tokens,
            "compression_ratio": round(self.compression_ratio, 2),
            "content": self.content,
            "model": self.model,
            "context": self.context,
            "chunk_target_tokens": self.chunk_target_tokens,
            "overlap_tokens": self.overlap_tokens,
            "chunk_sizes": self.chunk_sizes,
            "chunk_residue_sizes": self.chunk_residue_sizes,
            "wall_time_sec": round(self.wall_time_sec, 2),
            "prompt_tps": round(self.prompt_tps, 2),
            "gen_tps": round(self.gen_tps, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "degenerate_retries": self.degenerate_retries,
            "cache_hit": self.cache_hit,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QueryResult":
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in fields})


class Compressor:
    """Оркестратор: chunk → Bonsai → merge → final residue."""

    def __init__(self, config, client, counter, state, model_server=None) -> None:
        self._config = config
        self._client = client
        self._counter = counter
        self._state = state
        # Авто-запуск модели (bonsai_compressor.model_server). None = шлюз
        # отключён (юнит-тесты со фейками, скрипты без llama-server).
        self._model_server = model_server
        self._model_ready = False

    # ------------------------------------------------------------------ public

    def compress(self, doc: Document) -> CompressResult:
        cfg = self._config

        # Кэш готового прогона (ТЗ п.25) смотрим до обращения к серверу:
        # при кэш-хите модель не нужна вовсе, и точная токенизация тоже —
        # input_tokens берём из кэшированного результата (ниже порога результаты
        # не кэшируются, так что пороговая проверка на кэш-хите не нужна).
        cache_key = self._cache_key(doc)
        cached = self._state.get_cached_result(cache_key)
        if cached is not None:
            result = CompressResult.from_dict(cached)
            result.cache_hit = True
            self._log(doc, result, cache_hit=True)
            return result

        # Документ, который может дойти до модели (грубая оценка по символам,
        # без сети) требует работающего сервера ДО точной токенизации: иначе
        # счётчик уйдёт в fallback, а повторы HTTP-запросов съедят время.
        if self._counter.estimate(doc.text) >= cfg.compression.min_input_tokens:
            self._ensure_model_ready()

        total = self._counter.count(doc.text)
        input_tokens = total.tokens
        tokenization_fallback = total.fallback

        # 1. Порог: слишком маленькие документы не сжимаем моделью.
        if input_tokens < cfg.compression.min_input_tokens:
            result = self._skipped_result(doc, input_tokens, tokenization_fallback)
            self._log(doc, result)
            return result

        # 2a. Перед обращением к модели — гарантировать работающий llama-server
        # (авто-старт; см. model_server.py). Для крупных документов сервер уже
        # поднят выше, для мелких оценка могла ошибиться — это страховка.
        self._ensure_model_ready()

        started = time.monotonic()
        # 3. Chunking.
        chunks = chunk_text(
            doc.text,
            doc.file_type,
            cfg.chunking.target_chunk_tokens,
            cfg.chunking.overlap_tokens,
            self._counter,
        )

        # 4. Последовательная обработка чанков (независимые запросы) + resume.
        residues, chunk_sizes, chunk_residue_sizes, metrics = self._process_chunks(
            doc, chunks
        )

        # 5. Global merge + final compression. Если модель схлопнула финальный
        # residue в заглушку, `_finalize` отдаёт склейку chunk-residue
        # (final_fallback=true) — мусор вызывающему не уходит.
        final = self._finalize(residues, doc.path)

        wall = time.monotonic() - started
        final_tokens = self._counter.count(final.content).tokens
        residue_before_final = sum(chunk_residue_sizes)
        ratio = (input_tokens / final_tokens) if final_tokens > 0 else 0.0
        exceeded = final_tokens > cfg.compression.final_residue_soft_limit

        result = CompressResult(
            source=doc.path,
            input_tokens=input_tokens,
            chunks=len(chunks),
            chunk_target_tokens=cfg.chunking.target_chunk_tokens,
            overlap_tokens=cfg.chunking.overlap_tokens,
            residue_tokens_before_final=residue_before_final,
            final_residue_tokens=final_tokens,
            model=cfg.model.name,
            context=cfg.model.context,
            compression_ratio=ratio,
            content=final.content,
            final_residue_exceeded=exceeded,
            final_fallback=final.fallback,
            final_fallback_reason=final.fallback_reason,
            tokenization_fallback=tokenization_fallback,
            chunk_sizes=chunk_sizes,
            chunk_residue_sizes=chunk_residue_sizes,
            wall_time_sec=wall,
            prompt_tps=self._merge_tps(metrics["prompt_tps"], final.chat),
            gen_tps=self._merge_tps(metrics["gen_tps"], final.chat),
            total_prompt_tokens=metrics["prompt_tokens"] + final.prompt_tokens,
            total_completion_tokens=metrics["completion_tokens"]
            + final.completion_tokens,
            degenerate_retries=metrics["degenerate_retries"] + final.retries,
        )

        # 6. Кэш результата и журнал.
        self._state.save_cached_result(cache_key, result.to_dict())
        self._log(doc, result)
        return result

    def inspect(self, doc: Document) -> dict:
        """План чанков без вызова модели (для inspect_chunks)."""
        cfg = self._config
        total = self._counter.count(doc.text)
        chunks = chunk_text(
            doc.text,
            doc.file_type,
            cfg.chunking.target_chunk_tokens,
            cfg.chunking.overlap_tokens,
            self._counter,
        )
        plan = []
        for c in chunks:
            plan.append(
                {
                    "index": c.index,
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                    "tokens": c.tokens,
                    "preview": c.preview,
                }
            )
        return {
            "source": doc.path,
            "input_tokens": total.tokens,
            "tokenization_fallback": total.fallback,
            "chunks": len(chunks),
            "chunk_target_tokens": cfg.chunking.target_chunk_tokens,
            "overlap_tokens": cfg.chunking.overlap_tokens,
            "chunk_plan": plan,
        }

    def query(self, doc: Document, query: str = "") -> dict:
        """Точечный поиск: вернуть только фрагменты документа по запросу агента.

        Пустой/пробельный запрос — редирект на обычную компрессию (тот же
        результат, что `compress`, плюс `redirected_to_compression: true`).
        Иначе — каждый чанк фильтруется моделью, нерелевантные отбрасываются,
        из релевантных собирается единый точечный ответ. Если не найдено
        ничего — `not_found: true`, `matched_chunks: 0`, content = [NOT_RELEVANT].
        """
        normalized = normalize_query(query)
        if not normalized:
            return self._redirect_to_compression(doc)

        cfg = self._config
        started = time.monotonic()

        # Кэш изолирован по запросу: чужой query не переиспользуется.
        cache_key = self._query_cache_key(doc, normalized)
        cached = self._state.get_cached_result(cache_key)
        if cached is not None:
            data = dict(cached)
            data["cache_hit"] = True
            self._log_query(doc, QueryResult.from_dict(data))
            return data

        # Перед первым обращением к модели (и точной токенизацией) — сервер.
        self._ensure_model_ready()
        input_tokens = self._counter.count(doc.text).tokens

        chunks = chunk_text(
            doc.text,
            doc.file_type,
            cfg.chunking.target_chunk_tokens,
            cfg.chunking.overlap_tokens,
            self._counter,
        )
        variant = self._query_variant(normalized)
        residues, chunk_sizes, chunk_residue_sizes, relevance, metrics = (
            self._select_chunks(doc, chunks, normalized, variant)
        )
        matched = sum(1 for r in relevance if r)

        if matched == 0:
            content = NOT_RELEVANT_SENTINEL
            not_found = True
            final_fallback = False
            final_fallback_reason: str | None = None
        else:
            outcome, final_metrics = self._finalize_query(
                residues, normalized, doc.path
            )
            self._accumulate(metrics, final_metrics)
            # `_finalize_query` мог отдать склейку фрагментов вместо заглушки.
            content = outcome.content
            final_fallback = outcome.fallback
            final_fallback_reason = outcome.fallback_reason
            if not content.strip() or content.strip() == NOT_RELEVANT_SENTINEL:
                content = NOT_RELEVANT_SENTINEL
                not_found = True
            else:
                not_found = False

        wall = time.monotonic() - started
        residue_tokens = self._counter.count(content).tokens
        result = QueryResult(
            source=doc.path,
            query=normalized,
            input_tokens=input_tokens,
            chunks=len(chunks),
            matched_chunks=matched,
            chunk_relevance=relevance,
            residue_tokens=residue_tokens,
            compression_ratio=(input_tokens / residue_tokens) if residue_tokens else 0.0,
            content=content,
            not_found=not_found,
            final_fallback=final_fallback,
            final_fallback_reason=final_fallback_reason,
            model=cfg.model.name,
            context=cfg.model.context,
            chunk_target_tokens=cfg.chunking.target_chunk_tokens,
            overlap_tokens=cfg.chunking.overlap_tokens,
            chunk_sizes=chunk_sizes,
            chunk_residue_sizes=chunk_residue_sizes,
            wall_time_sec=wall,
            prompt_tps=self._avg(metrics["prompt_tps"]),
            gen_tps=self._avg(metrics["gen_tps"]),
            total_prompt_tokens=metrics["prompt_tokens"],
            total_completion_tokens=metrics["completion_tokens"],
            degenerate_retries=metrics["degenerate_retries"],
        )

        self._state.save_cached_result(cache_key, result.to_dict())
        self._log_query(doc, result)
        return result.to_dict()

    # ---------------------------------------------------------------- internals

    def _fits_context(self, combined: str) -> bool:
        """Влезает ли склейка residue в контекст модели (с запасом на промпт)."""
        cfg = self._config
        return (
            self._counter.count(combined).tokens
            + cfg.compression.final_residue_max_tokens
            + _FINAL_OVERHEAD_TOKENS
            <= cfg.model.context
        )

    def _ensure_model_ready(self) -> None:
        """Гарантировать работу llama-server перед первым обращением к модели.

        Быстрый путь: сервер уже отвечает на /health → ничего не делается.
        Иначе `model_server.ensure()` поднимает сервер сам; при нештатной
        ситуации поднимается `ModelServerError` со структурированным ответом
        (нужно подтверждение агента и т. п.) — MCP-инструмент вернёт его
        вызывающему вместо результата. При `model_server=None` шлюз отключён
        (юнит-тесты с фейками).
        """
        if self._model_server is None or self._model_ready:
            return
        self._model_server.ensure()
        self._model_ready = True

    def _cache_key(self, doc: Document) -> str:
        raw = f"{doc.sha256}|{self._config.cache_fingerprint()}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _skipped_result(
        self, doc: Document, input_tokens: int, fallback: bool
    ) -> CompressResult:
        cfg = self._config
        return CompressResult(
            source=doc.path,
            input_tokens=input_tokens,
            chunks=0,
            chunk_target_tokens=cfg.chunking.target_chunk_tokens,
            overlap_tokens=cfg.chunking.overlap_tokens,
            residue_tokens_before_final=0,
            final_residue_tokens=input_tokens,
            model=cfg.model.name,
            context=cfg.model.context,
            compression_ratio=1.0,
            content=doc.text,
            skipped_reason="input_below_threshold",
            tokenization_fallback=fallback,
        )

    def _process_chunks(self, doc: Document, chunks) -> tuple[list, list, list, dict]:
        """Последовательная обработка чанков с checkpoint/resume (ТЗ п.24)."""
        cfg = self._config
        fingerprint = cfg.cache_fingerprint()
        checkpoint = self._state.load_checkpoint(doc.sha256, fingerprint)

        residues: list[str] = []
        chunk_sizes: list[int] = []
        chunk_residue_sizes: list[int] = []
        records: list[dict] = []
        metrics = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prompt_tps": [],
            "gen_tps": [],
            "degenerate_retries": 0,
        }

        for i, chunk in enumerate(chunks):
            ch_hash = sha256_text(chunk.text)
            cached_residue = checkpoint.get(i)
            if cached_residue and cached_residue["chunk_hash"] == ch_hash:
                residue = cached_residue["residue"]
                records.append(
                    {"index": i, "chunk_hash": ch_hash, "residue": residue}
                )
            else:
                user = CHUNK_USER_TEMPLATE.format(
                    source=doc.path,
                    index=i + 1,
                    total=len(chunks),
                    content=chunk.text,
                )
                chat, retries = self._chat_with_guard(
                    CHUNK_SYSTEM_PROMPT.format(
                        target_tokens=cfg.compression.chunk_residue_target_tokens
                    ),
                    user,
                    max_tokens=cfg.compression.chunk_residue_max_tokens,
                )
                residue = extract_section(chat.content, CHUNK_MARKER) or chat.content
                records.append(
                    {"index": i, "chunk_hash": ch_hash, "residue": residue}
                )
                metrics["prompt_tokens"] += chat.prompt_tokens
                metrics["completion_tokens"] += chat.completion_tokens
                metrics["degenerate_retries"] += retries
                if chat.prompt_tps:
                    metrics["prompt_tps"].append(chat.prompt_tps)
                if chat.gen_tps:
                    metrics["gen_tps"].append(chat.gen_tps)
                # инкрементальный checkpoint после каждого чанка (ТЗ п.24)
                self._state.save_checkpoint(doc.sha256, records, fingerprint)

            residues.append(residue)
            chunk_sizes.append(chunk.tokens)
            chunk_residue_sizes.append(self._counter.count(residue).tokens)

        return residues, chunk_sizes, chunk_residue_sizes, metrics

    # ------------------------------------------------------------- query mode

    def _redirect_to_compression(self, doc: Document) -> dict:
        """Пустой запрос → обычная компрессия + флаг редиректа."""
        result = self.compress(doc)
        data = result.to_dict()
        data.update(
            {
                "query": "",
                "redirected_to_compression": True,
                "not_found": False,
                "matched_chunks": 0,
                "chunk_relevance": [],
                "residue_tokens": result.final_residue_tokens,
            }
        )
        self._log_query(doc, QueryResult.from_dict(data))
        return data

    def _query_cache_key(self, doc: Document, query: str) -> str:
        """Ключ кэша, изолированный по запросу.

        sha256(doc.sha256 + нормализованный query + cache_fingerprint()) —
        два разных запроса по одному документу не переиспользуют результат
        друг друга.
        """
        raw = (
            f"query|{doc.sha256}|{query}|{self._config.cache_fingerprint()}"
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _query_variant(query: str) -> str:
        """Суффикс имени файла чекпоинта для query-прогона."""
        return f"q{sha256_text(query)[:8]}"

    def _select_chunks(
        self, doc: Document, chunks, query: str, variant: str
    ) -> tuple[list, list, list, list, dict]:
        """Отфильтровать чанки по запросу с checkpoint/resume.

        Нерелевантные чанки не выбрасываются из чекпоинта, а сохраняются как
        [NOT_RELEVANT] — так факт релевантности переживает resume.
        """
        cfg = self._config
        fingerprint = cfg.cache_fingerprint()
        checkpoint = self._state.load_checkpoint(doc.sha256, fingerprint, variant)

        residues: list[str] = []
        chunk_sizes: list[int] = []
        chunk_residue_sizes: list[int] = []
        relevance: list[bool] = []
        records: list[dict] = []
        metrics = self._new_metrics()

        for i, chunk in enumerate(chunks):
            ch_hash = sha256_text(chunk.text)
            cached = checkpoint.get(i)
            if cached and cached["chunk_hash"] == ch_hash:
                residue = cached["residue"]
                records.append(
                    {"index": i, "chunk_hash": ch_hash, "residue": residue}
                )
            else:
                user = SELECT_USER_TEMPLATE.format(
                    source=doc.path,
                    index=i + 1,
                    total=len(chunks),
                    query=query,
                    content=chunk.text,
                )
                chat, retries = self._chat_with_guard(
                    SELECT_SYSTEM_PROMPT.format(
                        max_chunk_tokens=cfg.compression.chunk_residue_max_tokens
                    ),
                    user,
                    max_tokens=cfg.compression.chunk_residue_max_tokens,
                )
                residue = self._extract_relevant(chat.content)
                records.append(
                    {"index": i, "chunk_hash": ch_hash, "residue": residue}
                )
                metrics["prompt_tokens"] += chat.prompt_tokens
                metrics["completion_tokens"] += chat.completion_tokens
                metrics["degenerate_retries"] += retries
                if chat.prompt_tps:
                    metrics["prompt_tps"].append(chat.prompt_tps)
                if chat.gen_tps:
                    metrics["gen_tps"].append(chat.gen_tps)
                # инкрементальный checkpoint после каждого чанка (ТЗ п.24)
                self._state.save_checkpoint(
                    doc.sha256, records, fingerprint, variant
                )

            relevant = self._is_relevant_residue(residue)
            relevance.append(relevant)
            residues.append(residue)
            chunk_sizes.append(chunk.tokens)
            chunk_residue_sizes.append(
                self._counter.count(residue).tokens if relevant else 0
            )

        return residues, chunk_sizes, chunk_residue_sizes, relevance, metrics

    def _finalize_query(
        self, residues: list[str], query: str, source: str
    ) -> tuple[FinalOutcome, dict]:
        """Собрать единый точечный ответ из релевантных фрагментов.

        Возвращает (FinalOutcome, metrics); metrics уже включает все ретраи, а
        FinalOutcome несёт признак fallback (склейка релевантных фрагментов
        вместо схлопнутого финала).
        """
        metrics = self._new_metrics()
        relevant = [r for r in residues if self._is_relevant_residue(r)]
        combined = self._join_residues(relevant)

        passes = 0
        while (
            not self._fits_context(combined)
            and len(relevant) > 1
            and passes < _MAX_REDUCE_PASSES
        ):
            relevant = self._reduce_relevant(relevant, query, source, metrics)
            combined = self._join_residues(relevant)
            passes += 1

        if not self._fits_context(combined):
            # `_reduce_relevant` не уместил склейку (модель отдаёт несжимаемые
            # фрагменты): вызов с промптом больше контекста дал бы HTTP 400 и
            # уронил весь query-прогон — отдаём склейку как fallback.
            outcome = FinalOutcome(
                content=combined,
                fallback=True,
                fallback_reason="context_overflow",
            )
            return outcome, metrics

        outcome = self._final_pass(
            QUERY_FINAL_SYSTEM_PROMPT,
            QUERY_FINAL_USER_TEMPLATE.format(
                source=source, query=query, count=len(relevant), content=combined
            ),
            reference_tokens=self._counter.count(combined).tokens,
            fallback_content=combined,
        )
        final_metrics = self._new_metrics()
        final_metrics["prompt_tokens"] = outcome.prompt_tokens
        final_metrics["completion_tokens"] = outcome.completion_tokens
        final_metrics["degenerate_retries"] = outcome.retries
        if outcome.chat is not None:
            if outcome.chat.prompt_tps:
                final_metrics["prompt_tps"] = [outcome.chat.prompt_tps]
            if outcome.chat.gen_tps:
                final_metrics["gen_tps"] = [outcome.chat.gen_tps]
        self._accumulate(metrics, final_metrics)
        return outcome, metrics

    def _reduce_relevant(
        self, current: list[str], query: str, source: str, metrics: dict
    ) -> list[str]:
        """Сжать релевантные фрагменты группами, если они не влезают в контекст."""
        cfg = self._config
        group_limit = cfg.chunking.target_chunk_tokens
        merged: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for residue in current:
            rt = self._counter.count(residue).tokens
            if buf and buf_tokens + rt > group_limit:
                merged.append(self._query_merge_group(buf, query, source, metrics))
                buf, buf_tokens = [], 0
            buf.append(residue)
            buf_tokens += rt
        if buf:
            merged.append(self._query_merge_group(buf, query, source, metrics))
        if len(merged) >= len(current):
            return current  # защита от бесконечного цикла
        return merged

    def _query_merge_group(
        self, group: list[str], query: str, source: str, metrics: dict
    ) -> str:
        chat, retries = self._chat_with_guard(
            QUERY_FINAL_SYSTEM_PROMPT,
            QUERY_FINAL_USER_TEMPLATE.format(
                source=source,
                query=query,
                count=len(group),
                content=self._join_residues(group),
            ),
            max_tokens=self._config.compression.chunk_residue_max_tokens,
        )
        self._accumulate(metrics, self._chat_metrics(chat), retries)
        return extract_section(chat.content, FINAL_MARKER) or chat.content

    @staticmethod
    def _extract_relevant(content: str) -> str:
        """Residue одного отобранного чанка либо [NOT_RELEVANT]."""
        if not is_relevant_answer(content):
            return NOT_RELEVANT_SENTINEL
        residue = extract_section(content, RELEVANT_MARKER).strip()
        return residue or clean_model_content(content)

    @staticmethod
    def _is_relevant_residue(residue: str) -> bool:
        stripped = (residue or "").strip()
        return bool(stripped) and stripped != NOT_RELEVANT_SENTINEL

    @staticmethod
    def _new_metrics() -> dict:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prompt_tps": [],
            "gen_tps": [],
            "degenerate_retries": 0,
        }

    @staticmethod
    def _chat_metrics(chat) -> dict:
        metrics = Compressor._new_metrics()
        metrics["prompt_tokens"] = chat.prompt_tokens
        metrics["completion_tokens"] = chat.completion_tokens
        if chat.prompt_tps:
            metrics["prompt_tps"] = [chat.prompt_tps]
        if chat.gen_tps:
            metrics["gen_tps"] = [chat.gen_tps]
        return metrics

    @staticmethod
    def _accumulate(target: dict, source: dict, retries: int = 0) -> dict:
        target["prompt_tokens"] += source["prompt_tokens"]
        target["completion_tokens"] += source["completion_tokens"]
        target["prompt_tps"].extend(source["prompt_tps"])
        target["gen_tps"].extend(source["gen_tps"])
        target["degenerate_retries"] += source["degenerate_retries"] + retries
        return target

    @staticmethod
    def _avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _log_query(self, doc: Document, result: QueryResult) -> None:
        self._state.log_run(
            {
                "mode": "query",
                "path": doc.path,
                "file_type": doc.file_type,
                "input_bytes": doc.size_bytes,
                "query": result.query,
                "redirected_to_compression": result.redirected_to_compression,
                "not_found": result.not_found,
                "input_tokens": result.input_tokens,
                "chunks": result.chunks,
                "matched_chunks": result.matched_chunks,
                "chunk_relevance": result.chunk_relevance,
                "chunk_sizes": result.chunk_sizes,
                "chunk_residue_sizes": result.chunk_residue_sizes,
                "residue_tokens": result.residue_tokens,
                "compression_ratio": round(result.compression_ratio, 2),
                "final_fallback": result.final_fallback,
                "final_fallback_reason": result.final_fallback_reason,
                "prompt_tps": round(result.prompt_tps, 2),
                "gen_tps": round(result.gen_tps, 2),
                "wall_time_sec": round(result.wall_time_sec, 2),
                "degenerate_retries": result.degenerate_retries,
                "cache_hit": result.cache_hit,
            }
        )

    def _finalize(self, residues: list[str], source: str) -> FinalOutcome:
        """Global merge + final compression (ТЗ п.13-14).

        Возвращает FinalOutcome: residue финального прохода, а если модель
        схлопнула его в заглушку (в т.ч. после повторной попытки) — склейку
        chunk-residue с `final_fallback=true` (мусор вызывающему не отдаётся).
        """
        cfg = self._config
        combined = self._join_residues(residues)
        retries = 0
        if not self._fits_context(combined):
            residues, merge_retries = self._hierarchical_merge(residues, source)
            retries += merge_retries
            combined = self._join_residues(residues)
            if not self._fits_context(combined):
                # Merge не уместил склейку (модель возвращает несжимаемые
                # residue): вызов с промптом больше контекста дал бы HTTP 400
                # и уронил весь прогон — отдаём склейку как fallback.
                return FinalOutcome(
                    content=combined,
                    retries=retries,
                    fallback=True,
                    fallback_reason="context_overflow",
                )

        outcome = self._final_pass(
            FINAL_SYSTEM_PROMPT.format(
                target_tokens=cfg.compression.final_residue_target_tokens
            ),
            FINAL_USER_TEMPLATE.format(
                source=source, count=len(residues), content=combined
            ),
            reference_tokens=self._counter.count(combined).tokens,
            fallback_content=combined,
        )
        outcome.retries += retries
        return outcome

    def _final_pass(
        self,
        system: str,
        user: str,
        *,
        reference_tokens: int,
        fallback_content: str,
    ) -> FinalOutcome:
        """Финальный вызов модели с проверкой осмысленности результата.

        Заглушка («...», пустой ответ, только заголовки секций) или подозрительно
        короткий ответ при объёмном входе считаются сбоем: выполняется одна
        повторная попытка с эскалацией параметров (как в degeneration guard).
        Если и она негодна — возвращается `fallback_content` (склейка
        chunk-residue) с `fallback=True`, чтобы вызывающий не получил мусор.
        """
        cfg = self._config
        max_tokens = cfg.compression.final_residue_max_tokens
        chat, retries = self._chat_with_guard(system, user, max_tokens)
        content = extract_section(chat.content, FINAL_MARKER) or chat.content
        prompt_tokens = chat.prompt_tokens
        completion_tokens = chat.completion_tokens

        reason = self._final_failure_reason(content, reference_tokens)
        if reason is None:
            return FinalOutcome(
                content=content,
                chat=chat,
                retries=retries,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        # Повторная попытка с эскалацией сэмплирования (temperature +0.15,
        # repeat_penalty +0.05 — те же, что в degeneration guard).
        retries += 1
        escalated = self._client.chat(
            system,
            user,
            max_tokens,
            temperature=cfg.compression.temperature + 0.15,
            top_p=cfg.compression.top_p,
            repeat_penalty=cfg.compression.repeat_penalty + 0.05,
        )
        prompt_tokens += escalated.prompt_tokens
        completion_tokens += escalated.completion_tokens
        retry_content = (
            extract_section(escalated.content, FINAL_MARKER) or escalated.content
        )
        if self._final_failure_reason(retry_content, reference_tokens) is None:
            return FinalOutcome(
                content=retry_content,
                chat=escalated,
                retries=retries,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        return FinalOutcome(
            content=fallback_content,
            retries=retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            fallback=True,
            fallback_reason=reason,
        )

    def _final_failure_reason(
        self, content: str, reference_tokens: int
    ) -> str | None:
        """Причина негодности финального residue (None = результат осмысленный)."""
        reason = final_placeholder_reason(content)
        if reason is not None:
            return reason
        if reference_tokens >= _FINAL_GUARD_INPUT_TOKENS:
            tokens = self._counter.count(content).tokens
            if tokens < _FINAL_MIN_TOKENS:
                return (
                    f"too_short: {tokens} < {_FINAL_MIN_TOKENS} токенов "
                    f"при входе {reference_tokens} токенов"
                )
        return None

    def _hierarchical_merge(self, residues: list[str], source: str):
        """Map-reduce по группам, если суммарный residue не влезает в контекст.

        Возвращает (list_of_residues, degenerate_retries).
        """
        cfg = self._config
        group_limit = cfg.chunking.target_chunk_tokens
        current = list(residues)
        retries = 0
        while True:
            combined = self._join_residues(current)
            if self._fits_context(combined):
                return current, retries
            merged: list[str] = []
            buf: list[str] = []
            buf_tokens = 0
            for r in current:
                rt = self._counter.count(r).tokens
                if buf and buf_tokens + rt > group_limit:
                    content, group_retries = self._merge_group(buf, source)
                    merged.append(content)
                    retries += group_retries
                    buf = []
                    buf_tokens = 0
                buf.append(r)
                buf_tokens += rt
            if buf:
                content, group_retries = self._merge_group(buf, source)
                merged.append(content)
                retries += group_retries
            if len(merged) >= len(current):
                return current, retries  # защита от бесконечного цикла
            current = merged

    def _merge_group(self, residues: list[str], source: str):
        chat, retries = self._chat_with_guard(
            MERGE_SYSTEM_PROMPT.format(
                target_tokens=self._config.compression.chunk_residue_target_tokens
            ),
            MERGE_USER_TEMPLATE.format(
                source=source,
                count=len(residues),
                content=self._join_residues(residues),
            ),
            max_tokens=self._config.compression.chunk_residue_max_tokens,
        )
        content = extract_section(chat.content, CHUNK_MARKER) or chat.content
        return content, retries

    def _chat_with_guard(self, system: str, user: str, max_tokens: int):
        """Вызов модели с защитой от вырождения генерации.

        Если результат вырожден (degenerate_score > порога) — одна повторная
        попытка с эскалацией сэмплирования (temperature +0.15,
        repeat_penalty +0.05). Возвращает (лучший ChatResult, число ретраев).
        """
        c = self._config.compression
        chat = self._client.chat(
            system,
            user,
            max_tokens,
            temperature=c.temperature,
            top_p=c.top_p,
            repeat_penalty=c.repeat_penalty,
        )
        retries = 0
        if degenerate_score(chat.content) > DEGENERATION_THRESHOLD:
            retries = 1
            retried = self._client.chat(
                system,
                user,
                max_tokens,
                temperature=c.temperature + 0.15,
                top_p=c.top_p,
                repeat_penalty=c.repeat_penalty + 0.05,
            )
            if degenerate_score(retried.content) < degenerate_score(chat.content):
                chat = retried
        return chat, retries

    @staticmethod
    def _join_residues(residues: list[str]) -> str:
        return "\n\n".join(
            f"===== PART {i + 1} =====\n{r}" for i, r in enumerate(residues)
        )

    @staticmethod
    def _merge_tps(values: list[float], final_chat: ChatResult | None) -> float:
        vals = list(values)
        if final_chat is not None and final_chat.prompt_tps:
            vals.append(final_chat.prompt_tps)
        return sum(vals) / len(vals) if vals else 0.0

    def _log(self, doc: Document, result: CompressResult, cache_hit: bool = False) -> None:
        self._state.log_run(
            {
                "path": doc.path,
                "file_type": doc.file_type,
                "input_bytes": doc.size_bytes,
                "input_tokens": result.input_tokens,
                "chunks": result.chunks,
                "chunk_target_tokens": result.chunk_target_tokens,
                "overlap_tokens": result.overlap_tokens,
                "chunk_sizes": result.chunk_sizes,
                "chunk_residue_sizes": result.chunk_residue_sizes,
                "residue_tokens_before_final": result.residue_tokens_before_final,
                "final_residue_tokens": result.final_residue_tokens,
                "compression_ratio": round(result.compression_ratio, 2),
                "prompt_tps": round(result.prompt_tps, 2),
                "gen_tps": round(result.gen_tps, 2),
                "wall_time_sec": round(result.wall_time_sec, 2),
                "cache_hit": cache_hit or result.cache_hit,
                "skipped_reason": result.skipped_reason,
                "final_residue_exceeded": result.final_residue_exceeded,
                "final_fallback": result.final_fallback,
                "final_fallback_reason": result.final_fallback_reason,
                "tokenization_fallback": result.tokenization_fallback,
                "degenerate_retries": result.degenerate_retries,
            }
        )
