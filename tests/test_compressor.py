"""Тесты оркестратора (с моками LLM): порог, кэш, пайплайн, resume, merge."""

from __future__ import annotations

import json

import pytest

from bonsai_compressor.compressor import (
    Compressor,
    FinalOutcome,
    final_placeholder_reason,
)
from bonsai_compressor.llm_client import (
    DEGENERATION_THRESHOLD,
    ChatResult,
    degenerate_score,
)
from bonsai_compressor.state import StateManager

from fakes import FakeClient, FakeCounter, make_doc


def _large_text(n: int = 250) -> str:
    return "\n\n".join(
        f"# Section {i}\n\n" + f"Paragraph {i}. " * 150 for i in range(n)
    )


def _compressor(config, client, counter):
    state = StateManager(config)
    return Compressor(config, client, counter, state)


def test_skip_below_threshold(config, counter) -> None:
    client = FakeClient()
    comp = _compressor(config, client, counter)
    result = comp.compress(make_doc("short text " * 10))
    assert result.skipped_reason == "input_below_threshold"
    assert result.content == "short text " * 10
    assert client.calls == []
    assert result.chunks == 0
    assert result.compression_ratio == 1.0


def test_full_pipeline(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    result = comp.compress(make_doc(_large_text(250), "big.txt"))

    assert result.chunks > 1
    assert result.content
    assert result.residue_tokens_before_final > 0
    assert result.final_residue_tokens > 0
    assert result.compression_ratio > 1.0
    assert result.chunk_sizes and result.chunk_residue_sizes
    assert len(result.chunk_sizes) == result.chunks

    chunk_calls = [c for c in client.calls if "FINAL_RESIDUE" not in c["system"]]
    final_calls = [c for c in client.calls if "FINAL_RESIDUE" in c["system"]]
    assert len(chunk_calls) == result.chunks
    assert len(final_calls) == 1


def test_system_prompts_have_no_unformatted_placeholders(config, counter) -> None:
    """Регрессия: {target_tokens} обязан быть отформатирован до вызова модели."""
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    comp.compress(make_doc(_large_text(100), "fmt.txt"))
    assert client.calls, "ожидались вызовы модели"
    for call in client.calls:
        assert "{" not in call["system"] and "}" not in call["system"], (
            f"непрокинутый плейсхолдер: {call['system']!r}"
        )


def test_cache_hit(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    doc = make_doc(_large_text(100), "cache.txt")

    r1 = comp.compress(doc)
    assert r1.cache_hit is False
    n_calls = len(client.calls)

    r2 = comp.compress(doc)
    assert r2.cache_hit is True
    assert len(client.calls) == n_calls  # модель не вызывалась повторно
    assert r2.content == r1.content
    assert r2.final_residue_tokens == r1.final_residue_tokens


class _RecordingCounter(FakeCounter):
    """Счётчик, запоминающий тексты, переданные в count()."""

    def __init__(self) -> None:
        super().__init__(chars_per_token=4)
        self.texts: list[str] = []

    def count(self, text: str):  # noqa: ANN201
        self.texts.append(text)
        return super().count(text)


def test_cache_hit_does_not_tokenize_document(config, counter) -> None:
    """Кэш-хит возвращается до точной токенизации всего документа."""
    first = _compressor(config, FakeClient(residue_ratio=0.1), counter)
    doc = make_doc(_large_text(100), "cache-fast.txt")
    r1 = first.compress(doc)
    assert r1.cache_hit is False

    recorder = _RecordingCounter()
    r2 = _compressor(config, FakeClient(residue_ratio=0.1), recorder).compress(doc)

    assert r2.cache_hit is True
    assert r2.input_tokens == r1.input_tokens
    assert recorder.texts == []  # документ не токенизировался заново


def test_resume_from_checkpoint(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    doc = make_doc(_large_text(100), "resume.txt")

    r1 = comp.compress(doc)
    assert r1.cache_hit is False

    # удалить только кэш, оставить чекпоинты
    for f in config.cache_dir.glob("*.json"):
        f.unlink()
    client.calls.clear()

    r2 = comp.compress(doc)
    assert r2.cache_hit is False
    # все чанки переиспользованы из чекпоинта — вызовов модели по чанкам нет
    chunk_calls = [c for c in client.calls if "FINAL_RESIDUE" not in c["system"]]
    assert chunk_calls == []
    assert r2.residue_tokens_before_final == r1.residue_tokens_before_final


def test_final_exceeded_flag(config, counter) -> None:
    config.compression.final_residue_soft_limit = 1
    client = FakeClient(residue_ratio=0.3)
    comp = _compressor(config, client, counter)
    result = comp.compress(make_doc(_large_text(50), "flag.txt"))
    assert result.final_residue_exceeded is True


def test_hierarchical_merge_reduces(config, counter) -> None:
    client = FakeClient(residue_ratio=0.5)
    comp = _compressor(config, client, counter)
    config.model.context = 4000
    config.chunking.target_chunk_tokens = 6000
    residues = ["R" * 8000 for _ in range(5)]  # по 2000 токенов каждый
    merged, retries = comp._hierarchical_merge(residues, "src")
    assert len(merged) < len(residues)
    assert retries >= 0


def test_finalize_context_overflow_falls_back(config, counter) -> None:
    """Склейка не влезает в контекст после merge → fallback, а не HTTP 400."""
    client = FakeClient(residue_ratio=1.0)  # модель не сжимает residue
    comp = _compressor(config, client, counter)
    config.model.context = 1000
    residues = ["R" * 800 for _ in range(3)]

    outcome = comp._finalize(residues, "src")

    assert outcome.fallback is True
    assert outcome.fallback_reason == "context_overflow"
    assert outcome.content.strip()  # отдаётся склейка residue, а не заглушка
    # финальным проходом модель не вызывалась (только merge-группы)
    assert not any("FINAL_RESIDUE" in c["system"] for c in client.calls)


def test_finalize_query_context_overflow_falls_back(config, counter) -> None:
    """Query-финал при невлезающей склейке отдаёт fallback без финального прохода."""
    client = FakeClient(residue_ratio=1.0)
    comp = _compressor(config, client, counter)
    config.model.context = 1000
    relevant = ["R" * 800, "S" * 800]

    outcome, metrics = comp._finalize_query(relevant, "что где", "src")

    assert outcome.fallback is True
    assert outcome.fallback_reason == "context_overflow"
    # один вызов — reduce-группа; финальный проход с oversized-промптом не был
    assert len(client.calls) == 1
    assert metrics["prompt_tokens"] > 0


def test_result_serializable(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    result = comp.compress(make_doc(_large_text(80), "ser.txt"))
    json.dumps(result.to_dict())  # не должно бросать исключение


def test_inspect_plan_without_model(config, counter) -> None:
    client = FakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_large_text(80), "inspect.txt")
    plan = comp.inspect(doc)
    assert plan["chunks"] > 1
    assert plan["input_tokens"] > 0
    assert len(plan["chunk_plan"]) == plan["chunks"]
    assert client.calls == []  # inspect не вызывает модель
    for c in plan["chunk_plan"]:
        assert "preview" in c and "tokens" in c


def test_degenerate_score_loop_vs_normal() -> None:
    loop = "alpha beta gamma " * 40  # периодический цикл
    normal = " ".join(f"token_{i}" for i in range(100))  # уникальные слова
    assert degenerate_score(loop) > DEGENERATION_THRESHOLD
    assert degenerate_score(normal) < DEGENERATION_THRESHOLD
    assert degenerate_score("short text") == 0.0  # < 32 слов


def test_chat_payload_includes_sampling_params(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    comp.compress(make_doc(_large_text(80), "payload.txt"))
    assert client.calls
    for call in client.calls:
        assert call["top_p"] == config.compression.top_p
        assert call["repeat_penalty"] == config.compression.repeat_penalty
        assert call["temperature"] == config.compression.temperature


def test_chat_with_guard_escalates_on_degenerate(config, counter) -> None:
    clean = " ".join(f"token_{i}" for i in range(100))

    class GuardedClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(
            self, system, user, max_tokens, temperature=0.0, top_p=None, repeat_penalty=None
        ) -> ChatResult:
            self.calls.append(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                    "repeat_penalty": repeat_penalty,
                }
            )
            content = "alpha beta gamma " * 40 if len(self.calls) == 1 else clean
            return ChatResult(content=content, prompt_tokens=100, completion_tokens=100)

    client = GuardedClient()
    comp = _compressor(config, client, counter)
    chat, retries = comp._chat_with_guard("sys", "user", 1000)

    assert retries == 1
    assert len(client.calls) == 2
    assert chat.content == clean
    assert client.calls[0]["temperature"] == config.compression.temperature
    assert client.calls[1]["temperature"] == pytest.approx(
        config.compression.temperature + 0.15
    )
    assert client.calls[1]["repeat_penalty"] == pytest.approx(
        config.compression.repeat_penalty + 0.05
    )
    assert client.calls[1]["top_p"] == config.compression.top_p


# --------------------------------------------- защита финального residue


CHUNK_RESIDUE = "R" * 4000      # 1000 токенов при FakeCounter (4 символа/токен)
SHORT_FINAL = "Facts:\nok."     # заведомо короче порога _FINAL_MIN_TOKENS


class ScriptedFinalClient:
    """Модель, у которой финальный проход отвечает по сценарию.

    Чанковые вызовы всегда возвращают один и тот же residue
    (`CHUNK_RESIDUE`), финальные — по списку `final_responses` (последний
    ответ повторяется, если попыток больше, чем сценариев).
    """

    def __init__(self, final_responses: list[str]) -> None:
        self.final_responses = list(final_responses)
        self.calls: list[dict] = []
        self.final_calls = 0

    def chat(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        self.calls.append(
            {
                "system": system_prompt,
                "user": user_content,
                "temperature": temperature,
                "top_p": top_p,
                "repeat_penalty": repeat_penalty,
            }
        )
        if "[FINAL_RESIDUE]" in system_prompt:
            index = min(self.final_calls, len(self.final_responses) - 1)
            self.final_calls += 1
            content = self.final_responses[index]
        else:
            content = f"[CHUNK_SUMMARY]\n{CHUNK_RESIDUE}\n[/CHUNK_SUMMARY]"
        return ChatResult(
            content=content,
            prompt_tokens=100,
            completion_tokens=50,
            prompt_tps=100.0,
            gen_tps=50.0,
            wall_time_sec=0.1,
        )


def _doc_above_threshold() -> str:
    """Документ, который даёт минимум один чанк и residue ≥ порога."""
    return "\n\n".join(
        f"# Section {i}\n\n" + f"Paragraph {i}. " * 150 for i in range(60)
    )


def _placeholder_compress(comp: Compressor, doc):
    return comp.compress(doc)


def test_final_placeholder_reason_detects_stubs() -> None:
    """Заглушки («...», маркеры, пустые секции) распознаются, факты — нет."""
    assert final_placeholder_reason("") == "empty"
    assert final_placeholder_reason("   \n ") == "empty"
    assert final_placeholder_reason("...") == "placeholder"
    assert final_placeholder_reason("…\n- - -") == "placeholder"
    assert final_placeholder_reason("[CHUNK_SUMMARY]\n...\n[/CHUNK_SUMMARY]") == (
        "placeholder"
    )
    assert final_placeholder_reason("Scope:\n...\nFacts:\n...\n") == "placeholder"
    assert final_placeholder_reason("[NOT_RELEVANT]") is None
    assert final_placeholder_reason("Facts: value=42, path=I:\\x.py") is None


def test_final_placeholder_falls_back_to_chunk_join(config, counter) -> None:
    """Финал схлопнулся в «...» → отдаётся склейка chunk-residue, не мусор."""
    client = ScriptedFinalClient(["[FINAL_RESIDUE]\n...\n[/FINAL_RESIDUE]"])
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_above_threshold(), "collapse.txt")

    result = _placeholder_compress(comp, doc)

    assert result.final_fallback is True
    assert result.final_fallback_reason == "placeholder"
    assert result.degenerate_retries == 1          # была одна повторная попытка
    assert client.final_calls == 2                 # финал + эскалированный ретрай
    assert result.content == comp._join_residues([CHUNK_RESIDUE] * result.chunks)
    assert CHUNK_RESIDUE in result.content
    assert result.final_residue_tokens > 0
    assert result.final_residue_tokens >= result.residue_tokens_before_final * 0.9
    # second call must not call the model at all
    calls_after = len(client.calls)
    second = comp.compress(doc)
    assert second.cache_hit is True
    assert len(client.calls) == calls_after


def test_final_placeholder_retry_recovers(config, counter) -> None:
    """Заглушка на первой попытке, осмысленный ответ после эскалации."""
    good = "Facts: " + " ".join(f"item_{i}=value" for i in range(60))
    assert final_placeholder_reason(good) is None
    client = ScriptedFinalClient(
        ["[FINAL_RESIDUE]\n...\n[/FINAL_RESIDUE]", f"[FINAL_RESIDUE]\n{good}\n[/FINAL_RESIDUE]"]
    )
    comp = _compressor(config, client, counter)

    result = comp.compress(make_doc(_doc_above_threshold(), "recover.txt"))

    assert result.final_fallback is False
    assert result.content.startswith("Facts: item_0")
    assert result.degenerate_retries == 1
    assert client.final_calls == 2
    # эскалация параметров как в degeneration guard
    assert client.calls[-1]["temperature"] == pytest.approx(
        config.compression.temperature + 0.15
    )
    assert client.calls[-1]["repeat_penalty"] == pytest.approx(
        config.compression.repeat_penalty + 0.05
    )


def test_final_too_short_falls_back(config, counter) -> None:
    """Слишком короткий финал при объёмном входе → fallback с причиной too_short."""
    client = ScriptedFinalClient([f"[FINAL_RESIDUE]\n{SHORT_FINAL}\n[/FINAL_RESIDUE]"])
    comp = _compressor(config, client, counter)

    result = comp.compress(make_doc(_doc_above_threshold(), "short.txt"))

    assert result.residue_tokens_before_final >= 150
    assert result.final_fallback is True
    assert (result.final_fallback_reason or "").startswith("too_short")
    assert result.final_residue_tokens >= result.residue_tokens_before_final * 0.9


def test_short_final_accepted_for_small_residue(config, counter) -> None:
    """При малом входе (< порога) короткий осмысленный финал не считается сбоем."""

    class SmallResidueClient(ScriptedFinalClient):
        def chat(self, system_prompt, user_content, max_tokens, **kwargs) -> ChatResult:  # noqa: ANN003
            result = super().chat(system_prompt, user_content, max_tokens, **kwargs)
            if "[FINAL_RESIDUE]" not in system_prompt:
                result.content = (
                    f"[CHUNK_SUMMARY]\n{'S' * 400}\n[/CHUNK_SUMMARY]"
                )
            return result

    doc = make_doc("б" * 8000, "small.txt")   # ~2000 токенов: один чанк
    client = SmallResidueClient([f"[FINAL_RESIDUE]\n{SHORT_FINAL}\n[/FINAL_RESIDUE]"])
    comp = _compressor(config, client, counter)

    result = comp.compress(doc)

    assert result.residue_tokens_before_final < 150
    assert result.final_fallback is False
    assert result.content == SHORT_FINAL
    assert client.final_calls == 1


def test_final_empty_answer_falls_back(config, counter) -> None:
    """Пустой финал (нет содержимого) → fallback с причиной empty/placeholder."""
    # Ответ вообще без содержимого.
    client = ScriptedFinalClient([""])
    comp = _compressor(config, client, counter)
    result = comp.compress(make_doc(_doc_above_threshold(), "empty.txt"))

    assert result.final_fallback is True
    assert result.final_fallback_reason == "empty"
    assert CHUNK_RESIDUE in result.content

    # Маркеры есть, содержимого между ними нет.
    for path in config.cache_dir.glob("*.json"):
        path.unlink()
    client2 = ScriptedFinalClient(["[FINAL_RESIDUE]\n[/FINAL_RESIDUE]"])
    comp2 = _compressor(config, client2, counter)
    result2 = comp2.compress(make_doc(_doc_above_threshold(), "empty.txt"))

    assert result2.final_fallback is True
    assert result2.final_fallback_reason == "placeholder"
    assert CHUNK_RESIDUE in result2.content


def test_final_fallback_outcome_is_logged(config, counter) -> None:
    """Факт fallback'а попадает в журнал прогонов (runs.jsonl)."""
    client = ScriptedFinalClient(["[FINAL_RESIDUE]\n...\n[/FINAL_RESIDUE]"])
    comp = _compressor(config, client, counter)
    comp.compress(make_doc(_doc_above_threshold(), "log.txt"))

    runs = StateManager(config).read_runs()
    assert runs[-1]["final_fallback"] is True
    assert runs[-1]["final_fallback_reason"] == "placeholder"


def test_final_outcome_defaults() -> None:
    """FinalOutcome по умолчанию: не fallback, без ретраев и токенов."""
    outcome = FinalOutcome(content="text")
    assert outcome.fallback is False
    assert outcome.fallback_reason is None
    assert outcome.retries == 0
    assert outcome.chat is None
