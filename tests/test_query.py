"""Тесты точечного поиска (query_file / query_text) с моками LLM, без сети.

Покрывают: редирект пустого запроса на обычную компрессию, фильтрацию
нерелевантных чанков, отсутствие совпадений, изоляцию кэша/чекпоинтов по
запросу, кэш-хит по тому же запросу.
"""

from __future__ import annotations

import json
import re

import pytest

from bonsai_compressor.chunking import chunk_text
from bonsai_compressor.compressor import Compressor, normalize_query
from bonsai_compressor.llm_client import ChatResult
from bonsai_compressor.prompts import NOT_RELEVANT_SENTINEL
from bonsai_compressor.state import StateManager

from fakes import FakeClient, make_doc

REQUIRED_QUERY_FIELDS = {
    "source",
    "query",
    "redirected_to_compression",
    "not_found",
    "input_tokens",
    "chunks",
    "matched_chunks",
    "chunk_relevance",
    "residue_tokens",
    "compression_ratio",
    "content",
    "final_fallback",
    "final_fallback_reason",
    "wall_time_sec",
    "prompt_tps",
    "gen_tps",
    "degenerate_retries",
    "cache_hit",
}


def _extract_query(user_content: str) -> str:
    match = re.search(r"ЗАПРОС АГЕНТА: (.*)", user_content)
    return match.group(1).strip() if match else ""


class QueryFakeClient:
    """Модель, отбирающая фрагменты: релевантно ⟺ строка запроса есть в чанке."""

    def __init__(self) -> None:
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
        assert "{" not in system_prompt and "}" not in system_prompt, (
            f"непрокинутый плейсхолдер: {system_prompt!r}"
        )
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
        if "[FINAL_RESIDUE]" in system_prompt:
            # сколько релевантных фрагментов дошло до сборки и по какому запросу
            body = f"MATCHED:{user_content.count('Facts:')} QUERY:{_extract_query(user_content)}"
            return self._result(f"[FINAL_RESIDUE]\n{body}\n[/FINAL_RESIDUE]")

        query = _extract_query(user_content)
        fragment = user_content.rsplit("Фрагмент:\n", 1)[-1]
        if query and query in fragment:
            body = f"Scope:\n...\nFacts:\n{query} value=42\nLocations:\n...\n"
            return self._result(f"[RELEVANT]\n{body}[/RELEVANT]")
        return self._result(NOT_RELEVANT_SENTINEL)

    @staticmethod
    def _result(content: str) -> ChatResult:
        return ChatResult(
            content=content,
            prompt_tokens=100,
            completion_tokens=50,
            prompt_tps=100.0,
            gen_tps=50.0,
            wall_time_sec=0.1,
        )

    @property
    def final_calls(self) -> list[dict]:
        return [c for c in self.calls if "[FINAL_RESIDUE]" in c["system"]]

    @property
    def select_calls(self) -> list[dict]:
        return [c for c in self.calls if "[FINAL_RESIDUE]" not in c["system"]]


def _compressor(config, client, counter) -> Compressor:
    return Compressor(config, client, counter, StateManager(config))


def _query_config(config, counter):
    """Мелкие чанки, чтобы документ разбивался на несколько штук."""
    config.chunking.target_chunk_tokens = 300
    config.chunking.overlap_tokens = 20
    return config


def _doc_text(needles: dict[int, str], repeat: int = 25) -> str:
    """6 секций; в указанные секции добавлена строка-иголка.

    `repeat` задаёт длину секции: при малом значении документ получается
    коротким (несколько чанков при мелком target_chunk_tokens), при большом —
    длиннее порога min_input_tokens.
    """
    blocks = []
    for i in range(6):
        filler = f"Section {i} filler sentence about topic {i}. " * repeat
        needle = f" {needles[i]}\n" if i in needles else ""
        blocks.append(f"# Section {i}\n\n{filler}{needle}")
    return "\n".join(blocks)


def _chunk_relevance_expected(cfg, counter, doc, query: str) -> list[bool]:
    chunks = chunk_text(
        doc.text,
        doc.file_type,
        cfg.chunking.target_chunk_tokens,
        cfg.chunking.overlap_tokens,
        counter,
    )
    return [query in c.text for c in chunks]


# --------------------------------------------------------------- redirect


def test_empty_query_redirects_to_compression(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({}, repeat=60), "redirect.txt")

    plain = comp.compress(doc)
    result = comp.query(doc, "")

    assert result["redirected_to_compression"] is True
    assert result["query"] == ""
    assert result["not_found"] is False
    assert result["matched_chunks"] == 0
    assert result["content"] == plain.content
    assert result["residue_tokens"] == plain.final_residue_tokens
    assert result["input_tokens"] == plain.input_tokens
    assert result["chunks"] == plain.chunks
    assert REQUIRED_QUERY_FIELDS <= set(result)


def test_whitespace_query_redirects_to_compression(config, counter) -> None:
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({}), "blank.txt")

    result = comp.query(doc, "   \n\t  ")
    assert result["redirected_to_compression"] is True
    assert result["content"] == comp.compress(doc).content


def test_empty_query_uses_regular_cache_and_checkpoint(config, counter) -> None:
    """Пустой query не создаёт query-кэш/чекпоинт — работает обычный путь."""
    client = FakeClient(residue_ratio=0.1)
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({}, repeat=60), "regular.txt")

    comp.query(doc, " ")

    cache_files = list(config.cache_dir.glob("*.json"))
    checkpoint_files = list(config.checkpoints_dir.glob("*.json"))
    assert len(cache_files) == 1
    assert len(checkpoint_files) == 1
    assert checkpoint_files[0].name == f"{doc.sha256[:32]}.json"


# --------------------------------------------------------------- filtering


def test_query_keeps_relevant_and_drops_irrelevant(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({1: "NEEDLE_ALPHA", 4: "NEEDLE_ALPHA"}), "q.txt")

    expected = _chunk_relevance_expected(
        config, counter, doc, "NEEDLE_ALPHA"
    )
    assert len(expected) > 2, "тест требует несколько чанков"
    assert any(expected) and not all(expected), "нужны и релевантные, и нет"

    result = comp.query(doc, "NEEDLE_ALPHA")

    assert result["redirected_to_compression"] is False
    assert result["not_found"] is False
    assert result["chunk_relevance"] == expected
    assert result["matched_chunks"] == sum(expected)
    assert len(result["chunk_relevance"]) == result["chunks"]
    # в сборку ушли только релевантные фрагменты: их число совпало,
    # а итоговый ответ содержит данные по запросу, но не sentinel
    assert result["content"].startswith(f"MATCHED:{sum(expected)} ")
    assert "QUERY:NEEDLE_ALPHA" in result["content"]
    assert len(client.final_calls) == 1
    assert NOT_RELEVANT_SENTINEL not in result["content"]


def test_query_all_irrelevant_not_found(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({}), "nothing.txt")

    result = comp.query(doc, "НЕТ_ТАКОЙ_СТРОКИ_В_ДОКУМЕНТЕ")

    assert result["not_found"] is True
    assert result["matched_chunks"] == 0
    assert result["chunk_relevance"] == [False] * result["chunks"]
    assert result["content"] == NOT_RELEVANT_SENTINEL
    assert result["residue_tokens"] > 0
    assert client.final_calls == []  # сборка не вызывается, если нечего собирать
    assert len(client.select_calls) == result["chunks"]


def test_query_normalizes_whitespace_in_query(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({2: "NEEDLE_ALPHA"}), "norm.txt")

    a = comp.query(doc, "NEEDLE_ALPHA")
    b = comp.query(doc, "  NEEDLE_ALPHA  ")

    assert a["query"] == b["query"] == "NEEDLE_ALPHA"
    assert b["cache_hit"] is True  # нормализация даёт тот же ключ кэша
    assert a["content"] == b["content"]
    assert normalize_query("a  b\n c") == "a b c"


# --------------------------------------------------------------- isolation


def test_two_queries_are_isolated(config, counter) -> None:
    """Разные запросы по одному документу не переиспользуют кэш и чекпоинты."""
    _query_config(config, counter)
    query_a, query_b = "NEEDLE_ALPHA", "OTHER_BETA"
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(
        _doc_text({0: query_a, 5: query_b}), "two_queries.txt"
    )

    expected_a = _chunk_relevance_expected(config, counter, doc, query_a)
    expected_b = _chunk_relevance_expected(config, counter, doc, query_b)

    result_a = comp.query(doc, query_a)
    calls_after_a = len(client.calls)

    result_b = comp.query(doc, query_b)

    # чужой кэш не переиспользован: модель вызывалась и для второго запроса
    assert len(client.calls) > calls_after_a
    assert result_b["cache_hit"] is False
    assert result_a["cache_hit"] is False

    # разные запросы → разные отборы и разные результаты
    assert result_a["chunk_relevance"] == expected_a
    assert result_b["chunk_relevance"] == expected_b
    assert result_a["chunk_relevance"] != result_b["chunk_relevance"]
    assert result_a["content"] != result_b["content"]
    assert result_a["query"] == query_a and result_b["query"] == query_b

    # два изолированных кэша и два изолированных чекпоинта
    assert len(list(config.cache_dir.glob("*.json"))) == 2
    names = sorted(p.name for p in config.checkpoints_dir.glob("*.json"))
    assert len(names) == 2
    assert all(name.startswith(doc.sha256[:24] + "-q") for name in names)
    assert all(name.endswith(".json") for name in names)
    assert names[0] != names[1]


def test_query_cache_hit_does_not_call_model(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({3: "NEEDLE_ALPHA"}), "hit.txt")

    first = comp.query(doc, "NEEDLE_ALPHA")
    calls = len(client.calls)
    second = comp.query(doc, "NEEDLE_ALPHA")

    assert second["cache_hit"] is True
    assert len(client.calls) == calls
    assert second["content"] == first["content"]
    assert second["matched_chunks"] == first["matched_chunks"]


def test_query_reuses_own_checkpoint_after_cache_clear(config, counter) -> None:
    """После удаления кэша query-прогон доиспользует свои чекпоинты (resume)."""
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({1: "NEEDLE_ALPHA"}), "resume.txt")

    first = comp.query(doc, "NEEDLE_ALPHA")
    for path in config.cache_dir.glob("*.json"):
        path.unlink()
    client.calls.clear()

    second = comp.query(doc, "NEEDLE_ALPHA")

    assert second["chunk_relevance"] == first["chunk_relevance"]
    assert second["matched_chunks"] == first["matched_chunks"]
    assert client.select_calls == []  # все чанки взяты из чекпоинта
    assert len(client.final_calls) == 1


# --------------------------------------------------------------- result shape


def test_query_result_is_json_serializable(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({2: "NEEDLE_ALPHA"}), "json.txt")

    result = comp.query(doc, "NEEDLE_ALPHA")
    json.dumps(result)  # не должно бросать исключение
    assert REQUIRED_QUERY_FIELDS <= set(result)
    assert result["chunks"] == len(result["chunk_sizes"])
    assert result["chunks"] == len(result["chunk_relevance"])
    assert result["compression_ratio"] > 0
    assert len(result["chunk_residue_sizes"]) == result["chunks"]
    assert result["final_fallback"] is False
    assert result["final_fallback_reason"] is None


# ------------------------------------------------- финальный проход (заглушки)


class PlaceholderFinalQueryClient(QueryFakeClient):
    """Отбор как у QueryFakeClient, но финальная сборка всегда даёт заглушку."""

    def chat(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
    ) -> ChatResult:
        result = super().chat(
            system_prompt, user_content, max_tokens, temperature, top_p, repeat_penalty
        )
        if "[FINAL_RESIDUE]" in system_prompt:
            result.content = "[FINAL_RESIDUE]\n...\n[/FINAL_RESIDUE]"
        return result


def test_query_final_placeholder_falls_back(config, counter) -> None:
    """Схлопнутая в «...» сборка → склейка релевантных фрагментов, не мусор."""
    _query_config(config, counter)
    client = PlaceholderFinalQueryClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({1: "NEEDLE_ALPHA", 3: "NEEDLE_ALPHA"}), "ph.txt")

    result = comp.query(doc, "NEEDLE_ALPHA")

    assert result["matched_chunks"] >= 1
    assert result["not_found"] is False
    assert result["final_fallback"] is True
    assert result["final_fallback_reason"] == "placeholder"
    assert "NEEDLE_ALPHA" in result["content"]
    assert "Facts:" in result["content"]
    assert result["residue_tokens"] > 0
    assert len(client.final_calls) == 2        # финал + эскалированный ретрай
    # в кэш ушёл именно осмысленный результат (fallback), а не заглушка
    cached = comp.query(doc, "NEEDLE_ALPHA")
    assert cached["cache_hit"] is True
    assert cached["content"] == result["content"]
    assert cached["final_fallback"] is True


def test_query_final_placeholder_retry_recovers(config, counter) -> None:
    """Вторая (эскалированная) попытка сборки дала осмысленный ответ."""

    class RecoveringClient(PlaceholderFinalQueryClient):
        def __init__(self) -> None:
            super().__init__()
            self.final_attempts = 0

        def chat(self, system_prompt, user_content, max_tokens, **kwargs):  # noqa: ANN003
            result = QueryFakeClient.chat(
                self, system_prompt, user_content, max_tokens, **kwargs
            )
            if "[FINAL_RESIDUE]" in system_prompt:
                self.final_attempts += 1
                if self.final_attempts == 1:
                    result.content = "[FINAL_RESIDUE]\n...\n[/FINAL_RESIDUE]"
            return result

    _query_config(config, counter)
    client = RecoveringClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({2: "NEEDLE_ALPHA"}), "recover_q.txt")

    result = comp.query(doc, "NEEDLE_ALPHA")

    assert result["final_fallback"] is False
    assert result["content"].startswith("MATCHED:")
    assert result["degenerate_retries"] == 1
    assert client.final_attempts == 2
    assert client.final_calls[-1]["temperature"] == pytest.approx(
        config.compression.temperature + 0.15
    )


def test_query_logs_run_with_mode(config, counter) -> None:
    _query_config(config, counter)
    client = QueryFakeClient()
    comp = _compressor(config, client, counter)
    doc = make_doc(_doc_text({4: "NEEDLE_ALPHA"}), "log.txt")

    comp.query(doc, "NEEDLE_ALPHA")
    runs = [r for r in StateManager(config).read_runs() if r.get("mode") == "query"]
    assert len(runs) == 1
    assert runs[0]["query"] == "NEEDLE_ALPHA"
    assert runs[0]["matched_chunks"] >= 1


# --------------------------------------------------------------- MCP surface


def test_server_exposes_query_tools() -> None:
    """Новые инструменты зарегистрированы, существующие не тронуты."""
    import asyncio

    from bonsai_compressor.server import TOOL_REGISTRY, build_server

    async def listed() -> dict:
        return {t.name: t for t in await build_server().list_tools()}

    tools = asyncio.run(listed())
    assert {"compress_file", "compress_text", "inspect_chunks"} <= set(tools)
    assert {"query_file", "query_text"} <= set(tools)

    file_schema = tools["query_file"].input_schema
    assert set(file_schema["properties"]) == {"path", "query"}
    assert file_schema["required"] == ["path"]

    text_schema = tools["query_text"].input_schema
    assert set(text_schema["properties"]) == {"text", "query", "source"}
    assert text_schema["required"] == ["text"]

    # реестр аддитивен: три исходных инструмента идут первыми, без изменений
    assert [spec["name"] for spec in TOOL_REGISTRY][:3] == [
        "compress_file",
        "compress_text",
        "inspect_chunks",
    ]


def _patch_app(monkeypatch, comp) -> None:
    """Подменить граф зависимостей сервера (сеть не нужна)."""
    from bonsai_compressor import server as server_mod

    class _FakeApp:
        def __init__(self, compressor) -> None:
            self.compressor = compressor

    monkeypatch.setattr(server_mod, "get_app", lambda: _FakeApp(comp))


def test_query_text_handler_empty_query_redirects(
    monkeypatch, config, counter
) -> None:
    from bonsai_compressor.server import query_text

    client = FakeClient(residue_ratio=0.1)
    _patch_app(monkeypatch, _compressor(config, client, counter))
    text = _doc_text({}, repeat=60)

    result = query_text(text, "  ", source="handler.txt")

    assert result["redirected_to_compression"] is True
    assert result["source"] == "handler.txt"
    assert result["content"] == query_text(text, "", source="handler.txt")["content"]


def test_query_file_handler_with_query(monkeypatch, tmp_path, config, counter) -> None:
    from bonsai_compressor.server import query_file

    _query_config(config, counter)
    client = QueryFakeClient()
    _patch_app(monkeypatch, _compressor(config, client, counter))
    path = tmp_path / "handler_doc.txt"
    path.write_text(_doc_text({1: "NEEDLE_ALPHA"}), encoding="utf-8")

    result = query_file(str(path), "NEEDLE_ALPHA")

    assert result["redirected_to_compression"] is False
    assert result["matched_chunks"] >= 1
    assert result["not_found"] is False
    assert result["source"] == str(path)


def test_query_file_handler_missing_file(monkeypatch, config, counter) -> None:
    from bonsai_compressor.server import query_file

    _patch_app(monkeypatch, _compressor(config, QueryFakeClient(), counter))
    result = query_file("no_such_file_12345.txt", "что-нибудь")
    assert "error" in result
