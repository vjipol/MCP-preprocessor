"""Живые тесты против запущенного llama-server на 127.0.0.1:8080.

Помечены маркером `live`; если сервер недоступен — пропускаются.
Запуск:  python -X utf8 -m pytest tests/ -m live
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bonsai_compressor.compressor import Compressor
from bonsai_compressor.config import load_config
from bonsai_compressor.document import document_from_text, read_document
from bonsai_compressor.llm_client import LLMClient
from bonsai_compressor.state import StateManager
from bonsai_compressor.tokenization import TokenCounter

from data_gen import generate_synthetic_document

REPO_ROOT = Path(__file__).resolve().parents[1]
TZ_FILE = REPO_ROOT / "Bonsai_Context_Compressor_TZ.md"

pytestmark = pytest.mark.live


def _make_app(tmp_path: Path):
    cfg = load_config()
    cfg.state_dir = tmp_path / ".compressor"
    cfg.ensure_dirs()
    client = LLMClient(
        base_url=cfg.server.base_url,
        timeout_sec=cfg.server.request_timeout_sec,
        retries=cfg.server.retries,
        retry_backoff_sec=cfg.server.retry_backoff_sec,
    )
    counter = TokenCounter(
        client=client,
        cache_size=cfg.tokenization.token_cache_size,
        chars_per_token=cfg.tokenization.chars_per_token_fallback,
    )
    state = StateManager(cfg)
    return cfg, client, Compressor(cfg, client, counter, state)


def _require_server(client: LLMClient) -> None:
    if not client.health():
        pytest.skip("llama-server недоступен на 127.0.0.1:8080")


def test_live_compress_tz_file(tmp_path: Path) -> None:
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    doc = read_document(TZ_FILE)
    result = comp.compress(doc)

    assert result.input_tokens > 2000
    assert result.content.strip()
    assert result.final_residue_tokens > 0
    assert result.compression_ratio > 1.0


def test_live_big_document_100k(tmp_path: Path) -> None:
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    text = generate_synthetic_document()
    doc = document_from_text(text, "synthetic_100k.txt")

    result = comp.compress(doc)

    assert result.input_tokens > 100_000
    assert result.chunks >= 5
    assert result.content.strip()
    # итог в 2-4K, либо превышение явно помечено флагом
    assert (
        result.final_residue_tokens <= cfg.compression.final_residue_soft_limit
        or result.final_residue_exceeded
    )

    print(
        "\n[BIG-DOC METRICS] "
        f"input_tokens={result.input_tokens} chunks={result.chunks} "
        f"residue_before_final={result.residue_tokens_before_final} "
        f"final={result.final_residue_tokens} ratio={result.compression_ratio} "
        f"wall={result.wall_time_sec}s prompt_tps={result.prompt_tps} gen_tps={result.gen_tps} "
        f"exceeded={result.final_residue_exceeded} cache_hit={result.cache_hit}"
    )


def test_live_cache_hit(tmp_path: Path) -> None:
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    doc = document_from_text(generate_synthetic_document(target_tokens=30_000), "cache_live.txt")

    r1 = comp.compress(doc)
    assert r1.cache_hit is False
    r2 = comp.compress(doc)
    assert r2.cache_hit is True
    assert r2.content == r1.content


def test_live_inspect_chunks(tmp_path: Path) -> None:
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    doc = read_document(TZ_FILE)
    plan = comp.inspect(doc)
    assert plan["input_tokens"] > 0
    assert plan["chunks"] >= 1
    assert len(plan["chunk_plan"]) == plan["chunks"]


# --------------------------------------------------------------- точечный поиск


def test_live_query_tz_file(tmp_path: Path) -> None:
    """query по ТЗ: возвращаются только релевантные фрагменты."""
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    doc = read_document(TZ_FILE)
    query = "Какие параметры llama-server заданы и какой целевой размер финального residue?"

    result = comp.query(doc, query)

    assert result["query"] == query
    assert result["redirected_to_compression"] is False
    assert result["chunks"] >= 1
    assert len(result["chunk_relevance"]) == result["chunks"]
    assert result["content"].strip()
    assert result["residue_tokens"] > 0
    assert result["compression_ratio"] > 1.0

    print(
        "\n[QUERY TZ METRICS] "
        f"input_tokens={result['input_tokens']} chunks={result['chunks']} "
        f"matched={result['matched_chunks']} not_found={result['not_found']} "
        f"residue_tokens={result['residue_tokens']} ratio={result['compression_ratio']} "
        f"wall={result['wall_time_sec']}s retries={result['degenerate_retries']} "
        f"cache_hit={result['cache_hit']}"
    )
    print("[QUERY TZ CONTENT]\n" + result["content"])


def test_live_query_empty_redirects_to_compression(tmp_path: Path) -> None:
    """Пустой запрос на живом сервере → обычная компрессия."""
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    doc = read_document(TZ_FILE)

    plain = comp.compress(doc)
    result = comp.query(doc, "   ")

    assert result["redirected_to_compression"] is True
    assert result["content"] == plain.content
    assert result["residue_tokens"] == plain.final_residue_tokens
    print(
        "\n[QUERY REDIRECT METRICS] "
        f"residue_tokens={result['residue_tokens']} "
        f"compression_ratio={result['compression_ratio']} cache_hit={result['cache_hit']}"
    )


def test_live_query_narrow_beats_full_compression(tmp_path: Path) -> None:
    """Узкий запрос по большой книге даёт ответ заметно меньше обычной компрессии."""
    cfg, client, comp = _make_app(tmp_path)
    _require_server(client)
    book = REPO_ROOT / "tests" / "data" / "frankenstein.txt"
    if not book.is_file():
        pytest.skip("нет tests/data/frankenstein.txt")
    doc = read_document(book)
    query = "Кто такой Уильям и как он погиб?"

    full = comp.compress(doc)
    targeted = comp.query(doc, query)

    assert targeted["redirected_to_compression"] is False
    assert targeted["residue_tokens"] < full.final_residue_tokens

    print(
        "\n[QUERY BOOK METRICS] "
        f"input_tokens={targeted['input_tokens']} chunks={targeted['chunks']} "
        f"matched={targeted['matched_chunks']} not_found={targeted['not_found']} "
        f"residue_tokens={targeted['residue_tokens']} "
        f"full_residue_tokens={full.final_residue_tokens} "
        f"wall={targeted['wall_time_sec']}s retries={targeted['degenerate_retries']}"
    )
    print("[QUERY BOOK CONTENT]\n" + targeted["content"])
