#!/usr/bin/env python
"""Ручная live-компрессия книг Project Gutenberg из tests/data/.

Использует Compressor напрямую (НЕ через MCP stdio). Для каждой книги печатает
метрики и полный итоговый residue.

Запуск:  python -X utf8 scripts/compress_books.py
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bonsai_compressor.compressor import Compressor
from bonsai_compressor.config import load_config
from bonsai_compressor.document import read_document
from bonsai_compressor.llm_client import LLMClient, degenerate_score
from bonsai_compressor.state import StateManager
from bonsai_compressor.tokenization import TokenCounter

DATA_DIR = ROOT / "tests" / "data"

BOOKS = [
    "pride_and_prejudice.txt",
    "alice_in_wonderland.txt",
    "frankenstein.txt",
]


def main() -> int:
    cfg = load_config()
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
    comp = Compressor(cfg, client, counter, state)

    for name in BOOKS:
        path = DATA_DIR / name
        if not path.exists():
            print(f"SKIP (missing): {name}")
            continue
        doc = read_document(path)
        started = time.monotonic()
        result = comp.compress(doc)
        wall = time.monotonic() - started

        print("\n" + "=" * 78)
        print(f"BOOK: {name}")
        print(f"  input_tokens           = {result.input_tokens}")
        print(f"  chunks                 = {result.chunks}")
        print(f"  chunk_sizes            = {result.chunk_sizes}")
        print(f"  chunk_residue_sizes    = {result.chunk_residue_sizes}")
        print(f"  residue_before_final   = {result.residue_tokens_before_final}")
        print(f"  final_residue_tokens   = {result.final_residue_tokens}")
        print(f"  compression_ratio      = {result.compression_ratio}")
        print(f"  wall_time_sec          = {wall:.2f}")
        print(f"  final_residue_exceeded = {result.final_residue_exceeded}")
        print(f"  cache_hit              = {result.cache_hit}")
        print(f"  degenerate_retries     = {result.degenerate_retries}")
        print(f"  degen_score(final)     = {degenerate_score(result.content):.4f}")
        print(f"  prompt_tps             = {result.prompt_tps}")
        print(f"  gen_tps                = {result.gen_tps}")
        print("-" * 78)
        print("FINAL RESIDUE:")
        print(result.content)
        print("=" * 78)

    return 0


if __name__ == "__main__":
    sys.exit(main())
