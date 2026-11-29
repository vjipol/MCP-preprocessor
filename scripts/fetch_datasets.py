#!/usr/bin/env python
"""Скачивание тестовых датасетов для ручного тестирования компрессора.

Сохраняет в tests/data/:
  - 2-3 книги Project Gutenberg (прямые URL);
  - большую JSON-структуру с логами (генерируется локально, детерминированно).

Сеть нужна только при запуске этого скрипта; сами тесты сеть не используют.
Запуск:  python -X utf8 scripts/fetch_datasets.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "tests" / "data"

GUTENBERG_BOOKS = [
    ("1342", "pride_and_prejudice.txt", "https://www.gutenberg.org/files/1342/1342-0.txt"),
    ("11", "alice_in_wonderland.txt", "https://www.gutenberg.org/files/11/11-0.txt"),
    ("84", "frankenstein.txt", "https://www.gutenberg.org/files/84/84-0.txt"),
]


def fetch_gutenberg() -> None:
    for _, filename, url in GUTENBERG_BOOKS:
        dest = DATA_DIR / filename
        if dest.exists():
            print(f"skip (exists): {dest.name}")
            continue
        print(f"download: {url}")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        print(f"  saved {dest.name} ({dest.stat().st_size} bytes)")


def generate_large_json(target_bytes: int = 2_000_000) -> None:
    """Детерминированная большая JSON-структура «сервис-логи»."""
    dest = DATA_DIR / "service_logs.json"
    if dest.exists():
        print(f"skip (exists): {dest.name}")
        return

    records = []
    size = 0
    i = 0
    services = ["auth", "billing", "search", "recommender", "notifications"]
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    while size < target_bytes:
        i += 1
        rec = {
            "ts": f"2026-09-2{i % 10}T{10 + (i % 13):02d}:{(i * 7) % 60:02d}:00Z",
            "level": levels[i % len(levels)],
            "service": services[i % len(services)],
            "trace_id": f"trace-{i:08d}",
            "user_id": f"user-{i % 10000}",
            "endpoint": f"/api/v1/{services[i % len(services)]}/{i % 97}",
            "status": 200 + (i % 5) * 100,
            "latency_ms": (i * 37) % 5000,
            "payload": {
                "request_id": f"req-{i}",
                "params": {"page": i % 50, "limit": 25, "query": f"term_{i % 500}"},
                "error": None if i % 7 else f"timeout on upstream {services[(i + 1) % len(services)]}",
            },
        }
        line = json.dumps(rec, ensure_ascii=False)
        records.append(line)
        size += len(line) + 1

    dest.write_text("[\n" + ",\n".join(records) + "\n]\n", encoding="utf-8")
    print(f"saved {dest.name} ({dest.stat().st_size} bytes, {len(records)} records)")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_gutenberg()
    generate_large_json()
    print("done. files are in tests/data/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
