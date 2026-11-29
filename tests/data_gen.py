"""Детерминированный генератор синтетического документа >100K токенов.

Смесь markdown / кода / конфигов / логов с повторяющимися сущностями, чтобы
проверять сохранение фактов при компрессии. Результат детерминирован.
"""

from __future__ import annotations

SERVICES = ["auth-service", "billing-service", "search-service", "recommender", "notifier"]
VERSIONS = ["1.4.2", "2.0.0-rc3", "3.1.7", "0.9.8"]
ENDPOINTS = [
    "/api/v1/auth/login",
    "/api/v1/billing/invoice",
    "/api/v1/search/query",
    "/api/v1/recommend/feed",
    "/api/v1/notify/send",
]
ERROR_CODES = ["E_AUTH_TIMEOUT", "E_BILL_RETRY", "E_SEARCH_EMPTY", "E_REC_COLD_START"]


def _markdown_section(i: int) -> str:
    s = SERVICES[i % len(SERVICES)]
    return (
        f"# {s} — service overview\n\n"
        f"## Purpose\n\n"
        f"The `{s}` service is responsible for a slice of the platform. "
        f"Version {VERSIONS[i % len(VERSIONS)]}, deployed on 2026-09-{10 + i % 18:02d}.\n\n"
        f"## Endpoints\n\n"
        f"- `GET {ENDPOINTS[i % len(ENDPOINTS)]}` returns entity data for `{s}`.\n"
        f"- `POST {ENDPOINTS[(i + 1) % len(ENDPOINTS)]}` mutates state.\n"
        f"- Error code `{ERROR_CODES[i % len(ERROR_CODES)]}` is raised on upstream failure.\n\n"
        f"## Constraints\n\n"
        f"1. Max payload 4 MiB per request.\n"
        f"2. P95 latency budget 120 ms.\n"
        f"3. Retry policy: exponential backoff, max 5 attempts.\n"
        f"4. Persistence is Postgres 16, table `{s.replace('-', '_')}_events`.\n"
    )


def _code_block(i: int) -> str:
    s = SERVICES[i % len(SERVICES)]
    return (
        "```python\n"
        f"class {s.title().replace('-', '')}Handler:\n"
        f"    \"\"\"Handler for {s}.\"\"\"\n"
        f"    VERSION = \"{VERSIONS[i % len(VERSIONS)]}\"\n\n"
        f"    def __init__(self, db_url: str, timeout_ms: int = 120):\n"
        f"        self.db_url = db_url\n"
        f"        self.timeout_ms = timeout_ms\n\n"
        f"    def handle_{i % 10}(self, payload: dict) -> dict:\n"
        f"        if not payload.get(\"id\"):\n"
        f"            raise ValueError(\"{ERROR_CODES[i % len(ERROR_CODES)]}\")\n"
        f"        return {{\"service\": \"{s}\", \"ok\": True, \"n\": {i}}}\n"
        "```\n"
    )


def _config_block(i: int) -> str:
    s = SERVICES[i % len(SERVICES)]
    return (
        "```yaml\n"
        f"{s}:\n"
        f"  image: registry.local/{s}:{VERSIONS[i % len(VERSIONS)]}\n"
        f"  replicas: {1 + i % 3}\n"
        f"  endpoint: {ENDPOINTS[i % len(ENDPOINTS)]}\n"
        f"  limits:\n"
        f"    cpu: \"{500 + (i % 4) * 250}m\"\n"
        f"    memory: \"{256 + (i % 5) * 128}Mi\"\n"
        f"  env:\n"
        f"    LOG_LEVEL: info\n"
        f"    RETRY_MAX: 5\n"
        f"    TIMEOUT_MS: 120\n"
        "```\n"
    )


def _log_block(i: int) -> str:
    s = SERVICES[i % len(SERVICES)]
    return (
        "```log\n"
        f"2026-09-2{i % 10}T{8 + i % 15:02d}:00:00Z INFO  {s} trace={i:08d} "
        f"method=GET path={ENDPOINTS[i % len(ENDPOINTS)]} status=200 latency_ms={(i * 13) % 250}\n"
        f"2026-09-2{i % 10}T{8 + i % 15:02d}:00:01Z WARN  {s} trace={i:08d} "
        f"error={ERROR_CODES[i % len(ERROR_CODES)]} retry={i % 5}\n"
        "```\n"
    )


def generate_synthetic_document(target_tokens: int = 110_000) -> str:
    """Сгенерировать детерминированный документ примерно на target_tokens токенов."""
    chars_per_token = 4.0
    target_chars = int(target_tokens * chars_per_token)
    blocks: list[str] = []
    i = 0
    size = 0
    while size < target_chars:
        i += 1
        for block in (_markdown_section(i), _code_block(i), _config_block(i), _log_block(i)):
            blocks.append(block)
            size += len(block)
    return "\n\n".join(blocks)
