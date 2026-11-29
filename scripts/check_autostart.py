#!/usr/bin/env python
"""Живая проверка авто-запуска llama-server через MCP-клиент (stdio, mcp SDK).

Предусловие: llama-server на 127.0.0.1:8080 ОСТАНОВЛЕН (шаг 0 проверяет это).

Сценарий:
  0) прямой GET /health — сервера быть не должно;
  1) initialize + list_tools — реестр инструментов (7 штук);
  2) compress_text — первый вызов: MCP должен сам поднять llama-server;
  3) server_status — состояние сервера модели (mode/pid/log/uptime);
  4) compress_text повторно — быстрый путь (health ok, кэш-хит);
  5) проверка скрытого запуска — у cmd.exe/llama-server.exe нет видимых окон
     (MainWindowHandle == 0); новых окон за время работы MCP не появилось.

Запуск:  python -X utf8 scripts/check_autostart.py
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

BASE_URL = "http://127.0.0.1:8080"
EXPECTED_TOOLS = {
    "compress_file",
    "compress_text",
    "inspect_chunks",
    "query_file",
    "query_text",
    "server_status",
    "start_server",
}

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Процессы, консольные окна которых не должны появляться при авто-старте.
_VISIBLE_WINDOWS_PS = (
    "Get-Process cmd,llama-server -ErrorAction SilentlyContinue | "
    "Where-Object { $_.MainWindowHandle -ne 0 } | "
    'ForEach-Object { "$($_.Id) $($_.ProcessName) $($_.MainWindowHandle)" }'
)


def visible_console_windows() -> list[str]:
    """Строки «pid имя handle» для cmd/llama-server с ВИДИМЫМ окном."""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         _VISIBLE_WINDOWS_PS],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=_NO_WINDOW,
    )
    return [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]


def _payload(result) -> dict:  # noqa: ANN001
    """Достать dict из CallToolResult (structuredContent либо JSON-текст)."""
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    for item in result.content or []:
        text = getattr(item, "text", None)
        if text:
            return json.loads(text)
    raise RuntimeError(f"пустой ответ инструмента: {result}")


def _check(name: str, condition: bool, extra: str = "") -> None:
    status = "OK " if condition else "FAIL"
    print(f"[{status}] {name}{(' — ' + extra) if extra else ''}")
    if not condition:
        raise SystemExit(1)


async def main() -> None:  # noqa: C901
    # Шаг 0: сервер должен быть остановлен.
    try:
        health = requests.get(f"{BASE_URL}/health", timeout=3).status_code
    except requests.RequestException:
        health = None
    _check("шаг 0: llama-server остановлен перед проверкой", health is None,
           f"/health → {health}" if health is not None else "/health недоступен")

    visible_before = set(visible_console_windows())
    print(f"[INFO] видимых окон cmd/llama-server до старта: {len(visible_before)}")

    params = StdioServerParameters(
        command=sys.executable,
        args=["-X", "utf8", "scripts/run_mcp_server.py"],
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("[OK ] initialize")

            # Шаг 1: реестр инструментов.
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            _check(
                "шаг 1: list_tools",
                EXPECTED_TOOLS <= names,
                f"{sorted(names)}",
            )

            text = (
                REPO_ROOT / "Bonsai_Context_Compressor_TZ.md"
            ).read_text(encoding="utf-8")[:15000]
            # Уникальный маркер: иначе повторный прогон отдаст результат из кэша
            # (cache/<sha256 текста>) и модель не будет вызвана вовсе.
            text += f"\n\n<!-- autostart check {time.strftime('%Y-%m-%d %H:%M:%S')} -->\n"

            # Шаг 2: авто-старт на первом compress_text.
            t0 = time.time()
            result = await session.call_tool(
                "compress_text", {"text": text, "source": "autostart_check"}
            )
            t1 = time.time()
            data = _payload(result)
            _check("шаг 2: compress_text при выключенном сервере", "error" not in data,
                   str(data.get("error", ""))[:200])
            print(
                f"       compress_text: input_tokens={data.get('input_tokens')} "
                f"chunks={data.get('chunks')} "
                f"final_residue_tokens={data.get('final_residue_tokens')} "
                f"ratio={data.get('compression_ratio')} "
                f"final_fallback={data.get('final_fallback')} "
                f"tokenization_fallback={data.get('tokenization_fallback')} "
                f"wall={data.get('wall_time_sec')}s cache_hit={data.get('cache_hit')}"
            )

            # Запись о запущенном нами сервере (пишет model_server).
            record_path = REPO_ROOT / ".compressor" / "server_state.json"
            record = (
                json.loads(record_path.read_text(encoding="utf-8"))
                if record_path.is_file() else {}
            )
            load_sec = float(record.get("started_at", t1)) - t0
            gen_sec = t1 - float(record.get("started_at", t0))
            print(
                f"       авто-старт: ready за {load_sec:.1f} с "
                f"(pid={record.get('pid')}, mode={record.get('mode')}, "
                f"log={record.get('log_path')}); генерация {gen_sec:.1f} с"
            )

            # Шаг 3: server_status.
            status = _payload(await session.call_tool("server_status", {}))
            print("[INFO] server_status: " + json.dumps(status, ensure_ascii=False))
            _check(
                "шаг 3: server_status — running",
                status.get("running") is True
                and status.get("started_by_us") is True
                and str(status.get("mode")).startswith("started_"),
                json.dumps(status, ensure_ascii=False)[:400],
            )

            # Шаг 4: повторный compress_text — быстрый путь + кэш.
            t2 = time.time()
            data2 = _payload(await session.call_tool(
                "compress_text", {"text": text, "source": "autostart_check"}
            ))
            t3 = time.time()
            _check("шаг 4: повторный compress_text", "error" not in data2,
                   str(data2.get("error", ""))[:200])
            print(
                f"       повторный вызов: wall={t3 - t2:.1f} с "
                f"cache_hit={data2.get('cache_hit')} (быстрый путь ensure_server)"
            )

            # Шаг 5: запуск полностью скрытый — видимых консольных окон нет.
            visible_during = visible_console_windows()
            new_windows = [line for line in visible_during
                           if line.split()[0] not in {p.split()[0] for p in visible_before}]
            print(f"[INFO] видимых окон cmd/llama-server при работе MCP: "
                  f"{len(visible_during)} {visible_during}")
            _check(
                "шаг 5: авто-старт не открывает видимых консольных окон",
                not new_windows and str(record.get("pid")) not in {
                    line.split()[0] for line in visible_during
                },
                f"новых окон: {len(new_windows)} {new_windows}",
            )

    # Финальная проверка: сервер модели остался работать.
    resp = requests.get(f"{BASE_URL}/health", timeout=5)
    _check("финал: llama-server работает после выхода MCP-клиента",
           resp.status_code == 200, f"/health → {resp.text[:60]}")

    visible_after = visible_console_windows()
    print(f"[INFO] видимых окон cmd/llama-server после выхода MCP: "
          f"{len(visible_after)} {visible_after}")
    _check("финал: видимых консольных окон не осталось", len(visible_after) == 0,
           str(visible_after))


if __name__ == "__main__":
    asyncio.run(main())
