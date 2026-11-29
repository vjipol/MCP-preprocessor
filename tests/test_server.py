"""Тесты MCP-сервера: реестр инструментов, stdio list_tools, ошибки."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from bonsai_compressor.errors import InputFileError, LLMError
from bonsai_compressor.server import _error_response, build_server

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tool_registry_has_three_tools() -> None:
    async def run() -> set[str]:
        tools = await build_server().list_tools()
        return {t.name for t in tools}

    names = asyncio.run(run())
    assert {"compress_file", "compress_text", "inspect_chunks"} <= names


def test_error_response_hint() -> None:
    resp = _error_response(LLMError("модель недоступна"))
    assert resp["error"]
    assert "start_server.ps1" in resp["hint"]

    resp2 = _error_response(InputFileError("нет файла"))
    assert resp2["error"]
    assert "hint" not in resp2


def test_stdio_list_tools() -> None:
    """Прогон настоящего stdio-сервера через MCP-клиент (без сети/GPU)."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run() -> set[str]:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-X", "utf8", "scripts/run_mcp_server.py"],
            cwd=str(REPO_ROOT),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return {t.name for t in result.tools}

    names = asyncio.run(run())
    assert {"compress_file", "compress_text", "inspect_chunks"} <= names
