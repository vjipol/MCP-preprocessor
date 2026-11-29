"""MCP-сервер на mcp.server.mcpserver.MCPServer (stdio-транспорт).

Замечание по версии: в окружении установлен пакет `mcp` 2.2.0, где класс
`FastMCP` из v1 переименован в `MCPServer` (from mcp.server.mcpserver import
MCPServer). Функционально это тот же сервер; ТЗ упоминало `FastMCP`, но для
совместимости с установленной версией используется `MCPServer`.

Инструменты регистрируются через явный реестр TOOL_REGISTRY — новый инструмент
добавляется одной записью в список + функцией-обработчиком (см. README).
"""

from __future__ import annotations

import threading

from mcp.server.mcpserver import MCPServer

from .compressor import Compressor
from .config import COMPRESSOR_VERSION, load_config
from .document import document_from_text, read_document
from .errors import CompressorError, LLMError, ModelServerError
from .llm_client import LLMClient
from .model_server import get_model_server
from .state import StateManager
from .tokenization import TokenCounter

# Имя и версия едины с README и config.COMPRESSOR_VERSION (она же —
# инвалидирующая кэш версия в cache_fingerprint).
SERVER_NAME = "bonsai-compression"
SERVER_VERSION = COMPRESSOR_VERSION


class _App:
    """Лениво инициализируемый граф зависимостей сервера."""

    def __init__(self) -> None:
        self.config = load_config()
        self.client = LLMClient(
            base_url=self.config.server.base_url,
            timeout_sec=self.config.server.request_timeout_sec,
            retries=self.config.server.retries,
            retry_backoff_sec=self.config.server.retry_backoff_sec,
        )
        self.counter = TokenCounter(
            client=self.client,
            cache_size=self.config.tokenization.token_cache_size,
            chars_per_token=self.config.tokenization.chars_per_token_fallback,
        )
        self.state = StateManager(self.config)
        # Авто-запуск llama-server (обработчики нештатных ситуаций — model_server.py).
        self.model_server = get_model_server(self.config)
        self.compressor = Compressor(
            self.config, self.client, self.counter, self.state, self.model_server
        )


_app: _App | None = None
_app_lock = threading.Lock()


def get_app() -> _App:
    global _app
    if _app is None:  # быстрый путь без лока
        with _app_lock:
            if _app is None:  # double-checked: два одновременных вызова → один _App
                _app = _App()
    return _app


# ------------------------------------------------------------------- handlers

def _error_response(exc: Exception) -> dict:
    if isinstance(exc, ModelServerError):
        # Структурированный ответ обработчика нештатной ситуации: code,
        # server, needs_confirmation, required_action, hint, details.
        return exc.to_dict()
    resp: dict = {"error": str(exc)}
    if isinstance(exc, LLMError):
        resp["hint"] = (
            "MCP поднимает модель сам (см. server_status / start_server); "
            "если авто-старт отключён — запустите локальный llama-server "
            "scripts/start_server.ps1 (PowerShell) или проверьте, что он уже "
            "слушает 127.0.0.1:8080."
        )
    return resp


def compress_file(path: str) -> dict:
    """Compress a local document (code, HTML, logs, JSON, text, ...) into a
    2-4K token structured residue using the local Bonsai-8B model."""
    try:
        doc = read_document(path)
        return get_app().compressor.compress(doc).to_dict()
    except CompressorError as exc:
        return _error_response(exc)


def compress_text(text: str, source: str = "<text>") -> dict:
    """Compress an arbitrary text string into a structured residue."""
    try:
        doc = document_from_text(text, source)
        return get_app().compressor.compress(doc).to_dict()
    except CompressorError as exc:
        return _error_response(exc)


def inspect_chunks(path: str) -> dict:
    """Return the chunking plan (boundaries, sizes, previews) without calling
    the model. Debug-only tool (ТЗ п.15)."""
    try:
        doc = read_document(path)
        return get_app().compressor.inspect(doc)
    except CompressorError as exc:
        return _error_response(exc)


def query_file(path: str, query: str = "") -> dict:
    """Targeted search: return ONLY the fragments of a local file that are
    relevant to `query` (per-chunk filtering + single focused answer), instead
    of a general residue. Costs one model call per chunk and shrinks the
    context far more than compress_file. An empty/blank query falls back to
    plain compression (`redirected_to_compression: true`). If nothing matches:
    `not_found: true`, `matched_chunks: 0`, content = [NOT_RELEVANT]."""
    try:
        doc = read_document(path)
        return get_app().compressor.query(doc, query)
    except CompressorError as exc:
        return _error_response(exc)


def query_text(text: str, query: str = "", source: str = "<text>") -> dict:
    """Targeted search over an arbitrary text string: returns only the parts
    relevant to `query`. Empty/blank query falls back to plain compression of
    `text` (`redirected_to_compression: true`)."""
    try:
        doc = document_from_text(text, source)
        return get_app().compressor.query(doc, query)
    except CompressorError as exc:
        return _error_response(exc)


def server_status() -> dict:
    """Report the state of the local llama-server WITHOUT starting anything:
    running, mode (external|started_gpu|started_cpu), health, model (from
    /props), expected model, port, pid, owner_process, uptime_sec, log_path and
    a human-readable detail. Use it to diagnose why a model call failed."""
    try:
        return get_app().model_server.status().to_dict()
    except CompressorError as exc:
        return _error_response(exc)


def start_server(force_ram: bool = False, force_restart: bool = False) -> dict:
    """Explicitly start (or restart) the local llama-server and return its
    status. Use it to confirm an action the agent was asked about: pass
    force_ram=true to load the model in RAM/CPU (use it when a GPU start keeps
    failing), or force_restart=true to stop a llama-server that serves a
    DIFFERENT model and start the configured one (an already-running matching
    server is left untouched). Never touches non-llama-server processes on the
    port. The server is always started in a hidden window."""
    try:
        status = get_app().model_server.ensure(
            force_ram=force_ram, force_restart=force_restart, explicit=True
        )
        return status.to_dict()
    except CompressorError as exc:
        return _error_response(exc)


# ------------------------------------------------------------ tool registry

TOOL_REGISTRY = [
    {
        "name": "compress_file",
        "description": (
            "Compress a local file into a structured 2-4K token residue using "
            "the local Bonsai-8B model. Returns input/output tokens, chunking "
            "info, compression ratio, metrics and the residue content."
        ),
        "handler": compress_file,
    },
    {
        "name": "compress_text",
        "description": (
            "Compress arbitrary text into a structured residue using the local "
            "Bonsai-8B model. Takes (text, source)."
        ),
        "handler": compress_text,
    },
    {
        "name": "inspect_chunks",
        "description": (
            "Show the chunking plan (boundaries, sizes, previews) for a local "
            "file without calling the model. Debug-only."
        ),
        "handler": inspect_chunks,
    },
    {
        "name": "query_file",
        "description": (
            "Targeted search in a local file: pass a natural-language query and "
            "get ONLY the fragments relevant to it, merged into one focused "
            "answer (much smaller than a full residue) using the local "
            "Bonsai-8B model. Returns query, matched_chunks, chunk_relevance, "
            "residue_tokens, compression_ratio and the extracted content. An "
            "empty query compresses the whole file instead "
            "(redirected_to_compression=true); no matches give not_found=true."
        ),
        "handler": query_file,
    },
    {
        "name": "query_text",
        "description": (
            "Targeted search in arbitrary text: pass (text, query, source) and "
            "get only the relevant fragments merged into one focused answer. "
            "An empty query compresses the whole text instead "
            "(redirected_to_compression=true)."
        ),
        "handler": query_text,
    },
    {
        "name": "server_status",
        "description": (
            "State of the local llama-server WITHOUT starting it: running, mode "
            "(external|started_gpu|started_cpu), health, model and expected model, "
            "port, pid, owner_process, uptime_sec, log_path, detail. Use it to "
            "diagnose a failed model call."
        ),
        "handler": server_status,
    },
    {
        "name": "start_server",
        "description": (
            "Explicitly start (or restart) the local llama-server and return its "
            "status. force_ram=true loads the model in RAM/CPU (slower; use it "
            "when a GPU start keeps failing); force_restart=true stops a "
            "llama-server that serves a DIFFERENT model and starts the configured "
            "one. A running matching server is left as is; non-llama processes are "
            "never touched."
        ),
        "handler": start_server,
    },
]


def build_server() -> MCPServer:
    server = MCPServer(
        name=SERVER_NAME,
        version=SERVER_VERSION,
        instructions=(
            "Local context preprocessor: compresses large documents into a "
            "2-4K token semantic residue via Bonsai-8B running in llama-server "
            "on 127.0.0.1. Never exposes raw chunks to external agents."
        ),
    )
    for spec in TOOL_REGISTRY:
        server.add_tool(
            spec["handler"], name=spec["name"], description=spec["description"]
        )
    return server


server = build_server()


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
