"""Загрузка конфигурации: config.yaml + переопределения через переменные окружения BCC_*."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _PROJECT_ROOT / "config.yaml"

# Единственный источник версии компрессора: входит в cache_fingerprint (бамп
# инвалидирует старый кэш и чекпоинты) и публикуется как версия MCP-сервера
# (server.SERVER_VERSION).
COMPRESSOR_VERSION = "1.2.0"


def resolve_project_path(value: str | os.PathLike) -> str:
    """Привести путь из конфига к абсолютному.

    Абсолютный путь возвращается как есть (так работают переменные окружения
    BCC_*), относительный раскрывается от корня проекта — поэтому репозиторий
    можно переносить на другой диск/машину, не правя конфиг.
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((_PROJECT_ROOT / path).resolve())


@dataclass
class ServerConfig:
    base_url: str = "http://127.0.0.1:8080"
    request_timeout_sec: int = 900
    retries: int = 3
    retry_backoff_sec: float = 2.0


@dataclass
class ModelConfig:
    name: str = "Bonsai-8B-Q1_0"
    context: int = 32768


@dataclass
class ChunkingConfig:
    target_chunk_tokens: int = 16000
    overlap_tokens: int = 400


@dataclass
class CompressionConfig:
    chunk_residue_target_tokens: int = 1200
    chunk_residue_max_tokens: int = 1800
    final_residue_target_tokens: int = 3000
    final_residue_max_tokens: int = 4200
    final_residue_soft_limit: int = 4000
    # Bonsai-8B Q1_0 при temperature=0.0 на длинной генерации входит в цикл
    # повтора (degen-метрика 1.7-8.5). Валидировано на живом сервере: t=0.3.
    temperature: float = 0.3
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    # Документ меньше этого числа токенов не сжимается моделью —
    # возвращается исходный текст с skipped_reason (см. README).
    min_input_tokens: int = 2000


@dataclass
class TokenizationConfig:
    chars_per_token_fallback: float = 4.0
    token_cache_size: int = 4096


@dataclass
class ServerLaunchConfig:
    """Параметры авто-запуска llama-server (см. model_server.py).

    Отдельная секция `server_launch` — существующая секция `server` описывает
    HTTP-клиент к уже работающему серверу и не менялась.
    """

    auto_start: bool = True
    # Относительные пути раскрываются от корня проекта (см. resolve_project_path),
    # абсолютные — через переменные окружения BCC_LLAMA_BIN / BCC_MODEL_PATH.
    llama_bin: str = r"vendor/llama.cpp/bin/cuda/llama-server.exe"
    model_path: str = r"models/Bonsai-8B/Bonsai-8B-Q1_0.gguf"
    port: int = 8080
    ctx: int = 32768
    gpu_layers: int = 99
    startup_timeout_sec: int = 180
    health_poll_sec: float = 1.0
    # Один автоматический ретрай в RAM (-ngl 0), если GPU-старт упал по факту
    # (exit-код/лог: нехватка VRAM). Пробу свободной VRAM (nvidia-smi) не делаем:
    # в окружении MCP NVML не инициализируется, проверка бесполезна.
    allow_ram_fallback: bool = True
    keep_alive_on_exit: bool = True
    # Отвязка от Job Object клиента MCP (Windows): "auto" | "always" | "never".
    # MCP SDK при stdio-транспорте кладёт процесс сервера в Job Object с
    # KILL_ON_JOB_CLOSE и при закрытии сессии убивает всё дерево — включая
    # запущенный нами llama-server. "auto" сначала пробует обычный запуск с
    # CREATE_BREAKAWAY_FROM_JOB, а если job это запрещает и keep_alive_on_exit
    # включён — запускает сервер отдельно (через WMI), чтобы он пережил выход.
    detach_from_job: str = "auto"
    extra_args: list[str] = field(
        default_factory=lambda: [
            "-fa",
            "on",
            "--no-cache-prompt",
            "--temp",
            "0.5",
            "--top-p",
            "0.85",
            "--top-k",
            "20",
            "--min-p",
            "0",
            "--reasoning-budget",
            "0",
            "--reasoning-format",
            "none",
        ]
    )


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    tokenization: TokenizationConfig = field(default_factory=TokenizationConfig)
    server_launch: ServerLaunchConfig = field(default_factory=ServerLaunchConfig)
    state_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / ".compressor")
    runs_log_name: str = "runs.jsonl"
    # Версия входит в cache_fingerprint: бамп инвалидирует старый кэш и
    # чекпоинты (например, после исправления дублирования контента в
    # жёстком разбиении длинных строк).
    version: str = COMPRESSOR_VERSION

    @property
    def checkpoints_dir(self) -> Path:
        return self.state_dir / "checkpoints"

    @property
    def cache_dir(self) -> Path:
        return self.state_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def runs_log_path(self) -> Path:
        return self.state_dir / self.runs_log_name

    @property
    def server_state_path(self) -> Path:
        """JSON с записью о сервере, запущенном нами (pid/mode/log/started_at)."""
        return self.state_dir / "server_state.json"

    def ensure_dirs(self) -> None:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def cache_fingerprint(self) -> str:
        """Параметры, влияющие на результат компрессии (для cache key)."""
        c = self.compression
        ch = self.chunking
        return (
            f"v={self.version};model={self.model.name};ctx={self.model.context};"
            f"chunk={ch.target_chunk_tokens};overlap={ch.overlap_tokens};"
            f"chunk_res={c.chunk_residue_max_tokens};final_res={c.final_residue_max_tokens};"
            f"temp={c.temperature};top_p={c.top_p};rep_pen={c.repeat_penalty};"
            f"min_in={c.min_input_tokens}"
        )


def _env_bool(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _apply_env(config: Config) -> None:
    env = os.environ
    if "BCC_BASE_URL" in env:
        config.server.base_url = env["BCC_BASE_URL"]
    if "BCC_CONTEXT" in env:
        config.model.context = int(env["BCC_CONTEXT"])
    if "BCC_CHUNK_TOKENS" in env:
        config.chunking.target_chunk_tokens = int(env["BCC_CHUNK_TOKENS"])
    if "BCC_OVERLAP_TOKENS" in env:
        config.chunking.overlap_tokens = int(env["BCC_OVERLAP_TOKENS"])
    if "BCC_MIN_INPUT_TOKENS" in env:
        config.compression.min_input_tokens = int(env["BCC_MIN_INPUT_TOKENS"])
    if "BCC_STATE_DIR" in env:
        config.state_dir = Path(env["BCC_STATE_DIR"])

    # --- авто-запуск llama-server (model_server.py) ---
    launch = config.server_launch
    if "BCC_AUTO_START" in env:
        launch.auto_start = _env_bool(env["BCC_AUTO_START"])
    if "BCC_LLAMA_BIN" in env:
        launch.llama_bin = env["BCC_LLAMA_BIN"]
    if "BCC_MODEL_PATH" in env:
        launch.model_path = env["BCC_MODEL_PATH"]
    if "BCC_PORT" in env:
        launch.port = int(env["BCC_PORT"])
    if "BCC_CTX" in env:
        launch.ctx = int(env["BCC_CTX"])
    if "BCC_NGL" in env:
        launch.gpu_layers = int(env["BCC_NGL"])
    if "BCC_STARTUP_TIMEOUT_SEC" in env:
        launch.startup_timeout_sec = int(env["BCC_STARTUP_TIMEOUT_SEC"])
    if "BCC_HEALTH_POLL_SEC" in env:
        launch.health_poll_sec = float(env["BCC_HEALTH_POLL_SEC"])
    if "BCC_ALLOW_RAM_FALLBACK" in env:
        launch.allow_ram_fallback = _env_bool(env["BCC_ALLOW_RAM_FALLBACK"])
    if "BCC_KEEP_ALIVE_ON_EXIT" in env:
        launch.keep_alive_on_exit = _env_bool(env["BCC_KEEP_ALIVE_ON_EXIT"])
    if "BCC_DETACH_FROM_JOB" in env:
        launch.detach_from_job = env["BCC_DETACH_FROM_JOB"].strip().lower()
    if "BCC_EXTRA_ARGS" in env:
        launch.extra_args = env["BCC_EXTRA_ARGS"].split()


def _normalize_paths(config: Config) -> None:
    """Развернуть относительные пути конфигурации от корня проекта."""
    config.server_launch.llama_bin = resolve_project_path(config.server_launch.llama_bin)
    config.server_launch.model_path = resolve_project_path(config.server_launch.model_path)
    config.state_dir = Path(resolve_project_path(config.state_dir))


def load_config(path: str | os.PathLike | None = None) -> Config:
    config = Config()
    cfg_path = Path(path) if path else _DEFAULT_CONFIG
    if yaml is not None and cfg_path.is_file():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for section_name, section in (
            ("server", config.server),
            ("model", config.model),
            ("chunking", config.chunking),
            ("compression", config.compression),
            ("tokenization", config.tokenization),
            ("server_launch", config.server_launch),
        ):
            values = raw.get(section_name) or {}
            for key, value in values.items():
                if hasattr(section, key):
                    setattr(section, key, value)
        paths = raw.get("paths") or {}
        if paths.get("state_dir"):
            config.state_dir = _PROJECT_ROOT / paths["state_dir"]
        log_cfg = raw.get("logging") or {}
        if log_cfg.get("runs_log"):
            config.runs_log_name = log_cfg["runs_log"]
    _apply_env(config)
    _normalize_paths(config)
    config.ensure_dirs()
    return config
