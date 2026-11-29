"""Авто-запуск и диагностика локального llama-server (аддитивно к MCP-серверу).

Задача модуля — избавить вызывающего агента от ручного запуска модели: перед
первым обращением к Bonsai вызывается `ensure_server()`, который проверяет
`/health` и, если сервера нет, поднимает `llama-server.exe` сам.

Публичный API:
    ensure_server(config, ...) -> ServerStatus   гарантировать работу модели;
    status(config) -> ServerStatus               состояние без запуска;
    shutdown(config)                             завершить «наш» процесс при выходе.
    get_model_server(config) -> ModelServer      инстанс (single-flight-замок).

Обработчики нештатных ситуаций (нумерация из постановки задачи):

  1. /health отвечает  → ничего не запускаем, mode=external|started_*.
  2. порт занят, /health молчит (чужой процесс) → ошибка `port_busy`
     с pid/именем процесса; посторонние процессы НИКОГДА не завершаются.
  3. на порту llama-server с другой моделью → `needs_confirmation` (ошибка
     `model_mismatch`) с предложением `start_server(force_restart=true)`.
  4. нет llama-server.exe → ошибка `binary_missing` (подсказка BCC_LLAMA_BIN).
  5. нет файла модели → ошибка `model_file_missing` (подсказка BCC_MODEL_PATH).
  6. старт упал по факту (exit-код/лог: нехватка VRAM) и allow_ram_fallback →
     один автоматический ретрай в RAM (`-ngl 0`), mode=started_cpu.
  7. старт не поднялся за startup_timeout_sec → ошибка `startup_timeout`
     с последними строками лога и путём к логу.
  8. параллельные вызовы → single-flight (`threading.Lock`): один старт.
  9. BCC_AUTO_START=0 и сервера нет → ошибка `server_not_running`
     (явный `start_server` при этом работает — это осознанное действие).
 10. при выходе MCP с keep_alive_on_exit=false завершается только «наш» процесс.
     Windows-нюанс: MCP SDK при stdio-транспорте убивает всё дерево процессов
     через Job Object (KILL_ON_JOB_CLOSE), поэтому при `detach_from_job=auto`
     сервер запускается с CREATE_BREAKAWAY_FROM_JOB, а если job это запрещает —
     отдельным процессом через WMI (переживает закрытие сессии).
 11. ошибки доступа к модели остаются `LLMError` с понятной подсказкой.

Свободная VRAM НЕ опрашивается: в окружении MCP адаптер NVML не
инициализируется, проба возвращала None и только мешала. Решение о RAM-режиме
принимается по факту падения GPU-старта (обработчик 6) либо явным
`start_server(force_ram=true)`.

Любой запуск llama-server выполняется БЕЗ видимых консольных окон: обычный
Popen — с CREATE_NO_WINDOW, отдельный (WMI) — с Win32_ProcessStartup.ShowWindow=0
(SW_HIDE), поэтому и промежуточный `.cmd`-лаунчер, и сам llama-server скрыты.

Все ошибки нештатных ситуаций — `ModelServerError` (подкласс `CompressorError`),
её `to_dict()` даёт структурированный ответ MCP-клиенту.
"""

from __future__ import annotations

import atexit
import csv
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import Config, ServerLaunchConfig, load_config
from .errors import ModelServerError

# Единый замок процесса: параллельные вызовы ensure_server() не поднимают второй
# llama-server, а ждут результат первого старта (обработчик 8).
_SINGLE_FLIGHT = threading.Lock()

# Сколько последних строк лога отдавать в ошибке (обработчики 6, 7).
LOG_TAIL_LINES = 20
# Ожидание освобождения порта после завершения текущего сервера.
_PORT_RELEASE_TIMEOUT_SEC = 15.0
# Общий запрос к HTTP API llama-server (health/props) — короткий.
_PROBE_TIMEOUT_SEC = 5.0

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# Ссылка на Popen вынесена в модульную переменную — юнит-тесты подменяют её,
# не трогая глобальный subprocess.
_Popen = subprocess.Popen

# Признаки того, что падение при старте связано с нехваткой VRAM: по ним
# выбирается код ошибки и решается вопрос об авто-ретрае в RAM (обработчик 6).
# Без «голого» "vram": llama.cpp упоминает VRAM и в обычных информационных
# строках («VRAM buffer...»), что давало бы ложную классификацию.
_VRAM_ERROR_MARKERS = (
    "out of memory",
    "cuda error",
    "cudamalloc",
    "cuda_host_alloc",
    "failed to allocate",
    "insufficient memory",
    "not enough memory",
    "device memory",
)


# --------------------------------------------------------------------- probes
# Все обращения к внешнему миру вынесены в модульные функции, чтобы юнит-тесты
# могли подменять их через monkeypatch (без сети, GPU и реальных процессов).


def probe_health(base_url: str, timeout: float = _PROBE_TIMEOUT_SEC) -> str:
    """Состояние `GET /health`: "ok" | "loading" | "absent".

    "loading" — llama-server отвечает 503, пока грузит модель: это НЕ чужой
    процесс, его нужно дождаться, а не запускать второй экземпляр.
    """
    try:
        resp = requests.get(f"{base_url}/health", timeout=timeout)
    except requests.RequestException:
        return "absent"
    if resp.status_code == 503:
        return "loading"
    if resp.status_code != 200:
        return "absent"
    try:
        data = resp.json()
    except ValueError:
        data = None
    if isinstance(data, dict) and str(data.get("status", "")).lower() == "ok":
        return "ok"
    return "absent"


def fetch_props(base_url: str, timeout: float = _PROBE_TIMEOUT_SEC) -> dict | None:
    """`GET /props` — какие модель/контекст обслуживает сервер (обработчик 3)."""
    try:
        resp = requests.get(f"{base_url}/props", timeout=timeout)
        if resp.status_code != 200:
            return None
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def model_from_props(props: dict | None) -> str | None:
    """Путь к модели из ответа /props (model_path, иначе model_alias)."""
    if not props:
        return None
    for key in ("model_path", "model_alias"):
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def find_port_owner_pid(port: int) -> int | None:
    """PID процесса, слушающего TCP-порт (или None, если порт свободен)."""
    proc = _run(["netstat", "-ano", "-p", "TCP"])
    if proc is None:
        return None
    pattern = re.compile(
        rf"^\s*TCP\s+\S+:{int(port)}\s+\S+\s+LISTENING\s+(\d+)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(_clean_text(proc.stdout))
    return int(match.group(1)) if match else None


def pid_process_name(pid: int | None) -> str | None:
    """Имя процесса по PID (tasklist), None если процесс не найден.

    Принимается только CSV-запись tasklist (второе поле — числовой PID):
    на локализованной Windows пустой выбор печатает «INFO:»/«ИНФОРМАЦИЯ: …»,
    что после decode с заменой по префиксу не опознаётся — такая строка
    возвращалась бы как «имя процесса».
    """
    if not pid:
        return None
    proc = _run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"])
    if proc is None:
        return None
    out = _clean_text(proc.stdout).strip()
    if not out:
        return None
    fields = next(csv.reader([out.splitlines()[0]]), [])
    if len(fields) < 2 or not fields[1].strip().isdigit():
        return None  # служебная строка («INFO:»/«ИНФОРМАЦИЯ:»), а не запись
    return fields[0].strip() or None


def pid_start_epoch(pid: int | None) -> float | None:
    """Время старта процесса (unix epoch) — для uptime внешнего сервера."""
    if not pid or os.name != "nt":
        return None
    script = (
        f"(Get-Process -Id {int(pid)}).StartTime.ToUniversalTime()"
        ".Subtract([datetime]'1970-01-01').TotalSeconds"
    )
    proc = _run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        timeout=20.0,
    )
    if proc is None:
        return None
    text = _clean_text(proc.stdout).strip()
    if not text:
        return None
    # PowerShell печатает double в текущей локали: возможна десятичная запятая.
    try:
        return float(text.splitlines()[-1].strip().replace(",", "."))
    except ValueError:
        return None


def read_log_tail(log_path: str | os.PathLike | None,
                  lines: int = LOG_TAIL_LINES) -> list[str]:
    """Последние `lines` строк лога llama-server (для ошибок старта)."""
    if not log_path:
        return []
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return _clean_text(text).splitlines()[-lines:]


def _clean_text(value: str | None) -> str:
    """Убрать NUL-байты (Windows-утилиты иногда отдают UTF-16-хвосты)."""
    return (value or "").replace("\0", "")


def _run(cmd: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess | None:
    """Запустить служебную утилиту и вернуть результат (None при сбое запуска).

    Вывод декодируется как UTF-8 с заменой: netstat/tasklist на русской Windows
    печатают заголовки в cp866, и строгий декодер падает с UnicodeDecodeError
    (нужные нам строки — ASCII, поэтому replacement безопасен).
    """
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _looks_like_vram_failure(log_tail: list[str]) -> bool:
    """Похоже ли падение старта на нехватку VRAM (обработчик 6).

    Строки-заголовки самого лога (начинаются с `#`) пропускаются: там лежат
    аргументы запуска с путями к бинарю и модели, и совпадение по подстроке
    дало бы ложное срабатывание.
    """
    for line in log_tail:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        lowered = stripped.lower()
        if any(marker in lowered for marker in _VRAM_ERROR_MARKERS):
            return True
    return False


def _kill_pid(pid: int | None) -> bool:
    """Завершить процесс, только если это llama-server (защита от чужого PID).

    False — процесс не подтверждён как «наш» llama-server (имя неизвестно или
    чужое — в этом случае PID не трогается: fail-safe) либо taskkill не смог
    его завершить. Вызывающий обязан показать ошибку, а не продолжать старт
    на занятом порту.
    """
    if not pid:
        return False
    name = (pid_process_name(pid) or "").lower()
    if not name:
        # Имя процесса не удалось определить — не убиваем PID даже если он
        # числится «нашим»: защита от чужого PID работает только по имени.
        return False
    if "llama" not in name:
        return False
    proc = _run(["taskkill", "/PID", str(int(pid)), "/F"])
    return proc is not None and proc.returncode == 0


def _oem_encoding() -> str:
    """Кодовая страница консоли (cmd.exe) — для генерации .cmd-лаунчера."""
    if os.name != "nt":
        return "utf-8"
    try:
        import ctypes

        return f"cp{int(ctypes.windll.kernel32.GetOEMCP())}"
    except Exception:  # noqa: BLE001 — pragma: no cover
        return "cp866"


_CMD_SPECIAL = set(' &|<>^"%!\'')


def _quote_for_cmd(value: str) -> str:
    """Экранировать аргумент для командной строки cmd.exe."""
    if value and not any(ch in _CMD_SPECIAL for ch in value):
        return value
    return '"' + value.replace('"', '""') + '"'


def _quote_for_ps(value: str) -> str:
    """Экранировать строку для PowerShell (одинарные кавычки удваиваются)."""
    return value.replace("'", "''")


# ---------------------------------------------------------------- process control

# PowerShell-скрипт «отдельного» запуска: Win32_Process.Create создаёт процесс
# вне Job Object клиента, а переданный Win32_ProcessStartup со ShowWindow=0
# (SW_HIDE) не даёт всплыть консольному окну. Печатает pid созданного процесса.
# Используется [wmiclass] (System.Management), потому что Invoke-CimMethod не
# принимает встроенный экземпляр в параметре StartupInfo.
# ErrorActionPreference=Stop: любая ошибка должна оборвать скрипт и вернуть
# пустой stdout (_DetachError → обычный Popen), а не создать видимое окно с
# потерянным StartupInfo.
_WMI_HIDDEN_LAUNCH_SCRIPT = (
    "$ErrorActionPreference='Stop';"
    "$startup = ([wmiclass]'Win32_ProcessStartup').CreateInstance();"
    "$startup.ShowWindow = 0;"
    "$proc = ([wmiclass]'Win32_Process').Create('{cmdline}', '{workdir}', $startup);"
    "if ($proc.ReturnValue -eq 0) {{ $proc.ProcessId }}"
)


class _BreakawayDenied(Exception):
    """CREATE_BREAKAWAY_FROM_JOB запрещён Job Object'ом (WinError 5)."""


class _DetachError(Exception):
    """Отдельный (вне job) запуск не удался."""


class _Launched:
    """Запущенный llama-server: обычный Popen либо отдельный процесс (WMI)."""

    def __init__(
        self,
        *,
        proc: subprocess.Popen | None = None,
        control_pid: int | None = None,
        detached: bool = False,
        note: str | None = None,
    ) -> None:
        self.proc = proc
        self.control_pid = control_pid
        self.detached = detached
        self.note = note

    def alive(self) -> bool:
        """Жив ли процесс (для detached — процесс-лаунчер cmd.exe)."""
        if self.proc is not None:
            return self.proc.poll() is None
        return pid_process_name(self.control_pid) is not None

    def exit_code(self) -> int | None:
        """Код выхода, если процесс уже умер (в detached-режиме — 0/неизвестен)."""
        if self.proc is not None:
            return self.proc.poll()
        return None if self.alive() else 0

    def terminate(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass



# --------------------------------------------------------------------- status


@dataclass
class ServerStatus:
    """Состояние локального сервера модели (см. server_status MCP-инструмент)."""

    running: bool = False
    # external | started_gpu | started_cpu | stopped
    mode: str = "stopped"
    health: str = "absent"  # ok | loading | absent
    model: str | None = None
    expected_model: str | None = None
    model_matches: bool | None = None
    port: int = 8080
    pid: int | None = None
    owner_process: str | None = None
    started_by_us: bool = False
    uptime_sec: float | None = None
    log_path: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict:
        return {
            "running": self.running,
            "mode": self.mode,
            "health": self.health,
            "model": self.model,
            "expected_model": self.expected_model,
            "model_matches": self.model_matches,
            "port": self.port,
            "pid": self.pid,
            "owner_process": self.owner_process,
            "started_by_us": self.started_by_us,
            "uptime_sec": None if self.uptime_sec is None else round(self.uptime_sec, 1),
            "log_path": self.log_path,
            "detail": self.detail,
        }


# --------------------------------------------------------------------- server


class ModelServer:
    """Диагностика и авто-запуск llama-server для одного Config."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._launched: _Launched | None = None
        config.ensure_dirs()

    # ------------------------------------------------------------------ basics

    @property
    def launch(self) -> ServerLaunchConfig:
        return self._config.server_launch

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{int(self.launch.port)}"

    # ------------------------------------------------------------------ status

    def status(self) -> ServerStatus:
        """Текущее состояние сервера БЕЗ запуска (обработчики 1-3)."""
        launch = self.launch
        st = ServerStatus(port=int(launch.port), expected_model=str(launch.model_path))

        st.health = probe_health(self.base_url)
        st.pid = find_port_owner_pid(int(launch.port))
        st.owner_process = pid_process_name(st.pid)

        if st.health == "absent":
            st.running = False
            st.mode = "stopped"
            if st.pid:
                st.detail = (
                    f"порт {st.port} занят процессом «{st.owner_process or '?'}» "
                    f"(pid {st.pid}), /health не отвечает"
                )
            else:
                st.detail = "порт свободен, сервер модели не запущен"
            return st

        st.running = True
        st.model = model_from_props(fetch_props(self.base_url))
        st.model_matches = self._matches_expected(st.model)

        record = self._load_record()
        note: str | None = None
        if st.pid and record and record.get("pid") == st.pid:
            st.started_by_us = True
            st.mode = str(record.get("mode") or "external")
            st.log_path = record.get("log_path")
            note = record.get("note") if record.get("detached") else None
            started_at = record.get("started_at")
            if isinstance(started_at, (int, float)):
                st.uptime_sec = max(0.0, time.time() - float(started_at))
        else:
            st.started_by_us = False
            st.mode = "external"
            started_at = pid_start_epoch(st.pid)
            if started_at:
                st.uptime_sec = max(0.0, time.time() - started_at)

        if st.health == "loading":
            st.detail = "llama-server отвечает 503: модель загружается"
        elif st.model_matches is False:
            st.detail = (
                f"на порту {st.port} работает llama-server с другой моделью: {st.model}"
            )
        else:
            st.detail = "llama-server отвечает на /health"
        if note:
            st.detail = f"{st.detail}; {note}"
        return st

    def _matches_expected(self, model: str | None) -> bool | None:
        """Совпадает ли модель на порту с ожидаемой по конфигу (обработчик 3).

        Строковое сравнение путей может ложно не совпасть, если внешний сервер
        запущен с относительным `-m model.gguf` или альтернативным путём того же
        файла (8.3, subst, другая буква того же диска). Поэтому при несовпадении
        строк проверяем имя файла модели, а если оба файла доступны и совпадает
        размер — считаем модели совпадающими: предлагать убить здоровый сервер
        с правильной моделью нельзя.
        """
        if not model:
            return None  # /props недоступен — считаем, что модель «неизвестна»
        expected = str(self.launch.model_path)
        if os.path.normcase(os.path.normpath(model)) == os.path.normcase(
            os.path.normpath(expected)
        ):
            return True
        # Вторичная проверка: имя файла модели без каталогов.
        if os.path.normcase(os.path.basename(model)) == os.path.normcase(
            os.path.basename(expected)
        ):
            return True
        # Оба файла доступны и одного размера — почти наверняка та же модель.
        try:
            found = Path(model)
            wanted = Path(expected)
            if (
                found.is_file()
                and wanted.is_file()
                and found.stat().st_size == wanted.stat().st_size
            ):
                return True
        except OSError:
            pass
        return False

    # ------------------------------------------------------------------ ensure

    def ensure(
        self,
        *,
        force_ram: bool = False,
        force_restart: bool = False,
        explicit: bool = False,
    ) -> ServerStatus:
        """Гарантировать работающий сервер модели (single-flight, обработчик 8).

        force_ram     — запустить в RAM (-ngl 0), подтверждение агента;
        force_restart — остановить текущий llama-server и поднять заново;
        explicit      — вызов из start_server(): игнорирует auto_start=false.
        """
        with _SINGLE_FLIGHT:
            return self._ensure_locked(
                force_ram=force_ram, force_restart=force_restart, explicit=explicit
            )

    def _ensure_locked(
        self, *, force_ram: bool, force_restart: bool, explicit: bool
    ) -> ServerStatus:
        launch = self.launch
        st = self.status()

        # Сервер отвечает, но ещё грузит модель — это не чужой процесс, ждём.
        if st.health == "loading":
            return self._wait_for_loading(st)

        if st.running:  # health == "ok"
            if not force_restart:
                # (1) Штатный случай: сервер уже работает.
                if st.model_matches is False:
                    # (3) Другая модель — молча не перезапускаем.
                    raise self._mismatch_error(st)
                return st
            # Осознанный перезапуск: завершаем только llama-server (обработчик 3).
            self._stop_current(st)

        elif st.pid:
            # (2) Порт занят, /health молчит — посторонний процесс, не трогаем.
            raise self._port_busy_error(st)

        # (10) Авто-старт отключён и сервера нет.
        if not launch.auto_start and not explicit:
            raise ModelServerError(
                "сервер модели не запущен, авто-старт отключён (BCC_AUTO_START=0)",
                code="server_not_running",
                hint=(
                    "Запустите llama-server вручную (scripts/start_server.ps1) или "
                    "включите BCC_AUTO_START=1; явный вызов start_server() тоже работает."
                ),
                status=st.to_dict(),
            )

        # (4) Бинарь llama-server.
        bin_path = Path(launch.llama_bin)
        if not bin_path.is_file():
            raise ModelServerError(
                f"llama-server.exe не найден: {bin_path}",
                code="binary_missing",
                hint=(
                    "Проверьте путь к llama-server и задайте BCC_LLAMA_BIN "
                    f"(сейчас: {launch.llama_bin})."
                ),
                status=st.to_dict(),
            )

        # (5) Файл модели.
        model_path = Path(launch.model_path)
        if not model_path.is_file():
            raise ModelServerError(
                f"файл модели не найден: {model_path}",
                code="model_file_missing",
                hint=(
                    "Проверьте путь к GGUF-модели и задайте BCC_MODEL_PATH "
                    f"(сейчас: {launch.model_path})."
                ),
                status=st.to_dict(),
            )

        # (6) Пробу свободной VRAM не делаем: NVML в окружении MCP не
        # инициализируется, проба возвращала бы None и только мешала. Запуск
        # всегда идёт в GPU, а фактическую нехватку памяти ловит сам
        # llama-server — тогда срабатывает авто-ретрай в RAM по факту падения.
        use_gpu = not force_ram
        reason = "принудительный RAM-режим (force_ram)" if force_ram else None
        mode = "started_gpu" if use_gpu else "started_cpu"
        return self._launch(
            ngl=int(launch.gpu_layers) if use_gpu else 0,
            mode=mode,
            allow_ram_fallback=bool(launch.allow_ram_fallback) and use_gpu,
            reason=reason,
        )

    # ------------------------------------------------------------------ launch

    def _launch(
        self,
        *,
        ngl: int,
        mode: str,
        allow_ram_fallback: bool,
        reason: str | None = None,
    ) -> ServerStatus:
        """Запустить llama-server.exe и дождаться /health (обработчики 6-7)."""
        launch = self.launch
        logs_dir = self._config.logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"llama-server-{time.strftime('%Y%m%d-%H%M%S')}.log"

        args = [
            str(launch.llama_bin),
            "-m",
            str(launch.model_path),
            "-c",
            str(int(launch.ctx)),
            "-ngl",
            str(int(ngl)),
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(int(launch.port)),
            *[str(a) for a in (launch.extra_args or [])],
        ]
        self._write_log_header(log_path, args, mode, ngl)
        launched = self._spawn(args, log_path)
        self._launched = launched

        deadline = time.monotonic() + float(launch.startup_timeout_sec)
        while time.monotonic() < deadline:
            health = probe_health(self.base_url)
            if health == "ok":
                pid = find_port_owner_pid(int(launch.port)) or launched.control_pid
                self._save_record(
                    pid=pid,
                    mode=mode,
                    log_path=str(log_path),
                    ngl=ngl,
                    detached=launched.detached,
                    note=launched.note,
                )
                st = self.status()
                st.mode = mode
                st.started_by_us = True
                st.log_path = str(log_path)
                st.detail = " ".join(
                    part
                    for part in (
                        reason or f"сервер запущен MCP (mode={mode})",
                        launched.note,
                    )
                    if part
                )
                return st
            if health == "absent":
                exit_code = launched.exit_code()
                if exit_code is not None:
                    # Процесс умер, не дождавшись health.
                    tail = read_log_tail(log_path)
                    vram_failure = _looks_like_vram_failure(tail)
                    self._launched = None
                    if allow_ram_fallback and ngl != 0 and vram_failure:
                        # (7) Один автоматический ретрай в RAM.
                        return self._launch(
                            ngl=0,
                            mode="started_cpu",
                            allow_ram_fallback=False,
                            reason=(
                                f"GPU-старт упал по VRAM (exit={exit_code}) — "
                                "выполнен автоматический ретрай в RAM (-ngl 0)"
                            ),
                        )
                    raise ModelServerError(
                        f"llama-server завершился при старте (exit={exit_code})",
                        code="vram_exhausted" if vram_failure else "start_failed",
                        hint=(
                            "Смотрите лог сервера. При нехватке VRAM поможет "
                            "start_server(force_ram=true) (медленнее, CPU)."
                        ),
                        details={
                            "exit_code": exit_code,
                            "log_path": str(log_path),
                            "log_tail": tail,
                        },
                    )
            time.sleep(float(launch.health_poll_sec))

        # (8) Таймаут: процесс жив, но /health не поднялся.
        raise ModelServerError(
            f"llama-server не поднялся за {launch.startup_timeout_sec} с "
            f"(pid {launched.control_pid}, exit={launched.exit_code()})",
            code="startup_timeout",
            hint=(
                "Смотрите лог сервера; если модель грузится дольше — увеличьте "
                "BCC_STARTUP_TIMEOUT_SEC."
            ),
            details={
                "pid": launched.control_pid,
                "log_path": str(log_path),
                "log_tail": read_log_tail(log_path),
            },
        )

    @staticmethod
    def _write_log_header(log_path: Path, args: list[str], mode: str, ngl: int) -> None:
        with open(log_path, "ab") as log_fh:
            log_fh.write(
                (
                    f"# {time.strftime('%Y-%m-%d %H:%M:%S')} mode={mode} ngl={ngl}\n"
                    f"# {' '.join(args)}\n"
                ).encode("utf-8")
            )

    # ----------------------------------------------------------------- spawning

    def _spawn(self, args: list[str], log_path: Path) -> _Launched:
        """Запустить процесс с учётом Job Object клиента (обработчик 10).

        `detach_from_job`:
          never  — обычный Popen (сервер умирает вместе с MCP-клиентом);
          always — отдельный процесс через WMI (переживает закрытие клиента);
          auto   — breakaway-Popen, а если Job Object это запрещает и
                   keep_alive_on_exit=true — отдельный процесс через WMI.
        """
        detached_mode = (self.launch.detach_from_job or "auto").strip().lower()
        if detached_mode == "always":
            try:
                return self._spawn_detached(args, log_path)
            except _DetachError as exc:
                return self._spawn_popen(
                    args,
                    log_path,
                    breakaway=False,
                    note=f"detached-запуск недоступен ({exc}); обычный Popen",
                )
        if detached_mode == "never":
            return self._spawn_popen(args, log_path, breakaway=False)
        # auto
        try:
            return self._spawn_popen(args, log_path, breakaway=True)
        except _BreakawayDenied:
            if not self.launch.keep_alive_on_exit:
                # Сервер должен умереть вместе с нами — обычный запуск.
                return self._spawn_popen(args, log_path, breakaway=False)
            try:
                return self._spawn_detached(args, log_path)
            except _DetachError as exc:
                return self._spawn_popen(
                    args,
                    log_path,
                    breakaway=False,
                    note=(
                        f"breakaway запрещён Job Object'ом, detached недоступен "
                        f"({exc}); сервер унаследует job клиента"
                    ),
                )

    def _spawn_popen(
        self, args: list[str], log_path: Path, *, breakaway: bool, note: str | None = None
    ) -> _Launched:
        """Обычный запуск через Popen (с запрошенным breakaway от job)."""
        flags = _NO_WINDOW
        if breakaway and os.name == "nt":
            flags |= getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        # 'ab' — заголовок уже записан, дальше llama-server пишет свой лог.
        with open(log_path, "ab") as log_fh:
            try:
                proc = _Popen(
                    args,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    cwd=str(Path(str(self.launch.llama_bin)).parent),
                    creationflags=flags,
                )
            except OSError as exc:
                if breakaway and getattr(exc, "winerror", None) == 5:
                    # Job Object не разрешает breakaway (MCP SDK на Windows).
                    raise _BreakawayDenied(str(exc)) from exc
                raise ModelServerError(
                    f"не удалось запустить llama-server: {exc}",
                    code="start_failed",
                    hint=f"Проверьте BCC_LLAMA_BIN (сейчас: {self.launch.llama_bin}).",
                    details={"log_path": str(log_path)},
                ) from exc
        return _Launched(proc=proc, control_pid=proc.pid, note=note)

    def _spawn_detached(self, args: list[str], log_path: Path) -> _Launched:
        """Отдельный (вне job) запуск: .cmd-лаунчер через WMI, окно скрыто.

        Процесс создаёт служба WMI (WmiPrvSE.exe), поэтому он не наследует Job
        Object MCP-клиента и переживает закрытие сессии (обработчик 10).
        Управляем им по pid владельца порта (taskkill), лог — тот же файл.

        Консольное окно лаунчера скрывается через `Win32_ProcessStartup`
        (`ShowWindow = 0`, SW_HIDE): без этого при авто-старте всплывало пустое
        окно cmd.exe, а llama-server наследовал его консоль. Скрипт возвращает
        pid только при ReturnValue=0 — иначе `_DetachError` и обычный Popen.
        """
        launcher = log_path.with_suffix(".launch.cmd")
        cmdline = " ".join(_quote_for_cmd(a) for a in args)
        work_dir = Path(str(self.launch.llama_bin)).parent
        body = (
            "@echo off\r\n"
            f'cd /d "{work_dir}"\r\n'
            f'{cmdline} >> "{log_path}" 2>&1\r\n'
        )
        oem = _oem_encoding()
        try:
            body.encode(oem)
        except UnicodeEncodeError:
            # Пути с символами вне OEM-кодировки: errors="replace" исказил бы
            # их до '?' и лаунчер стал бы нерабочим — пишем UTF-8 с chcp 65001.
            body = "@echo off\r\nchcp 65001>nul\r\n" + body[len("@echo off\r\n"):]
            launcher.write_text(body, encoding="utf-8")
        else:
            launcher.write_text(body, encoding=oem)
        command = f'cmd.exe /c ""{launcher}""'
        script = _WMI_HIDDEN_LAUNCH_SCRIPT.format(
            cmdline=_quote_for_ps(command), workdir=_quote_for_ps(str(work_dir))
        )
        proc = _run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            timeout=30.0,
        )
        text = _clean_text(proc.stdout).strip() if proc is not None else ""
        pid = next((int(line) for line in text.splitlines() if line.strip().isdigit()), None)
        if proc is None or pid is None:
            raise _DetachError("WMI/powershell недоступны")
        return _Launched(
            proc=None,
            control_pid=pid,
            detached=True,
            note="запущен отдельно от MCP (переживает закрытие клиента)",
        )

    def _wait_for_loading(self, st: ServerStatus) -> ServerStatus:
        """Дождаться готовности уже запущенного llama-server (health=loading)."""
        deadline = time.monotonic() + float(self.launch.startup_timeout_sec)
        last = st
        while time.monotonic() < deadline:
            time.sleep(float(self.launch.health_poll_sec))
            last = self.status()
            if last.health == "ok":
                return last
            if last.health == "absent":
                break
        raise ModelServerError(
            f"сервер на порту {self.launch.port} не поднялся за "
            f"{self.launch.startup_timeout_sec} с (health={last.health})",
            code="startup_timeout",
            hint=(
                "Сервер запущен извне и не отвечает /health. Посмотрите его лог "
                "или остановите его вручную и повторите вызов."
            ),
            status=last.to_dict(),
            details={
                "pid": last.pid,
                "log_path": last.log_path,
                "log_tail": read_log_tail(last.log_path),
            },
        )

    # -------------------------------------------------------------- stop/exit

    def _stop_current(self, st: ServerStatus) -> None:
        """Завершить текущий llama-server (только по явному force_restart)."""
        name = (st.owner_process or "").lower()
        if name and "llama" not in name:
            # health отвечает, но это не llama-server → чужой процесс, не трогаем.
            raise self._port_busy_error(st)

        if self._launched is not None and st.pid == self._launched.control_pid:
            # Свой дочерний процесс: terminate не требует подтверждения имени.
            self._launched.terminate()
            self._wait_port_free()
            if find_port_owner_pid(int(self.launch.port)) is None:
                self._launched = None
                self._clear_record()
                return

        if find_port_owner_pid(int(self.launch.port)) is not None:
            if not _kill_pid(st.pid):
                # fail-safe: имя процесса не подтверждено либо taskkill не смог —
                # продолжать стартом на занятом порту дали бы запутанный
                # start_failed вместо ясной диагностики.
                raise ModelServerError(
                    f"не удалось остановить llama-server на порту "
                    f"{self.launch.port} (pid {st.pid}): процесс не подтверждён "
                    "или taskkill вернул ошибку",
                    code="kill_failed",
                    hint=(
                        "Проверьте процесс вручную и остановите его сами "
                        "(taskkill /PID <pid> /F), затем повторите "
                        "start_server(force_restart=true)."
                    ),
                    status=st.to_dict(),
                    details={"pid": st.pid},
                )
        self._wait_port_free()
        self._launched = None
        self._clear_record()

    def _wait_port_free(self) -> None:
        deadline = time.monotonic() + _PORT_RELEASE_TIMEOUT_SEC
        while time.monotonic() < deadline:
            if (
                find_port_owner_pid(int(self.launch.port)) is None
                and probe_health(self.base_url) == "absent"
            ):
                return
            time.sleep(0.25)

    def shutdown(self) -> None:
        """Обработчик 10: погасить «свой» сервер при выходе, если так задано."""
        if self.launch.keep_alive_on_exit:
            return
        record = self._load_record()
        pid = record.get("pid") if record else None
        if not pid:
            return
        if find_port_owner_pid(int(self.launch.port)) != pid:
            # Сервер уже чужой/остановлен — не трогаем.
            self._clear_record()
            return
        if _kill_pid(int(pid)):
            self._clear_record()
        else:
            # Остановить не удалось — запись сохраняем: следующая сессия
            # всё ещё должна считать этот сервер «нашим» (started_by_us).
            self._launched = None
            return
        self._launched = None

    # ------------------------------------------------------------ error makers

    def _port_busy_error(self, st: ServerStatus) -> ModelServerError:
        """Обработчик 2: порт занят посторонним процессом (kill запрещён)."""
        name = st.owner_process or "неизвестный процесс"
        return ModelServerError(
            f"порт {st.port} занят процессом «{name}» (pid {st.pid}), "
            "/health не отвечает — это не наш llama-server",
            code="port_busy",
            hint=(
                "Освободите порт или задайте другой BCC_PORT. MCP не завершает "
                "посторонние процессы."
            ),
            status=st.to_dict(),
            details={
                "port": st.port,
                "pid": st.pid,
                "owner_process": st.owner_process,
            },
        )

    def _mismatch_error(self, st: ServerStatus) -> ModelServerError:
        """Обработчик 3: на порту llama-server с другой моделью."""
        return ModelServerError(
            f"на порту {st.port} работает llama-server с другой моделью: {st.model}",
            code="model_mismatch",
            needs_confirmation=True,
            required_action="start_server(force_restart=true)",
            hint=(
                "Текущий сервер обслуживает другую модель, молча перезапускать нельзя. "
                "Спросите пользователя и при подтверждении вызовите "
                "start_server(force_restart=true) — текущий llama-server будет остановлен."
            ),
            status=st.to_dict(),
            details={
                "current_model": st.model,
                "expected_model": str(self.launch.model_path),
            },
        )

    # ------------------------------------------------------------- our record

    def _load_record(self) -> dict | None:
        """Запись о сервере, который запустили мы (переживает перезапуск MCP)."""
        try:
            raw = self._config.server_state_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _save_record(
        self,
        *,
        pid: int,
        mode: str,
        log_path: str,
        ngl: int,
        detached: bool = False,
        note: str | None = None,
    ) -> None:
        path = self._config.server_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "pid": int(pid),
            "mode": mode,
            "ngl": int(ngl),
            "detached": bool(detached),
            "note": note,
            "log_path": log_path,
            "started_at": time.time(),
            "port": int(self.launch.port),
            "model_path": str(self.launch.model_path),
        }
        tmp = path.with_suffix(
            f"{path.suffix}.{os.getpid()}-{threading.get_ident()}.tmp"
        )
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _clear_record(self) -> None:
        try:
            self._config.server_state_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------- module API

_DEFAULT_SERVER: ModelServer | None = None
_DEFAULT_LOCK = threading.Lock()


def get_model_server(config: Config | None = None) -> ModelServer:
    """Единственный на процесс ModelServer (общий single-flight-замок)."""
    global _DEFAULT_SERVER
    with _DEFAULT_LOCK:
        if _DEFAULT_SERVER is None:
            _DEFAULT_SERVER = ModelServer(config or load_config())
            atexit.register(_DEFAULT_SERVER.shutdown)
        return _DEFAULT_SERVER


def reset_default_server() -> None:
    """Сбросить синглтон (используется тестами)."""
    global _DEFAULT_SERVER
    with _DEFAULT_LOCK:
        _DEFAULT_SERVER = None


def ensure_server(
    config: Config | None = None,
    *,
    force_ram: bool = False,
    force_restart: bool = False,
    explicit: bool = False,
) -> ServerStatus:
    """Гарантировать работающий llama-server (авто-старт при необходимости)."""
    return get_model_server(config).ensure(
        force_ram=force_ram, force_restart=force_restart, explicit=explicit
    )


def status(config: Config | None = None) -> ServerStatus:
    """Состояние сервера без запуска."""
    return get_model_server(config).status()


def shutdown(config: Config | None = None) -> None:
    """Завершить запущенный нами сервер, если keep_alive_on_exit=false."""
    get_model_server(config).shutdown()
