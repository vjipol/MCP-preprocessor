"""Юнит-тесты model_server (авто-запуск llama-server): моки, без сети и GPU.

Внешний мир подменяется через monkeypatch на уровне модуля
bonsai_compressor.model_server: probe_health, fetch_props, find_port_owner_pid,
pid_process_name, _Popen, _run. Покрывают все обработчики нештатных ситуаций из
постановки задачи и shutdown, скрытый запуск (ShowWindow=0 / CREATE_NO_WINDOW),
а также интеграцию с Compressor и MCP-инструментами server_status /
start_server. Проб свободной VRAM в коде нет — она не опрашивается.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import bonsai_compressor.model_server as ms
from bonsai_compressor import server as server_mod
from bonsai_compressor.compressor import Compressor
from bonsai_compressor.config import Config, ServerLaunchConfig
from bonsai_compressor.errors import LLMError, ModelServerError
from bonsai_compressor.model_server import ModelServer, ServerStatus
from bonsai_compressor.server import _error_response, build_server

from fakes import FakeClient, FakeCounter, make_doc

MODEL_MB = 20  # размер фейкового файла модели


# ------------------------------------------------------------------ fake world


class FakeWorld:
    """Подменяемая «реальность»: health, порт, модель на порту, старты."""

    def __init__(self, tmp_path: Path) -> None:
        self.bin_path = tmp_path / "bin" / "llama-server.exe"
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self.bin_path.write_bytes(b"MZ")
        self.model_path = tmp_path / "models" / "Bonsai-8B-Q1_0.gguf"
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_bytes(b"GGUF" + b"\0" * (MODEL_MB * 1024 * 1024 - 4))

        # Внешний мир:
        self.health = "absent"            # ok | loading | absent
        self.props_model: str | None = None
        self.port_owner_pid: int | None = None
        self.port_owner_name: str | None = None
        # Симуляция старта:
        self.startup_delay_polls = 1      # опросов health от Popen до ok
        self.crashes_left = 0             # сколько стартов умрёт с exit-кодом
        self.crash_log_text = ""
        # Симуляция Job Object клиента MCP (Windows):
        self.deny_breakaway = False       # job запрещает CREATE_BREAKAWAY_FROM_JOB
        self.wmi_unavailable = False      # нет powershell/WMI для detached-запуска
        self.detached_launches = 0
        self.detached_crashes_left = 0
        # Метрики/состояние:
        self.next_pid = 5000
        self.started = False
        self.loading_polls = 0
        self.popen_calls: list[list[str]] = []
        self.popen_attempts: list[int] = []
        self.popen_creationflags: list[int] = []
        self.wmi_scripts: list[str] = []   # скрипты detached-запуска (PowerShell)
        self.kills: list[list[str]] = []
        self.kill_fails = False            # taskkill возвращает ошибку
        self.crashed_pids: set[int] = set()


def make_config(tmp_path: Path, world: FakeWorld, **launch_overrides) -> Config:
    cfg = Config()
    cfg.state_dir = tmp_path / ".compressor"
    launch = ServerLaunchConfig(
        llama_bin=str(world.bin_path),
        model_path=str(world.model_path),
        startup_timeout_sec=2.0,
        health_poll_sec=0.01,
    )
    for key, value in launch_overrides.items():
        setattr(launch, key, value)
    cfg.server_launch = launch
    cfg.ensure_dirs()
    world.logs_dir = cfg.logs_dir  # для fake detached-запуска (пишет «лог»)
    return cfg


def patch_world(monkeypatch, world: FakeWorld) -> None:
    """Подменить все внешние обращения model_server на FakeWorld."""

    def probe_health(base_url: str, timeout: float = 5.0) -> str:
        if world.health == "loading":
            world.loading_polls += 1
            if world.loading_polls >= world.startup_delay_polls:
                world.health = "ok"
        return world.health

    def popen(args, **kwargs):  # noqa: ANN001, ANN003
        flags = int(kwargs.get("creationflags") or 0)
        world.popen_attempts.append(flags)
        breakaway = getattr(ms.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        if world.deny_breakaway and flags & breakaway:
            # Так ведёт себя Windows, когда Job Object запрещает breakaway.
            exc = OSError("Отказано в доступе")
            exc.winerror = 5  # type: ignore[attr-defined]
            raise exc
        world.popen_creationflags.append(flags)
        world.popen_calls.append([str(a) for a in args])
        pid = world.next_pid
        world.next_pid += 1
        world.started = True
        if world.crashes_left > 0:
            world.crashes_left -= 1
            world.crashed_pids.add(pid)
            stdout = kwargs.get("stdout")
            if stdout is not None and world.crash_log_text:
                stdout.write(world.crash_log_text.encode("utf-8"))
                stdout.flush()
        else:
            world.port_owner_pid = pid
            world.port_owner_name = "llama-server.exe"
            world.health = "loading"
            world.loading_polls = 0
            world.props_model = str(world.model_path)
        return SimpleNamespace(
            pid=pid,
            poll=lambda: 1 if pid in world.crashed_pids else None,
            terminate=lambda: None,
            wait=lambda timeout=None: 1 if pid in world.crashed_pids else 0,
        )

    def run(cmd, timeout: float = 15.0):  # noqa: ANN001
        if cmd and cmd[0] == "taskkill":
            world.kills.append([str(c) for c in cmd])
            if world.kill_fails:
                # taskkill вернул ошибку: процесс жив, порт остаётся занят.
                return SimpleNamespace(returncode=1, stdout="", stderr="denied")
            # «Процесс» умирает: порт освобождается, health пропадает.
            if world.port_owner_pid is not None:
                world.port_owner_pid = None
                world.port_owner_name = None
            world.health = "absent"
            world.started = False
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd and str(cmd[0]).lower().startswith("powershell"):
            # Аналог Win32_Process.Create (detached-запуск, окно скрыто).
            world.wmi_scripts.append(str(cmd[-1]))
            if world.wmi_unavailable:
                return SimpleNamespace(returncode=1, stdout="", stderr="boom")
            world.detached_launches += 1
            pid = world.next_pid
            world.next_pid += 1
            if world.detached_crashes_left > 0:
                world.detached_crashes_left -= 1
                logs = sorted((world.logs_dir).glob("*.log"))
                if logs and world.crash_log_text:
                    with logs[-1].open("ab") as fh:
                        fh.write(world.crash_log_text.encode("utf-8"))
                world.health = "absent"
            else:
                world.port_owner_pid = pid
                world.port_owner_name = "llama-server.exe"
                world.health = "loading"
                world.loading_polls = 0
                world.props_model = str(world.model_path)
            return SimpleNamespace(returncode=0, stdout=f"{pid}\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ms, "probe_health", probe_health)
    monkeypatch.setattr(
        ms,
        "fetch_props",
        lambda base_url, timeout=5.0: (
            {"model_path": world.props_model} if world.props_model else None
        ),
    )
    monkeypatch.setattr(ms, "find_port_owner_pid", lambda port: world.port_owner_pid)
    monkeypatch.setattr(
        ms,
        "pid_process_name",
        lambda pid: (
            world.port_owner_name
            if pid is not None and pid == world.port_owner_pid
            else None
        ),
    )
    monkeypatch.setattr(ms, "pid_start_epoch", lambda pid: None)
    monkeypatch.setattr(ms, "_Popen", popen)
    monkeypatch.setattr(ms, "_run", run)


def make_server(tmp_path: Path, world: FakeWorld, **launch_overrides) -> ModelServer:
    return ModelServer(make_config(tmp_path, world, **launch_overrides))


def error_of(callable_, code: str) -> ModelServerError:
    """Вызвать callable_ и вернуть ModelServerError с ожидаемым кодом."""
    with pytest.raises(ModelServerError) as excinfo:
        callable_()
    err = excinfo.value
    assert err.code == code, f"ожидали код {code}, получен {err.code}: {err}"
    return err


# -------------------------------------------------------------------- handlers


def test_health_ok_skips_start(monkeypatch, tmp_path: Path) -> None:
    """(1) Сервер уже отвечает на /health → ничего не запускаем, mode=external."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = str(world.model_path)
    world.port_owner_pid = 777
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure()

    assert st.running is True
    assert st.mode == "external"
    assert st.started_by_us is False
    assert st.model_matches is True
    assert st.pid == 777
    assert world.popen_calls == []


def test_health_ok_props_unknown_is_tolerated(monkeypatch, tmp_path: Path) -> None:
    """Если /props недоступен — модель считается неизвестной, работаем как есть."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = None
    world.port_owner_pid = 777
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure()

    assert st.running is True
    assert st.model_matches is None
    assert world.popen_calls == []


def test_port_busy_foreign_process(monkeypatch, tmp_path: Path) -> None:
    """(2) Порт занят чужим процессом → ошибка, Popen не вызван, kill не звали."""
    world = FakeWorld(tmp_path)
    world.health = "absent"
    world.port_owner_pid = 4242
    world.port_owner_name = "python.exe"
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "port_busy")

    assert exc.needs_confirmation is False
    assert exc.details["pid"] == 4242
    assert exc.details["owner_process"] == "python.exe"
    assert "python.exe" in str(exc)
    assert world.popen_calls == []
    assert world.kills == []


def test_port_busy_not_killed_even_with_force_restart(monkeypatch, tmp_path: Path) -> None:
    """(2) force_restart не даёт права убивать посторонний процесс."""
    world = FakeWorld(tmp_path)
    world.health = "absent"
    world.port_owner_pid = 4242
    world.port_owner_name = "nginx.exe"
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    error_of(lambda: srv.ensure(force_restart=True), "port_busy")

    assert world.kills == []
    assert world.popen_calls == []


def test_other_model_on_port_needs_confirmation(monkeypatch, tmp_path: Path) -> None:
    """(3) Другая модель на порту → needs_confirmation, перезапуск не выполняется."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "I:\\other\\Another-7B.gguf"
    world.port_owner_pid = 999
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "model_mismatch")

    assert exc.needs_confirmation is True
    assert exc.required_action == "start_server(force_restart=true)"
    assert exc.details["current_model"] == "I:\\other\\Another-7B.gguf"
    assert world.popen_calls == []
    assert world.kills == []


def test_other_model_force_restart_restarts(monkeypatch, tmp_path: Path) -> None:
    """(3) start_server(force_restart=true): старый llama-server останавливается."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "I:\\other\\Another-7B.gguf"
    world.port_owner_pid = 999
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure(force_restart=True)

    assert world.kills == [["taskkill", "/PID", "999", "/F"]]
    assert len(world.popen_calls) == 1
    assert st.running is True
    assert st.mode == "started_gpu"
    assert st.started_by_us is True
    assert st.model_matches is True


def test_missing_binary(monkeypatch, tmp_path: Path) -> None:
    """(4) llama-server.exe не найден → ошибка с подсказкой BCC_LLAMA_BIN."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.bin_path.unlink()

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "binary_missing")

    assert "BCC_LLAMA_BIN" in exc.hint
    assert world.popen_calls == []


def test_missing_model_file(monkeypatch, tmp_path: Path) -> None:
    """(5) Файл модели не найден → ошибка с подсказкой BCC_MODEL_PATH."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.model_path.unlink()

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "model_file_missing")

    assert "BCC_MODEL_PATH" in exc.hint
    assert world.popen_calls == []


def test_force_ram_starts_in_cpu(monkeypatch, tmp_path: Path) -> None:
    """force_ram=true → старт с -ngl 0, mode=started_cpu (без проб VRAM)."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure(force_ram=True)

    assert st.mode == "started_cpu"
    args = world.popen_calls[0]
    assert args[args.index("-ngl") + 1] == "0"
    assert "force_ram" in (st.detail or "")


def test_no_vram_probe_in_decision_path(monkeypatch, tmp_path: Path) -> None:
    """Проб свободной VRAM и политик on_low_vram в модуле больше нет."""
    import inspect

    src = inspect.getsource(ms)
    assert "nvidia-smi" not in src
    assert "on_low_vram" not in src
    assert "vram_margin" not in src
    assert not hasattr(ms, "query_free_vram_mb")
    assert not hasattr(ms.ModelServer, "required_vram_mb")

    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    st = make_server(tmp_path, world).ensure()
    args = world.popen_calls[0]
    assert args[args.index("-ngl") + 1] == "99"   # GPU-старт по умолчанию
    assert st.mode == "started_gpu"


def test_vram_crash_automatic_ram_fallback(monkeypatch, tmp_path: Path) -> None:
    """(6) Падение старта по VRAM (лог) + allow_ram_fallback → ретрай с -ngl 0."""
    world = FakeWorld(tmp_path)
    world.crashes_left = 1
    world.crash_log_text = "llama_runner: CUDA error: out of memory\n"
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure()

    assert st.mode == "started_cpu"
    assert len(world.popen_calls) == 2
    assert [c[c.index("-ngl") + 1] for c in world.popen_calls] == ["99", "0"]
    assert "ретрай в RAM" in (st.detail or "")


def test_start_failed_non_vram_no_fallback(monkeypatch, tmp_path: Path) -> None:
    """Падение не по VRAM → ошибка start_failed, ретрая нет."""
    world = FakeWorld(tmp_path)
    world.crashes_left = 1
    world.crash_log_text = "error: invalid model file\n"
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "start_failed")

    assert len(world.popen_calls) == 1
    assert exc.details["exit_code"] == 1
    assert exc.details["log_tail"]
    assert Path(exc.details["log_path"]).is_file()


def test_vram_crash_no_fallback_when_disabled(monkeypatch, tmp_path: Path) -> None:
    """(6/нет) allow_ram_fallback=false → ошибка vram_exhausted без ретрая."""
    world = FakeWorld(tmp_path)
    world.crashes_left = 1
    world.crash_log_text = "ggml_backend_cuda: failed to allocate buffer\n"
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world, allow_ram_fallback=False)
    exc = error_of(srv.ensure, "vram_exhausted")

    assert len(world.popen_calls) == 1
    assert exc.details["log_path"]


def test_startup_timeout(monkeypatch, tmp_path: Path) -> None:
    """(7) Старт не поднялся за startup_timeout_sec → ошибка с логом."""
    world = FakeWorld(tmp_path)
    world.startup_delay_polls = 10**9  # health никогда не станет ok
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world, startup_timeout_sec=0.2, health_poll_sec=0.02)
    started = time.monotonic()
    exc = error_of(srv.ensure, "startup_timeout")
    elapsed = time.monotonic() - started

    assert elapsed >= 0.15
    assert exc.details["log_path"]
    assert isinstance(exc.details["log_tail"], list)
    assert len(world.popen_calls) == 1


def test_loading_server_is_waited_not_restarted(monkeypatch, tmp_path: Path) -> None:
    """llama-server отвечает 503 (грузится) → ждём, второй не запускаем."""
    world = FakeWorld(tmp_path)
    world.health = "loading"
    world.port_owner_pid = 321
    world.port_owner_name = "llama-server.exe"
    world.startup_delay_polls = 2
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure()

    assert st.running is True
    assert st.mode == "external"
    assert world.popen_calls == []


def test_loading_never_ready_times_out(monkeypatch, tmp_path: Path) -> None:
    """Внешний сервер вечно в loading → startup_timeout, без запуска."""
    world = FakeWorld(tmp_path)
    world.health = "loading"
    world.port_owner_pid = 321
    world.port_owner_name = "llama-server.exe"
    world.startup_delay_polls = 10**9
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world, startup_timeout_sec=0.15, health_poll_sec=0.02)
    error_of(srv.ensure, "startup_timeout")

    assert world.popen_calls == []


def test_single_flight_two_callers_one_start(monkeypatch, tmp_path: Path) -> None:
    """(8) Параллельные ensure_server → ровно один запуск."""
    world = FakeWorld(tmp_path)
    world.startup_delay_polls = 2
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, health_poll_sec=0.02)

    barrier = threading.Barrier(2)
    results: list[object] = []

    def call() -> None:
        barrier.wait(timeout=10)
        try:
            results.append(srv.ensure())
        except Exception as exc:  # noqa: BLE001
            results.append(exc)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(results) == 2
    assert all(isinstance(r, ServerStatus) and r.running for r in results)
    assert len(world.popen_calls) == 1


def test_auto_start_disabled(monkeypatch, tmp_path: Path) -> None:
    """(9) auto_start=false → ошибка без старта; explicit-старт работает."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, auto_start=False)

    exc = error_of(srv.ensure, "server_not_running")
    assert "BCC_AUTO_START" in str(exc) or "BCC_AUTO_START" in exc.hint
    assert world.popen_calls == []

    st = srv.ensure(explicit=True)
    assert st.running is True
    assert st.mode == "started_gpu"
    assert len(world.popen_calls) == 1


def test_status_without_start(monkeypatch, tmp_path: Path) -> None:
    """status() никогда не запускает сервер."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).status()

    assert st.running is False
    assert st.mode == "stopped"
    assert world.popen_calls == []


def test_started_record_status_uptime(monkeypatch, tmp_path: Path) -> None:
    """После нашего старта status() отдаёт mode/pid/log/uptime/started_by_us."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world)

    st = srv.ensure()
    second = srv.status()

    assert st.started_by_us is True
    assert second.started_by_us is True
    assert second.mode == "started_gpu"
    assert second.pid == st.pid
    assert second.uptime_sec is not None and second.uptime_sec >= 0.0
    assert second.log_path and Path(second.log_path).is_file()
    assert srv._config.server_state_path.is_file()  # noqa: SLF001


def test_shutdown_keep_alive_true(monkeypatch, tmp_path: Path) -> None:
    """(10/true) keep_alive_on_exit=true → сервер не трогаем."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, keep_alive_on_exit=True)

    srv.ensure()
    pid = world.port_owner_pid
    srv.shutdown()

    assert world.kills == []
    assert world.port_owner_pid == pid


def test_shutdown_kills_only_our_server(monkeypatch, tmp_path: Path) -> None:
    """(10/false) keep_alive_on_exit=false → гасим только свой процесс."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, keep_alive_on_exit=False)

    st = srv.ensure()
    srv.shutdown()

    assert world.kills == [["taskkill", "/PID", str(st.pid), "/F"]]


def test_shutdown_ignores_foreign_server(monkeypatch, tmp_path: Path) -> None:
    """(10) Внешний сервер (чужой pid) при shutdown не трогается."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, keep_alive_on_exit=False)

    srv.ensure()
    world.port_owner_pid = 9999  # сервер перезапустили извне — уже не наш
    srv.shutdown()

    assert world.kills == []


# ------------------------------------------------------------------ _kill_pid


def test_kill_pid_kills_confirmed_llama(monkeypatch) -> None:
    """Подтверждённый llama-server + успешный taskkill → True."""
    monkeypatch.setattr(ms, "pid_process_name", lambda pid: "llama-server.exe")
    calls: list[list[str]] = []

    def run(cmd, timeout: float = 15.0):  # noqa: ANN001
        calls.append([str(c) for c in cmd])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ms, "_run", run)

    assert ms._kill_pid(4321) is True
    assert calls == [["taskkill", "/PID", "4321", "/F"]]


def test_kill_pid_refuses_unresolved_name(monkeypatch) -> None:
    """Имя процесса не определено → fail-safe: PID не трогаем, taskkill не звали."""
    monkeypatch.setattr(ms, "pid_process_name", lambda pid: None)

    def run(cmd, timeout: float = 15.0):  # noqa: ANN001
        raise AssertionError("taskkill не должен запускаться при неизвестном имени")

    monkeypatch.setattr(ms, "_run", run)

    assert ms._kill_pid(4321) is False


def test_kill_pid_refuses_foreign_name(monkeypatch) -> None:
    monkeypatch.setattr(ms, "pid_process_name", lambda pid: "nginx.exe")
    monkeypatch.setattr(
        ms, "_run", lambda cmd, timeout=15.0: SimpleNamespace(returncode=0)
    )

    assert ms._kill_pid(4321) is False


def test_kill_pid_returns_false_on_taskkill_failure(monkeypatch) -> None:
    """taskkill вернул ошибку → False (kill не считается успешным)."""
    monkeypatch.setattr(ms, "pid_process_name", lambda pid: "llama-server.exe")
    monkeypatch.setattr(
        ms,
        "_run",
        lambda cmd, timeout=15.0: SimpleNamespace(returncode=1, stdout="", stderr="denied"),
    )

    assert ms._kill_pid(4321) is False


def test_pid_process_name_requires_csv_record(monkeypatch) -> None:
    """Служебные строки tasklist («INFO:»/«ИНФОРМАЦИЯ:») — не имя процесса."""

    def run(cmd, timeout: float = 15.0):  # noqa: ANN001
        return SimpleNamespace(
            returncode=0,
            stdout='"llama-server.exe","1234","Console","1","1 234 КБ"\n',
            stderr="",
        )

    monkeypatch.setattr(ms, "_run", run)
    assert ms.pid_process_name(1234) == "llama-server.exe"

    localized = "ИНФОРМАЦИЯ: задачи, соответствующие указанным критериям, отсутствуют.\n"
    monkeypatch.setattr(
        ms,
        "_run",
        lambda cmd, timeout=15.0: SimpleNamespace(returncode=0, stdout=localized, stderr=""),
    )
    assert ms.pid_process_name(1234) is None

    english = "INFO: No tasks are running which match the specified criteria.\n"
    monkeypatch.setattr(
        ms,
        "_run",
        lambda cmd, timeout=15.0: SimpleNamespace(returncode=0, stdout=english, stderr=""),
    )
    assert ms.pid_process_name(1234) is None


# --------------------------------------- явная диагностика неудачной остановки


def test_force_restart_kill_failure_raises_clear_error(
    monkeypatch, tmp_path: Path
) -> None:
    """taskkill вернул ошибку → kill_failed, а не старт на занятом порту."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "I:\\other\\Another-7B.gguf"
    world.port_owner_pid = 999
    world.port_owner_name = "llama-server.exe"
    world.kill_fails = True
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(lambda: srv.ensure(force_restart=True), "kill_failed")

    assert exc.details["pid"] == 999
    assert world.kills == [["taskkill", "/PID", "999", "/F"]]
    assert world.popen_calls == []


def test_force_restart_refuses_unknown_process_name(
    monkeypatch, tmp_path: Path
) -> None:
    """Имя владельца порта не определилось → fail-safe без kill, ошибка kill_failed."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = str(world.model_path)
    world.port_owner_pid = 999
    world.port_owner_name = None  # tasklist не смог вернуть имя процесса
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(lambda: srv.ensure(force_restart=True), "kill_failed")

    assert world.kills == []
    assert world.popen_calls == []


def test_external_server_relative_model_path_matches(
    monkeypatch, tmp_path: Path
) -> None:
    """Внешний сервер с относительным `-m model.gguf` — не ложный model_mismatch."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "Bonsai-8B-Q1_0.gguf"  # относительный путь к той же модели
    world.port_owner_pid = 777
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    st = make_server(tmp_path, world).ensure()

    assert st.model_matches is True
    assert world.popen_calls == []
    assert world.kills == []


def test_other_model_with_other_name_still_mismatches(
    monkeypatch, tmp_path: Path
) -> None:
    """Другая модель с другим именем файла по-прежнему даёт model_mismatch."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "I:\\other\\Another-7B.gguf"
    world.port_owner_pid = 999
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)

    exc = error_of(make_server(tmp_path, world).ensure, "model_mismatch")

    assert exc.needs_confirmation is True


def test_vram_failure_not_triggered_by_info_lines(monkeypatch, tmp_path: Path) -> None:
    """Упоминание VRAM в информационной строке — не повод для RAM-ретрая."""
    world = FakeWorld(tmp_path)
    world.crashes_left = 1
    world.crash_log_text = (
        "load_model: using device CUDA0\n"
        "compute buffer size 1000.00 MiB, VRAM buffer 500.00 MiB\n"
        "error: could not load model\n"
    )
    patch_world(monkeypatch, world)

    srv = make_server(tmp_path, world)
    exc = error_of(srv.ensure, "start_failed")

    assert len(world.popen_calls) == 1  # авто-ретря в RAM не было
    assert "VRAM buffer" in "\n".join(exc.details["log_tail"])


# ------------------------------------------- Job Object клиента MCP (Windows)

BREAKAWAY = getattr(ms.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)


def test_breakaway_used_in_auto_mode(monkeypatch, tmp_path: Path) -> None:
    """auto: запуск идёт с CREATE_BREAKAWAY_FROM_JOB (уход из job клиента)."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, detach_from_job="auto")

    srv.ensure()

    assert len(world.popen_creationflags) == 1
    assert world.popen_creationflags[0] & BREAKAWAY
    assert world.detached_launches == 0


def test_breakaway_denied_uses_detached_launch(monkeypatch, tmp_path: Path) -> None:
    """auto + keep_alive_on_exit: job запретил breakaway → отдельный запуск (WMI)."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.deny_breakaway = True
    srv = make_server(tmp_path, world, detach_from_job="auto", keep_alive_on_exit=True)

    st = srv.ensure()

    assert st.running is True
    assert st.mode == "started_gpu"
    assert st.pid == world.port_owner_pid       # pid владельца порта (llama-server)
    assert st.pid is not None
    assert "переживает закрытие клиента" in (st.detail or "")
    assert world.detached_launches == 1
    assert world.popen_creationflags == []      # успешных обычных Popen не было
    assert world.popen_attempts == [ms._NO_WINDOW | BREAKAWAY]

    launchers = list((tmp_path / ".compressor" / "logs").glob("*.launch.cmd"))
    assert len(launchers) == 1
    body = launchers[0].read_text(encoding=ms._oem_encoding(), errors="replace")
    assert body.startswith("@echo off")
    assert "llama-server.exe" in body
    assert "-ngl 99" in body

    # Пометка о detached-запуске сохраняется и видна в последующем status().
    assert "переживает закрытие клиента" in (srv.status().detail or "")


def test_detached_launch_is_hidden(monkeypatch, tmp_path: Path) -> None:
    """Окно лаунчера скрыто: Win32_ProcessStartup.ShowWindow = 0 (SW_HIDE)."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.deny_breakaway = True
    srv = make_server(tmp_path, world, detach_from_job="auto")

    srv.ensure()

    assert len(world.wmi_scripts) == 1
    script = world.wmi_scripts[0]
    assert "Win32_ProcessStartup" in script
    assert "ShowWindow = 0" in script
    assert "$ErrorActionPreference='Stop'" in script
    # Обычный (не detached) запуск тоже без окна: CREATE_NO_WINDOW.
    assert world.popen_attempts == [ms._NO_WINDOW | BREAKAWAY]


def test_plain_popen_uses_no_window_flag(monkeypatch, tmp_path: Path) -> None:
    """Обычный запуск llama-server не создаёт консольного окна."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, detach_from_job="never")

    srv.ensure()

    assert world.popen_creationflags == [ms._NO_WINDOW]
    assert ms._NO_WINDOW == 0 or ms._NO_WINDOW == getattr(
        ms.subprocess, "CREATE_NO_WINDOW", 0
    )


def test_breakaway_denied_plain_when_kill_on_exit(monkeypatch, tmp_path: Path) -> None:
    """auto + keep_alive_on_exit=false: сервер должен умереть с клиентом → Popen."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.deny_breakaway = True
    srv = make_server(tmp_path, world, detach_from_job="auto", keep_alive_on_exit=False)

    st = srv.ensure()

    assert st.running is True
    assert world.detached_launches == 0
    assert world.popen_creationflags == [ms._NO_WINDOW]
    assert len(world.popen_attempts) == 2       # breakaway, затем обычный запуск


def test_detached_unavailable_falls_back(monkeypatch, tmp_path: Path) -> None:
    """auto: job запретил breakaway и WMI недоступен → обычный Popen с пометкой."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.deny_breakaway = True
    world.wmi_unavailable = True
    srv = make_server(tmp_path, world, detach_from_job="auto")

    st = srv.ensure()

    assert st.running is True
    assert "detached недоступен" in (st.detail or "")
    assert world.popen_creationflags == [ms._NO_WINDOW]


def test_detach_never_uses_plain_popen(monkeypatch, tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    srv = make_server(tmp_path, world, detach_from_job="never")

    srv.ensure()

    assert world.popen_creationflags == [ms._NO_WINDOW]
    assert world.popen_attempts == [ms._NO_WINDOW]
    assert world.detached_launches == 0


def test_detached_crash_is_detected(monkeypatch, tmp_path: Path) -> None:
    """В detached-режиме смерть лаунчера видна по исчезновению pid-а."""
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    world.deny_breakaway = True
    world.detached_crashes_left = 1
    world.crash_log_text = "CUDA error: out of memory\n"
    srv = make_server(tmp_path, world, detach_from_job="auto")

    st = srv.ensure()

    # Первый (detached) запуск умер → автоматический ретрай в RAM (тоже detached).
    assert st.mode == "started_cpu"
    assert world.detached_launches == 2
    logs_dir = tmp_path / ".compressor" / "logs"
    bodies = [
        p.read_text(encoding=ms._oem_encoding(), errors="replace")
        for p in logs_dir.glob("*.launch.cmd")
    ]
    assert any("-ngl 0" in body for body in bodies)


# ------------------------------------------------------- compressor integration


class RecordingModelServer:
    """Фейковый шлюз auto-start: считает вызовы ensure(), может кидать ошибку."""

    def __init__(self, events: list[str] | None = None) -> None:
        self.calls = 0
        self.error: ModelServerError | None = None
        self.events = events if events is not None else []

    def ensure(self, **kwargs):  # noqa: ANN003
        self.calls += 1
        self.events.append("ensure")
        if self.error is not None:
            raise self.error


class OrderCounter(FakeCounter):
    """Счётчик, фиксирующий порядок обращений (для проверки pre-check)."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(chars_per_token=4)
        self.events = events

    def estimate(self, text: str) -> int:
        self.events.append("estimate")
        return super().estimate(text)

    def count(self, text: str):  # noqa: ANN201
        self.events.append("count")
        return super().count(text)


def _compressor(config, counter, state, model_server) -> Compressor:
    return Compressor(config, FakeClient(), counter, state, model_server)


def test_gateway_runs_before_tokenization(config, state) -> None:
    """Для крупного документа сервер поднимается ДО точной токенизации."""
    events: list[str] = []
    gateway = RecordingModelServer(events)
    comp = Compressor(config, FakeClient(), OrderCounter(events), state, gateway)

    comp.compress(make_doc("б" * 16000))  # ~4000 токенов > min_input_tokens

    assert events.index("ensure") < events.index("count")


def test_gateway_skipped_for_small_docs(config, state, counter) -> None:
    """Документ заведомо ниже порога не поднимает сервер модели."""
    gateway = RecordingModelServer()
    comp = _compressor(config, counter, state, gateway)

    result = comp.compress(make_doc("б" * 1000))  # ~250 токенов

    assert gateway.calls == 0
    assert result.skipped_reason == "input_below_threshold"


def test_gateway_skipped_on_cache_hit(config, state, counter) -> None:
    """Кэш-хит не требует работающего сервера (кэш смотрим до шлюза)."""
    doc = make_doc("б" * 16000)
    _compressor(config, counter, state, None).compress(doc)

    gateway = RecordingModelServer()
    result = _compressor(config, counter, state, gateway).compress(doc)

    assert result.cache_hit is True
    assert gateway.calls == 0


def test_compressor_ensures_server_once_per_instance(config, counter, state) -> None:
    gateway = RecordingModelServer()
    comp = _compressor(config, counter, state, gateway)
    doc = make_doc("б" * 16000)  # ~4000 токенов > min_input_tokens

    comp.compress(doc)
    comp.compress(doc)

    assert gateway.calls == 1  # шлюз один раз на инстанс, а не на каждый вызов


def test_compressor_query_ensures_server(config, counter, state) -> None:
    gateway = RecordingModelServer()
    comp = _compressor(config, counter, state, gateway)

    comp.query(make_doc("б" * 16000), "найди число")

    assert gateway.calls == 1


def test_compressor_propagates_needs_confirmation(config, counter, state) -> None:
    gateway = RecordingModelServer()
    gateway.error = ModelServerError(
        "на порту 8080 работает llama-server с другой моделью",
        code="model_mismatch",
        needs_confirmation=True,
        required_action="start_server(force_restart=true)",
    )
    comp = _compressor(config, counter, state, gateway)

    with pytest.raises(ModelServerError) as excinfo:
        comp.compress(make_doc("б" * 16000))

    resp = _error_response(excinfo.value)
    assert resp["needs_confirmation"] is True
    assert resp["required_action"] == "start_server(force_restart=true)"
    assert resp["code"] == "model_mismatch"


def test_compressor_without_gateway_works(config, counter, state) -> None:
    """model_server=None (юнит-тесты/скрипты со фейками) — шлюз отключён."""
    comp = _compressor(config, counter, state, None)

    result = comp.compress(make_doc("б" * 16000))

    assert result.content.strip()


# ---------------------------------------------------------------- MCP-инструменты


def test_registry_includes_new_tools() -> None:
    async def run() -> set[str]:
        return {t.name for t in await build_server().list_tools()}

    names = asyncio.run(run())
    assert {"server_status", "start_server"} <= names


def _patch_get_app(monkeypatch, srv: ModelServer) -> None:
    monkeypatch.setattr(
        server_mod, "get_app", lambda: SimpleNamespace(model_server=srv)
    )


def test_server_status_tool_does_not_start(monkeypatch, tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    _patch_get_app(monkeypatch, make_server(tmp_path, world))

    resp = server_mod.server_status()

    assert resp["running"] is False
    assert resp["mode"] == "stopped"
    assert {"port", "pid", "log_path", "uptime_sec", "detail"} <= set(resp)
    assert "free_vram_mb" not in resp      # проб VRAM больше нет
    assert world.popen_calls == []


def test_start_server_tool_starts(monkeypatch, tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    _patch_get_app(monkeypatch, make_server(tmp_path, world))

    resp = server_mod.start_server()

    assert resp["running"] is True
    assert resp["mode"] == "started_gpu"
    assert len(world.popen_calls) == 1


def test_start_server_tool_force_ram(monkeypatch, tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    patch_world(monkeypatch, world)
    _patch_get_app(monkeypatch, make_server(tmp_path, world))

    resp = server_mod.start_server(force_ram=True)

    assert resp["mode"] == "started_cpu"
    assert world.popen_calls[0][world.popen_calls[0].index("-ngl") + 1] == "0"


def test_start_server_tool_returns_confirmation(monkeypatch, tmp_path: Path) -> None:
    """start_server без force_restart при чужой модели → needs_confirmation."""
    world = FakeWorld(tmp_path)
    world.health = "ok"
    world.props_model = "I:\\other\\Another-7B.gguf"
    world.port_owner_pid = 999
    world.port_owner_name = "llama-server.exe"
    patch_world(monkeypatch, world)
    _patch_get_app(monkeypatch, make_server(tmp_path, world))

    resp = server_mod.start_server()

    assert resp["needs_confirmation"] is True
    assert resp["required_action"] == "start_server(force_restart=true)"
    assert world.popen_calls == []


def test_error_response_still_hints_llm_error() -> None:
    """(11) LLMError сохраняет понятный hint (обратная совместимость)."""
    resp = _error_response(LLMError("модель недоступна"))

    assert resp["error"]
    assert "start_server.ps1" in resp["hint"]


def test_error_response_structured_for_model_server_error() -> None:
    exc = ModelServerError(
        "порт 8080 занят",
        code="port_busy",
        hint="освободите порт",
        status=ServerStatus(port=8080).to_dict(),
        details={"pid": 1},
    )

    resp = _error_response(exc)

    assert resp["code"] == "port_busy"
    assert resp["hint"] == "освободите порт"
    assert resp["server"]["port"] == 8080
    assert resp["details"] == {"pid": 1}
