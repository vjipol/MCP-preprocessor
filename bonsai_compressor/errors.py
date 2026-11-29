"""Типы ошибок компрессора."""


class CompressorError(Exception):
    """Базовая ошибка компрессора с понятным сообщением для MCP-клиента."""


class InputFileError(CompressorError):
    """Проблема с входным файлом (нет файла, бинарный, не декодируется)."""


class LLMError(CompressorError):
    """Ошибка обращения к локальному llama-server / Bonsai."""

    def __init__(self, message: str, chunk_index: int | None = None):
        self.chunk_index = chunk_index
        if chunk_index is not None:
            message = f"[chunk {chunk_index}] {message}"
        super().__init__(message)


class ModelServerError(CompressorError):
    """Сервер модели не готов к работе (см. model_server.py).

    Несёт структурированный ответ для агента: машиночитаемый `code`, словарь
    состояния сервера, флаг `needs_confirmation` и `required_action` — что
    именно нужно сделать вызывающему, чтобы продолжить (например, подтвердить
    RAM-режим вызовом `start_server(force_ram=true)`).

    Коды:
      server_not_running  — авто-старт отключён (BCC_AUTO_START=0)
      port_busy           — порт занят посторонним процессом (не llama-server)
      model_mismatch      — на порту llama-server с другой моделью
      binary_missing      — не найден llama-server.exe
      model_file_missing  — не найден файл модели
      vram_exhausted      — старт упал при загрузке в GPU
      startup_timeout     — сервер не поднялся за startup_timeout_sec
      start_failed        — процесс завершился с ошибкой
      restart_failed      — не удалось остановить текущий сервер
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        hint: str = "",
        needs_confirmation: bool = False,
        required_action: str = "",
        status: dict | None = None,
        details: dict | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.hint = hint
        self.needs_confirmation = needs_confirmation
        self.required_action = required_action
        self.status = status
        self.details = details or {}

    def to_dict(self) -> dict:
        """Структурированный ответ для MCP-клиента (совместим с _error_response)."""
        resp: dict = {"error": str(self), "code": self.code}
        if self.needs_confirmation:
            resp["needs_confirmation"] = True
        if self.required_action:
            resp["required_action"] = self.required_action
        if self.hint:
            resp["hint"] = self.hint
        if self.status is not None:
            resp["server"] = self.status
        if self.details:
            resp["details"] = self.details
        return resp
