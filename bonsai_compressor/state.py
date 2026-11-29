"""Персистентное состояние компрессора (ТЗ п.23-25).

Три хранилища в state_dir (.compressor):
  - checkpoints/<doc_hash>.json  — промежуточные residue по чанкам (для resume);
  - cache/<cache_key>.json       — готовые результаты прогонов (для кэша);
  - runs.jsonl                   — журнал всех запусков с метриками.

Параметр `variant` изолирует чекпоинты разных режимов по одному документу:
пустая строка — обычная компрессия (`<doc_hash[:32]>.json`), непустая —
например `q<query_hash[:8]>` для точечного поиска
(`<doc_hash[:24]>-q<query_hash[:8]>.json`). Так query-прогоны не переиспользуют
residue обычной компрессии и не смешиваются между разными запросами.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    # Уникальное tmp-имя (pid + поток): параллельные записи одного и того же
    # файла не перемешивают данные. Фиксированное имя .tmp при гонке давало
    # бы битый JSON (load самозлечивается, но resume теряется).
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp, path)


class StateManager:
    """Чтение/запись чекпоинтов, кэша результатов и журнала запусков."""

    def __init__(self, config) -> None:
        self._config = config
        config.ensure_dirs()
        self.checkpoints_dir: Path = config.checkpoints_dir
        self.cache_dir: Path = config.cache_dir
        self.runs_log_path: Path = config.runs_log_path
        # MCP-обработчики выполняются в threadpool: append под замком, чтобы
        # строки журнала параллельных вызовов не перемешались.
        self._log_lock = threading.Lock()

    # ------------------------------------------------------------ checkpoints

    def load_checkpoint(
        self, doc_hash: str, fingerprint: str, variant: str = ""
    ) -> dict[int, dict]:
        """Вернуть {chunk_index: {"chunk_hash", "residue"}} либо пустой dict.

        Возвращаются только чанки из чекпоинта с совпавшим `fingerprint`;
        записи без fingerprint (или с чужим) считаются несовпавшими — они не
        переиспользуются, чтобы вырожденные residue от старых параметров
        сэмплирования не попадали в новый прогон.
        """
        path = self._checkpoint_path(doc_hash, variant)
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        if raw.get("fingerprint") != fingerprint:
            return {}
        result: dict[int, dict] = {}
        for rec in raw.get("chunks") or []:
            try:
                result[int(rec["index"])] = {
                    "chunk_hash": rec["chunk_hash"],
                    "residue": rec["residue"],
                }
            except (KeyError, TypeError, ValueError):
                continue
        return result

    def save_checkpoint(
        self,
        doc_hash: str,
        records: list[dict],
        fingerprint: str,
        variant: str = "",
    ) -> None:
        data = {
            "doc_hash": doc_hash,
            "variant": variant,
            "fingerprint": fingerprint,
            "updated_at": time.time(),
            "chunks": records,
        }
        _atomic_write_json(self._checkpoint_path(doc_hash, variant), data)

    def clear_checkpoint(self, doc_hash: str, variant: str = "") -> None:
        path = self._checkpoint_path(doc_hash, variant)
        if path.is_file():
            path.unlink()

    def _checkpoint_path(self, doc_hash: str, variant: str = "") -> Path:
        stem = doc_hash[:32] if not variant else f"{doc_hash[:24]}-{variant}"
        return self.checkpoints_dir / f"{stem}.json"

    # --------------------------------------------------------------- results

    def get_cached_result(self, cache_key: str) -> dict | None:
        path = self.cache_dir / f"{cache_key}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def save_cached_result(self, cache_key: str, result: dict) -> None:
        _atomic_write_json(self.cache_dir / f"{cache_key}.json", result)

    # ------------------------------------------------------------------ runs

    def log_run(self, record: dict) -> None:
        record = dict(record)
        record.setdefault("timestamp", time.time())
        line = json.dumps(record, ensure_ascii=False)
        with self._log_lock:
            with self.runs_log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def read_runs(self) -> list[dict]:
        if not self.runs_log_path.is_file():
            return []
        runs: list[dict] = []
        for line in self.runs_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return runs
