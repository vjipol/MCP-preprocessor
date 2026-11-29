#!/usr/bin/env python
"""Восстановление крупных файлов, которые не попадают в git-репозиторий.

GitHub не принимает файлы больше 100 МБ, поэтому модель GGUF и бинарники
llama.cpp исключены из коммитов (см. .gitignore). Скрипт проверяет их наличие
и, если указать локальный источник, копирует файлы на место.

Запуск из корня репозитория:

    python -X utf8 scripts/fetch_models.py                      # только проверка
    python -X utf8 scripts/fetch_models.py --model-src D:\\models\\Bonsai-8B-Q1_0.gguf
    python -X utf8 scripts/fetch_models.py --llama-src C:\\llama.cpp\\bin\\cuda

Альтернатива копированию — переменные окружения BCC_MODEL_PATH и BCC_LLAMA_BIN:
тогда файлы можно оставить где угодно, а config.py возьмёт абсолютные пути
из них (относительные пути в config.yaml раскрываются от корня репозитория).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_REL = Path("models") / "Bonsai-8B" / "Bonsai-8B-Q1_0.gguf"
LLAMA_REL = Path("vendor") / "llama.cpp" / "bin" / "cuda" / "llama-server.exe"


def human_size(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()  # noqa: S324 — сверка целостности файла, не секрет
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(label: str, rel: Path) -> bool:
    """Напечатать состояние файла; вернуть True, если он на месте."""
    path = PROJECT_ROOT / rel
    if path.is_file():
        print(f"  [OK]      {label}: {rel.as_posix()} ({human_size(path.stat().st_size)})")
        return True
    print(f"  [MISSING]  {label}: {rel.as_posix()}")
    return False


def copy_into(rel: Path, source: Path, what: str) -> bool:
    """Скопировать файл/каталог `source` в `rel` внутри репозитория."""
    target = PROJECT_ROOT / rel
    if not source.exists():
        print(f"  [!] источник не найден: {source}")
        return False
    if target.exists():
        print(f"  [=] уже на месте, пропускаю: {rel.as_posix()}")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        print(f"  [+] скопирован каталог {what}: {source} -> {rel.as_posix()}")
    else:
        shutil.copy2(source, target)
        print(f"  [+] скопирован {what}: {source} -> {rel.as_posix()}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-src",
        metavar="GGUF",
        help="локальный путь к Bonsai-8B-Q1_0.gguf (или каталог с ним)",
    )
    parser.add_argument(
        "--llama-src",
        metavar="DIR",
        help="локальный путь к каталогу bin/cuda сборки llama.cpp",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="после копирования напечатать MD5 файлов",
    )
    args = parser.parse_args()

    if args.model_src:
        src = Path(args.model_src)
        if src.is_dir():
            found = sorted(src.glob("Bonsai-8B-Q1_0*.gguf"))
            if not found:
                print(f"[!] в каталоге {src} нет файла Bonsai-8B-Q1_0*.gguf")
                return 1
            src = found[0]
        copy_into(MODEL_REL, src, "модель")

    if args.llama_src:
        copy_into(LLAMA_REL.parent, Path(args.llama_src), "llama.cpp bin/cuda")

    print("Состояние крупных файлов:")
    model_ok = describe("модель", MODEL_REL)
    llama_ok = describe("llama-server", LLAMA_REL)

    if args.verify:
        for rel in (MODEL_REL, LLAMA_REL):
            path = PROJECT_ROOT / rel
            if path.is_file():
                print(f"  md5 {rel.name}: {md5(path)}")

    if model_ok and llama_ok:
        print("\nВсё на месте — можно запускать MCP-сервер.")
        return 0

    print(
        "\nЧтобы запустить сервер, положите файлы на место одним из способов:\n"
        "  1) python -X utf8 scripts/fetch_models.py --model-src <путь> --llama-src <путь>\n"
        "  2) задайте BCC_MODEL_PATH и BCC_LLAMA_BIN (абсолютные пути),"
        " не меняя config.yaml"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())