"""Чтение, проверка и нормализация входных документов (ТЗ п.17.1-3, п.18, п.22)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .errors import InputFileError

# Типы из ТЗ п.18. Произвольные текстовые файлы тоже допускаются,
# если содержимое успешно декодируется.
CODE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".css", ".sql"}
MARKUP_EXTENSIONS = {".html", ".htm", ".xml"}
STRUCTURED_EXTENSIONS = {".json", ".yaml", ".yml", ".toml", ".ini"}
TEXT_EXTENSIONS = {".txt", ".md", ".log"}

KNOWN_EXTENSIONS = (
    CODE_EXTENSIONS | MARKUP_EXTENSIONS | STRUCTURED_EXTENSIONS | TEXT_EXTENSIONS
)

# Категории влияют на приоритеты границ chunking'а (ТЗ п.8.3, п.19)
CATEGORY_CODE = "code"
CATEGORY_MARKUP = "markup"
CATEGORY_STRUCTURED = "structured"
CATEGORY_TEXT = "text"


@dataclass
class Document:
    path: str
    text: str
    file_type: str          # категория: code / markup / structured / text
    extension: str
    size_bytes: int
    sha256: str


def categorize(extension: str) -> str:
    ext = extension.lower()
    if ext in CODE_EXTENSIONS:
        return CATEGORY_CODE
    if ext in MARKUP_EXTENSIONS:
        return CATEGORY_MARKUP
    if ext in STRUCTURED_EXTENSIONS:
        return CATEGORY_STRUCTURED
    return CATEGORY_TEXT


def _looks_binary(data: bytes) -> bool:
    """Простая эвристика: NUL-байты в первых 8 КБ — признак бинарного файла."""
    return b"\x00" in data[:8192]


def normalize_text(text: str) -> str:
    """Нормализация: BOM, CRLF/CR -> LF (ТЗ п.17.3)."""
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def decode_bytes(data: bytes, path: Path) -> str:
    if _looks_binary(data):
        raise InputFileError(
            f"Файл выглядит как бинарный и не может быть обработан: {path}"
        )
    for encoding in ("utf-8", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise InputFileError(
        f"Не удалось декодировать файл (пробовали utf-8, cp1251): {path}"
    )


def read_document(path: str | Path) -> Document:
    """Чтение файла с проверками безопасности из ТЗ п.22."""
    p = Path(path).expanduser()
    if not p.exists():
        raise InputFileError(f"Файл не существует: {p}")
    if not p.is_file():
        raise InputFileError(f"Путь не является файлом: {p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise InputFileError(f"Файл недоступен для чтения: {p} ({exc})") from exc

    text = normalize_text(decode_bytes(data, p))
    ext = p.suffix.lower()
    return Document(
        path=str(p),
        text=text,
        file_type=categorize(ext),
        extension=ext,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def document_from_text(text: str, source: str = "<text>") -> Document:
    """Документ из строки (для compress_text)."""
    normalized = normalize_text(text)
    return Document(
        path=source,
        text=normalized,
        file_type=CATEGORY_TEXT,
        extension="",
        size_bytes=len(normalized.encode("utf-8")),
        sha256=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
    )
