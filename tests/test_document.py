"""Тесты чтения/категоризации/нормализации документов."""

from __future__ import annotations

import pytest

from bonsai_compressor.document import (
    CATEGORY_CODE,
    CATEGORY_MARKUP,
    CATEGORY_STRUCTURED,
    CATEGORY_TEXT,
    categorize,
    document_from_text,
    normalize_text,
    read_document,
)
from bonsai_compressor.errors import InputFileError


def test_categorize() -> None:
    assert categorize(".py") == CATEGORY_CODE
    assert categorize(".html") == CATEGORY_MARKUP
    assert categorize(".json") == CATEGORY_STRUCTURED
    assert categorize(".md") == CATEGORY_TEXT
    assert categorize(".unknown") == CATEGORY_TEXT  # произвольный текст по умолчанию


def test_normalize_bom_and_crlf() -> None:
    assert normalize_text("\ufeffhello") == "hello"
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"


def test_read_document(tmp_path) -> None:
    p = tmp_path / "doc.py"
    p.write_text("print('hi')\n", encoding="utf-8")
    doc = read_document(p)
    assert doc.file_type == CATEGORY_CODE
    assert doc.text == "print('hi')\n"
    assert doc.sha256  # непустой хэш


def test_read_missing_file() -> None:
    with pytest.raises(InputFileError):
        read_document("I:/definitely/not/here.txt")


def test_read_binary_file(tmp_path) -> None:
    p = tmp_path / "bin.dat"
    p.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(InputFileError):
        read_document(p)


def test_document_from_text_sha() -> None:
    doc = document_from_text("hello world", source="snippet")
    assert doc.file_type == CATEGORY_TEXT
    assert doc.path == "snippet"
    assert doc.sha256
