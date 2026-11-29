"""Тесты chunking: категории, tiling, overlap, границы, жёсткий split."""

from __future__ import annotations

import pytest

from bonsai_compressor.chunking import chunk_text
from bonsai_compressor.document import (
    CATEGORY_CODE,
    CATEGORY_MARKUP,
    CATEGORY_STRUCTURED,
    CATEGORY_TEXT,
)

from fakes import FakeCounter

TARGET = 16000
OVERLAP = 400


def _make_text(category: str, n: int) -> str:
    parts = []
    for i in range(n):
        if category == CATEGORY_TEXT:
            parts.append(f"# Section {i}\n\n" + f"Paragraph about section {i}. " * 150)
        elif category == CATEGORY_CODE:
            parts.append(
                f"def func_{i}():\n" + "    x = 1\n" * 120 + f"    return {i}\n"
            )
        elif category == CATEGORY_MARKUP:
            parts.append(
                f"<section id=\"{i}\">\n" + "<p>content</p>\n" * 120 + "</section>\n"
            )
        elif category == CATEGORY_STRUCTURED:
            parts.append(
                f"\"key_{i}\": {{\n"
                + "".join(f'  "field_{j}": {j},\n' for j in range(60))
                + "}\n"
            )
    return "\n\n".join(parts)


@pytest.mark.parametrize(
    "category",
    [CATEGORY_TEXT, CATEGORY_CODE, CATEGORY_MARKUP, CATEGORY_STRUCTURED],
)
def test_multi_chunk_and_tiling(category: str) -> None:
    text = _make_text(category, 200)
    counter = FakeCounter(chars_per_token=4)
    chunks = chunk_text(text, category, TARGET, OVERLAP, counter)

    assert len(chunks) > 1
    # базовые границы покрывают текст без пропусков/наложений
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for a, b in zip(chunks, chunks[1:]):
        assert a.end_char == b.start_char
    # чанки не превышают target сильно
    for c in chunks:
        assert c.tokens <= TARGET + 2500


def test_single_chunk_below_target() -> None:
    text = "short document " * 100  # ~1500 chars < target
    counter = FakeCounter(chars_per_token=4)
    chunks = chunk_text(text, CATEGORY_TEXT, TARGET, OVERLAP, counter)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_overlap_applied_and_aligned() -> None:
    text = _make_text(CATEGORY_TEXT, 200)
    counter = FakeCounter(chars_per_token=4)
    chunks = chunk_text(text, CATEGORY_TEXT, TARGET, OVERLAP, counter)

    # первый чанк — без overlap
    assert chunks[0].text == text[: chunks[0].end_char]

    for i in range(1, len(chunks)):
        base = text[chunks[i].start_char : chunks[i].end_char]
        assert chunks[i].text.endswith(base)
        tail = chunks[i].text[: len(chunks[i].text) - len(base)]
        assert tail  # overlap не пустой
        prev = chunks[i - 1].text
        idx = len(prev) - len(tail)
        assert prev[idx:] == tail  # tail — суффикс предыдущего чанка
        assert idx == 0 or prev[idx - 1] == "\n"  # выровнено по строке


def test_hard_split_for_oversized_unit() -> None:
    text = "a" * 200_000  # один гигантский «юнит» без структурных границ
    counter = FakeCounter(chars_per_token=4)
    chunks = chunk_text(text, CATEGORY_TEXT, TARGET, OVERLAP, counter)
    assert len(chunks) > 1
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for c in chunks:
        assert c.tokens <= TARGET + 2500
    # базовые диапазоны полностью покрывают исходный текст (без потерь)
    covered = sum(c.end_char - c.start_char for c in chunks)
    assert covered == len(text)


def test_overlap_skipped_when_zero() -> None:
    text = _make_text(CATEGORY_TEXT, 100)
    counter = FakeCounter(chars_per_token=4)
    chunks = chunk_text(text, CATEGORY_TEXT, TARGET, 0, counter)
    for c in chunks:
        base = text[c.start_char : c.end_char]
        assert c.text == base  # без overlap текст совпадает с базовым диапазоном


def test_hard_split_long_line_then_short_lines_no_duplicate() -> None:
    """Регрессия: после sub-сплитов длинной строки buf_start обязан продвинуться.

    Раньше финальный кусок начинался со старого buf_start и дублировал весь
    уже нарезанный диапазон (задвоение фактов в residue, битые start_char).
    """
    text = "A" * 30 + "\n" + "hello\n" + "bye\n"  # длинная строка + короткие
    counter = FakeCounter(chars_per_token=1)
    chunks = chunk_text(
        text, CATEGORY_STRUCTURED, target_tokens=10, overlap_tokens=0, counter=counter
    )

    assert len(chunks) > 1
    # куски идут подряд без перекрытий и в сумме дают ровно исходный текст
    for a, b in zip(chunks, chunks[1:]):
        assert a.end_char <= b.start_char
    assert sum(c.end_char - c.start_char for c in chunks) == len(text)
    assert "".join(c.text for c in chunks) == text
