"""Структурно-осознанный chunking (ТЗ п.8, п.19).

Алгоритм:
  1. Точная токенизация всего документа (через TokenCounter).
  2. Разбиение на «структурные единицы» по категории файла (code / markup /
     structured / text) — единицы выбираются по приоритету границ:
       code:       классы / функции / импорты / декораторы / пустые строки;
       markup:     закрывающие/открывающие блочные теги;
       structured: ключи верхнего уровня (JSON/YAML/TOML/INI);
       text:       заголовки / абзацы.
  3. Жадная сборка единиц в чанки до target_tokens.
  4. Жёсткое token-based разбиение как последний рубеж для слишком больших единиц.
  5. Overlap 400 токенов на границах (кроме первого чанка) с выравниванием
     по границе строки.

Подсчёт токенов для единиц оценивается по плотности символов/токен документа,
чтобы не делать тысячи HTTP-запросов /tokenize; точный подсчёт выполняется
один раз на каждый итоговый чанк.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .document import CATEGORY_CODE, CATEGORY_MARKUP, CATEGORY_STRUCTURED, CATEGORY_TEXT


@dataclass
class Chunk:
    index: int
    text: str
    tokens: int
    start_char: int  # базовая граница (без overlap), для inspect_chunks
    end_char: int

    @property
    def preview(self, limit: int = 200) -> str:
        text = self.text.strip()
        return text[:limit] + ("…" if len(text) > limit else "")


# --------------------------------------------------------------------------
# Шаблоны границ по категориям. Приоритет границ задаётся порядком альтернатив
# внутри регулярного выражения (см. ТЗ п.8.3).
# --------------------------------------------------------------------------

_CODE_RE = re.compile(
    r"(?=^(?:class|def|async\s+def)\b|^@|^(?:import|from)\b|^\s*$)",
    re.MULTILINE,
)

_MARKUP_RE = re.compile(
    r"(?=^\s*</?(?:div|section|article|header|footer|main|nav|aside|"
    r"table|thead|tbody|tfoot|tr|td|th|ul|ol|li|p|h[1-6]|pre|blockquote|"
    r"form|fieldset|legend|script|style|head|body|html|title|meta|link|br|hr|img)\b"
    r"|^\s*$)",
    re.MULTILINE,
)

_STRUCTURED_RE = re.compile(
    r"(?=^\s*[\[\{]"
    r"|^\s*[\"']?[A-Za-z0-9_.\-]+[\"']?\s*:"
    r"|^\s*[\"']?[A-Za-z0-9_.\-]+[\"']?\s*="
    r"|^\s*$)",
    re.MULTILINE,
)

_TEXT_RE = re.compile(r"(?=^#{1,6}\s|^\s*$)", re.MULTILINE)

_PATTERNS = {
    CATEGORY_CODE: [_CODE_RE],
    CATEGORY_MARKUP: [_MARKUP_RE],
    CATEGORY_STRUCTURED: [_STRUCTURED_RE],
    CATEGORY_TEXT: [_TEXT_RE],
}


@dataclass
class _Unit:
    start: int
    end: int
    text: str
    est_tokens: int


@dataclass
class _RawChunk:
    text: str
    start_char: int
    end_char: int


# -------------------------------------------------------------------------- api

def chunk_text(
    text: str,
    category: str,
    target_tokens: int,
    overlap_tokens: int,
    counter,
) -> list[Chunk]:
    """Разбить текст на структурные чанки с overlap.

    `counter` — объект с методом count(text) -> TokenCount (см. tokenization.py).
    """
    if not text:
        return []
    total = counter.count(text)
    if total.tokens <= target_tokens:
        return [Chunk(0, text, total.tokens, 0, len(text))]

    if overlap_tokens >= target_tokens:
        overlap_tokens = max(0, target_tokens - 1)
    density = len(text) / total.tokens if total.tokens > 0 else max(len(text), 1)

    units = _build_units(text, category, density)
    raw_chunks = _pack_units(units, target_tokens, density)
    return _apply_overlap(raw_chunks, overlap_tokens, density, counter)


# ------------------------------------------------------------------ unit split

def _units_from_patterns(text: str, patterns: list[re.Pattern]) -> list[tuple[int, int]]:
    positions = {0, len(text)}
    for pat in patterns:
        for m in pat.finditer(text):
            p = m.start()
            if 0 < p < len(text):
                positions.add(p)
    ordered = sorted(positions)
    return [(a, b) for a, b in zip(ordered, ordered[1:]) if b > a]


def _build_units(text: str, category: str, density: float) -> list[_Unit]:
    patterns = _PATTERNS.get(category, _PATTERNS[CATEGORY_TEXT])
    units: list[_Unit] = []
    for start, end in _units_from_patterns(text, patterns):
        seg = text[start:end]
        if not seg:
            continue
        units.append(_Unit(start, end, seg, max(1, round(len(seg) / density))))
    return units


# ----------------------------------------------------------------------- pack

def _pack_units(units: list[_Unit], target_tokens: int, density: float) -> list[_RawChunk]:
    chunks: list[_RawChunk] = []
    current: list[_Unit] = []
    cur_est = 0

    def flush() -> None:
        nonlocal current, cur_est
        if current:
            chunks.append(
                _RawChunk(
                    "".join(u.text for u in current),
                    current[0].start,
                    current[-1].end,
                )
            )
            current = []
            cur_est = 0

    for unit in units:
        if current and cur_est + unit.est_tokens > target_tokens:
            flush()
        if unit.est_tokens > target_tokens:
            # единица больше чанка — жёсткий token-split (последний рубеж)
            flush()
            chunks.extend(_hard_split(unit.text, unit.start, target_tokens, density))
            continue
        current.append(unit)
        cur_est += unit.est_tokens
    flush()
    return chunks


def _hard_split(text: str, offset: int, max_tokens: int, density: float) -> list[_RawChunk]:
    """Жёсткое разбиение: сначала по строкам, затем по символам (ТЗ п.8.3.6).

    Возвращает _RawChunk с корректными абсолютными смещениями в документе.
    """
    chars_per_piece = max(1, int(max_tokens * density))
    spans: list[tuple[int, int]] = []  # (start, end) в координатах `text`
    pos = 0
    buf_start = 0
    buf_chars = 0

    for line in text.splitlines(keepends=True):
        line_len = len(line)
        if line_len > chars_per_piece:
            # одна строка больше лимита — режем по символам с выравниванием по пробелу
            if buf_chars > 0:
                spans.append((buf_start, pos))
                buf_start = pos
                buf_chars = 0
            sub = 0
            while sub < line_len:
                end_sub = min(sub + chars_per_piece, line_len)
                if end_sub < line_len:
                    cut = line.rfind(" ", sub, end_sub)
                    if cut > sub:
                        end_sub = cut
                spans.append((pos + sub, pos + end_sub))
                sub = end_sub
            pos += line_len
            # буфер пуст: следующее накопление начинается с конца длинной
            # строки, иначе финальный span начинался бы со старого buf_start
            # и дублировал бы уже нарезанный sub-сплитами диапазон
            buf_start = pos
            continue

        if buf_chars > 0 and buf_chars + line_len > chars_per_piece:
            spans.append((buf_start, pos))
            buf_start = pos
            buf_chars = 0
        buf_chars += line_len
        pos += line_len

    if buf_chars > 0:
        spans.append((buf_start, pos))

    return [
        _RawChunk(text[s:e], offset + s, offset + e) for s, e in spans if e > s
    ]


# -------------------------------------------------------------------- overlap

def _apply_overlap(
    raw_chunks: list[_RawChunk],
    overlap_tokens: int,
    density: float,
    counter,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, rc in enumerate(raw_chunks):
        text = rc.text
        if i > 0 and overlap_tokens > 0:
            tail = _tail_by_tokens(chunks[i - 1].text, overlap_tokens, density, counter)
            text = tail + text
        tokens = counter.count(text).tokens
        chunks.append(Chunk(i, text, tokens, rc.start_char, rc.end_char))
    return chunks


def _tail_by_tokens(text: str, max_tokens: int, density: float, counter) -> str:
    """Суффикс `text` примерно на max_tokens токенов, выровненный по строке."""
    if max_tokens <= 0 or not text:
        return ""
    approx_chars = max(1, int(max_tokens * density))
    start = max(0, len(text) - approx_chars)
    nl = text.find("\n", start)
    if nl != -1 and nl < len(text) - 1:
        start = nl + 1
    else:
        prev = text.rfind("\n", 0, start)
        start = prev + 1 if prev != -1 else 0
    tail = text[start:]
    if counter.count(tail).tokens > max_tokens:
        tail = _trim_front(tail, max_tokens, counter)
    return tail


def _trim_front(text: str, max_tokens: int, counter) -> str:
    while text and counter.count(text).tokens > max_tokens:
        nl = text.find("\n")
        if nl == -1:
            text = text[max(1, int(len(text) * 0.1)):]
        else:
            text = text[nl + 1:]
    return text
