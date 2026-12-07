"""Comparing engines' readings of a line, and spotting furigana.

The rules follow tategaki-ocr (layout.py): engines are compared on letters
only, since punctuation is where OCR engines disagree most and matter least;
furigana is thin, short, all-kana text beside a column.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from difflib import SequenceMatcher
from collections.abc import Sequence
from dataclasses import dataclass

KANA_RE = re.compile(r"[ぁ-ゖァ-ヺー・]+")
# Old kanji forms that some engines (NDLOCR) prefer, mapped to the new
_KANJI_VARIANTS = str.maketrans("戰奧斷乘樣雜顏嚙剝擧圓國體點黑來萬與兩",
                                "戦奥断乗様雑顔噛剥挙円国体点黒来万与両")


def letters(text: str) -> str:
    """A reading's letters: kana, kanji, Latin and digits, and ー."""
    t = unicodedata.normalize('NFKC', text).translate(_KANJI_VARIANTS).lower()
    return ''.join(ch for ch in t if ch.isalnum() or ch == 'ー')


def closest_substring(pattern: str, text: str) -> str:
    """The stretch of text that matches pattern with the fewest edits."""
    if not pattern or pattern in text:
        return pattern
    prev = [0] * (len(text) + 1)
    start = list(range(len(text) + 1))
    for i, c in enumerate(pattern, 1):
        cur, cst = [i], [0]
        for j, d in enumerate(text, 1):
            best, s = prev[j - 1] + (c != d), start[j - 1]
            if prev[j] + 1 < best:
                best, s = prev[j] + 1, start[j]
            if cur[j - 1] + 1 < best:
                best, s = cur[j - 1] + 1, cst[j - 1]
            cur.append(best)
            cst.append(s)
        prev, start = cur, cst
    # Among equally close stretches, the one nearest the pattern's length: a
    # misread last character costs one edit, and so does leaving it out
    j = min(range(len(text) + 1),
            key=lambda k: (prev[k], abs(k - start[k] - len(pattern))))
    return text[start[j]:j]


@dataclass(frozen=True, slots=True)
class Box:
    """A line's text and axis-aligned box, from any engine."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    vertical: bool

    @property
    def thickness(self) -> float:
        return min(self.x1 - self.x0, self.y1 - self.y0)

    @classmethod
    def from_quad(cls, quad: Sequence[Sequence[float]], text: str, vertical: bool) -> Box:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        return cls(min(xs), min(ys), max(xs), max(ys), text, vertical)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def reading_in_place(line: Box, others: Sequence[Box]) -> str | None:
    """Another engine's reading of the same line: its lines that share the
    line's column (or row), joined in reading order; None if it has none."""
    if line.vertical:
        hits = [o for o in others
                if _overlap(line.x0, line.x1, o.x0, o.x1) > 0.5 * min(line.x1 - line.x0, o.x1 - o.x0)
                and _overlap(line.y0, line.y1, o.y0, o.y1) > 0]
        hits.sort(key=lambda o: o.y0)
    else:
        hits = [o for o in others
                if _overlap(line.y0, line.y1, o.y0, o.y1) > 0.5 * min(line.y1 - line.y0, o.y1 - o.y0)
                and _overlap(line.x0, line.x1, o.x0, o.x1) > 0]
        hits.sort(key=lambda o: o.x0)
    return ''.join(o.text for o in hits) if hits else None


def reading_in_text(line_text: str, page_text: str) -> str | None:
    """The stretch of a page's text that reads most like the line."""
    target = ''.join(line_text.split())
    if not target or not page_text.strip():
        return None
    return closest_substring(target, ''.join(page_text.split()))


OPENERS = set("「『〈《（(【〔“‘•·▪■◆")  # quotes, brackets, bullets


def furigana_not_in(boxes: Sequence[Box], page_text: str) -> set[int]:
    """Indices of boxes that are furigana, judged by an engine that leaves
    furigana out of its page text (Sarashina): short kana runs, thinner than
    the body text, that the page text doesn't contain. Unlike furigana(),
    this catches furigana a detector boxed as a horizontal line."""
    body = [b.thickness for b in boxes if b.vertical and len(b.text) >= 8]
    if len(body) < 3:
        return set()
    c = statistics.median(body)
    page = letters(page_text)
    out = set()
    for i, b in enumerate(boxes):
        bare = ''.join(b.text.split())
        if (bare and KANA_RE.fullmatch(bare) and b.thickness < 0.65 * c
                and letters(bare) not in page):
            out.add(i)
    return out


def split_by_alignment(
    line_texts: Sequence[str], page_text: str, *, drop_ruby: bool = False,
    spaces: bool = False,
) -> list[str]:
    """Cut a page's text (one engine's reading, without positions) into the
    given lines (another's, in reading order).

    The two are aligned in one pass, and each character of the page text
    goes to the line it lines up with. Characters only the page text has,
    such as punctuation the line engine missed, go to the line before them,
    or the line after if they open a quotation. With drop_ruby, a run of
    two or more kana that falls between two lines is left out: furigana the
    page engine read and the line engine didn't.

    Whitespace is ignored when aligning. With spaces (for languages written
    with them), a word break in the page text is kept as one space inside
    the line it falls in; a break at a line's start or end is dropped.
    """
    owner: list[int] = []
    for i, t in enumerate(line_texts):
        owner += [i] * len(''.join(t.split()))
    joined = ''.join(''.join(t.split()) for t in line_texts)
    words = page_text.split()
    page = ''.join(words)
    # Characters of page that follow a word break
    spaced: set[int] = set()
    at = 0
    for w in words:
        spaced.add(at)
        at += len(w)
    out = [''] * len(line_texts)

    def put(line: int, j: int, ch: str) -> None:
        if spaces and j in spaced and out[line] and not out[line].endswith(' '):
            out[line] += ' '
        out[line] += ch

    if not owner or not page:
        return out
    pending: list[tuple[int, str]] = []  # openers waiting for the next line
    ops = SequenceMatcher(None, joined, page, autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'delete':
            continue
        if tag in ('equal', 'replace') and i2 > i1:
            for k, ch in enumerate(page[j1:j2]):
                line = owner[i1 + min(k * (i2 - i1) // (j2 - j1), i2 - i1 - 1)]
                if pending:
                    for pj, pch in pending:
                        put(line, pj, pch)
                    pending.clear()
                put(line, j1 + k, ch)
            continue
        # insert: text only the page has, between joined[i1-1] and joined[i1]
        before = owner[i1 - 1] if i1 > 0 else None
        between = i1 == 0 or i1 == len(owner) or owner[i1 - 1] != owner[i1]
        run = page[j1:j2]
        if drop_ruby and between and len(run) >= 2 and KANA_RE.fullmatch(run):
            continue
        # Between two lines, a run that starts a word and runs into the next
        # line's first word starts that line: a drop cap the line engine
        # missed (L + ATER), or a bullet
        leads = (spaces and between and j1 in spaced and j2 < len(page)
                 and j2 not in spaced)
        for k, ch in enumerate(run):
            if leads or ch in OPENERS or before is None:
                pending.append((j1 + k, ch))
            else:
                put(before, j1 + k, ch)
    for pj, pch in pending:
        put(owner[-1], pj, pch)
    return [t.strip() for t in out]


def furigana(boxes: Sequence[Box]) -> set[int]:
    """Indices of boxes that are furigana beside vertical columns.

    Measured against the page's body text: the median thickness of its
    vertical lines of eight or more characters.
    """
    body = [b.thickness for b in boxes if b.vertical and len(b.text) >= 8]
    if len(body) < 3:
        return set()
    c = statistics.median(body)
    ruby = set()
    for i, b in enumerate(boxes):
        bare = ''.join(b.text.split())
        # Furigana is set at about half the body size. A kana heading
        # (プロローグ) is narrower than body text too, but not by as much.
        # Furigana over one or two kanji can come out as a short horizontal
        # box; a longer horizontal line is a running head or a caption.
        if (bare and KANA_RE.fullmatch(bare) and b.thickness < 0.65 * c
                and (b.vertical or len(bare) <= 2)):
            ruby.add(i)
    return ruby


# Japanese script plus the full-width and general punctuation used with it
# (… U+2026 and ― U+2015 live in General Punctuation, not the CJK blocks)
CJK = r"‐-⁯　-ヿ㐀-鿿＀-￯"
_CJK_SPACE_RE = re.compile(rf"(?<=[{CJK}]) +(?=[{CJK}])")
_SPACE_PUNCT_RE = re.compile(rf"(?<=[{CJK}]) +(?=[!?])")
_BANG_SPACE_RE = re.compile(rf"(?<=[！？])　+(?=[{CJK}])")
# Vertical type prints the two-em dash as a vertical bar; engines write it
# as |, ｜ or │
_BAR_DASH_RE = re.compile(rf"(?<=[{CJK}])[|｜│]+(?=[{CJK}])")
# ...or as ー, which can't follow a kanji
_KANJI_DASH_RE = re.compile(r"(?<=[㐀-鿿々])ー+")
# After katakana ー is a long vowel (ナミカー), but not before っ or a digit
_KATA_DASH_RE = re.compile(r"(?<=[ァ-ヺ])ー(?=[っッ0-9０-９])")
# ...or as a hyphen or dash of another width (-, ‐, −, –, —)
_ANY_DASH_RE = re.compile(rf"(?<=[{CJK}])[-‐−–—―]+|[-‐−–—―]+(?=[{CJK}])")
_ASCII_PUNCT_RE = re.compile(rf"(?<=[{CJK}])[!?<>():]+|[!?<>():]+(?=[{CJK}])")
_TO_FULLWIDTH = str.maketrans("!?<>():", "！？〈〉（）：")


def normalize_japanese(text: str) -> str:
    """Put Japanese OCR output in the conventions of the printed page.

    From tategaki-ocr's normalize(), which was tuned on YomiToku. ASCII is
    changed only where it touches Japanese text, so Latin runs such as
    "MRX-009" and URLs are left alone.
    """
    text = text.strip().replace("·", "・")
    text = _BAR_DASH_RE.sub("――", text)
    text = _KANJI_DASH_RE.sub("――", text)
    text = _KATA_DASH_RE.sub("――", text)
    text = _ANY_DASH_RE.sub("――", text)
    text = _SPACE_PUNCT_RE.sub("", text)
    text = _ASCII_PUNCT_RE.sub(lambda m: m.group(0).translate(_TO_FULLWIDTH), text)
    text = _BANG_SPACE_RE.sub("", text)
    return _CJK_SPACE_RE.sub("", text)
