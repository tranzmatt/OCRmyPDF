"""Reading order for pages set in vertical text (Japanese tategaki).

OCRmyPDF's RapidOCR layout groups lines into rows and paragraphs read left
to right, top to bottom, which suits horizontal text. On a vertical page it
puts the columns in the wrong order, and several to a line. This rebuilds
the page's paragraphs: columns right to left; a paragraph starts at a
column that is indented or opens with a bracket or dash (the rule of
tategaki-ocr); running heads first and page numbers last. The PDF text layer
follows the tree's order, so copying and searching across columns then work.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from ocrmypdf.hocrtransform import OcrClass, OcrElement
from ocrmypdf.models.ocr_element import BoundingBox

from ocrmypdf_hybrid import readings as rd

#: Characters a column opens with that start a paragraph without an indent
OPENERS = "「『〈《（(【〔―─‐ー"
_NO_SPACE = ('jpn', 'chi_sim', 'chi_tra', 'jpn_vert', 'chi_sim_vert', 'chi_tra_vert')


def _box(line: OcrElement) -> rd.Box:
    b = line.bbox
    assert b is not None
    return rd.Box(b.left, b.top, b.right, b.bottom, line.text, line.textangle == 270)


def is_vertical_page(lines: Sequence[OcrElement]) -> bool:
    vertical = sum(len(ln.text) for ln in lines if ln.textangle == 270)
    horizontal = sum(len(ln.text) for ln in lines if ln.textangle != 270)
    return vertical > horizontal


def _paragraph(lines: list[OcrElement], language: str | None) -> OcrElement:
    boxes = [ln.bbox for ln in lines if ln.bbox is not None]
    return OcrElement(
        ocr_class=OcrClass.PARAGRAPH,
        bbox=BoundingBox(
            left=min(b.left for b in boxes), top=min(b.top for b in boxes),
            right=max(b.right for b in boxes), bottom=max(b.bottom for b in boxes),
        ),
        language=language,
        children=lines,
    )


def order_vertical_page(page: OcrElement, lines: list[OcrElement]) -> bool:
    """Rebuild a vertical page's paragraphs in reading order.

    lines are the page's text lines. Returns False, and leaves the page
    alone, if most of its text is horizontal.
    """
    if not lines or not is_vertical_page(lines):
        return False
    language = page.language
    columns = [ln for ln in lines if ln.textangle == 270 and ln.bbox is not None]
    others = [ln for ln in lines if ln not in columns and ln.bbox is not None]
    boxes = {id(ln): _box(ln) for ln in lines if ln.bbox is not None}

    long_cols = [boxes[id(c)] for c in columns if len(c.text) >= 8]
    char = statistics.median(b.thickness for b in (long_cols or [boxes[id(c)] for c in columns]))
    # The text frame: where unindented columns start and end
    top = min((b.y0 for b in long_cols), default=min(boxes[id(c)].y0 for c in columns))
    body_top = top - 0.5 * char
    body_bottom = max(boxes[id(c)].y1 for c in columns) + 0.5 * char

    # Columns right to left; fragments of one column top to bottom
    columns.sort(key=lambda c: (-(boxes[id(c)].x0 + boxes[id(c)].x1) / 2, boxes[id(c)].y0))
    ordered: list[list[OcrElement]] = []
    for col in columns:
        b = boxes[id(col)]
        last = ordered[-1][-1] if ordered else None
        if last is not None:
            lb = boxes[id(last)]
            same_column = (min(b.x1, lb.x1) - max(b.x0, lb.x0)
                           > 0.5 * min(b.x1 - b.x0, lb.x1 - lb.x0)) and b.y0 >= lb.y1 - 0.5 * char
            if same_column:
                ordered[-1].append(col)
                continue
        ordered.append([col])

    paragraphs: list[list[OcrElement]] = []
    for column in ordered:
        head = boxes[id(column[0])]
        text = column[0].text.lstrip()
        starts = head.y0 > top + 0.5 * char or (text[:1] in OPENERS)
        if starts or not paragraphs:
            paragraphs.append(list(column))
        else:
            paragraphs[-1].extend(column)

    heads = [ln for ln in others if boxes[id(ln)].y1 <= body_top]
    feet = [ln for ln in others if boxes[id(ln)].y0 >= body_bottom]
    # Horizontal text among the columns (a number set across, a caption)
    # goes before the first column to its left
    inside = [ln for ln in others if ln not in heads and ln not in feet]
    for ln in sorted(inside, key=lambda ln: -boxes[id(ln)].x1):
        xc = (boxes[id(ln)].x0 + boxes[id(ln)].x1) / 2
        at = next((i for i, p in enumerate(paragraphs)
                   if (boxes[id(p[0])].x0 + boxes[id(p[0])].x1) / 2 < xc), len(paragraphs))
        paragraphs.insert(at, [ln])

    heads.sort(key=lambda ln: (boxes[id(ln)].y0, boxes[id(ln)].x0))
    feet.sort(key=lambda ln: (boxes[id(ln)].y0, boxes[id(ln)].x0))
    page.children = (
        [_paragraph([ln], language) for ln in heads]
        + [_paragraph(p, language) for p in paragraphs]
        + [_paragraph([ln], language) for ln in feet]
    )
    return True


def vertical_text(page: OcrElement) -> str:
    """Plain text of a vertical page: a paragraph per line, its columns
    joined without spaces."""
    joiner = '' if page.language in _NO_SPACE else ' '
    paragraphs = [
        joiner.join((ln.text or ln.get_text_recursive()).strip() for ln in p.children)
        for p in page.children
    ]
    return '\n'.join(p for p in paragraphs if p) + '\n'
