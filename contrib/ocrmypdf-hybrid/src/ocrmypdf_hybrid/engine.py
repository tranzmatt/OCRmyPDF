"""The hybrid engine: one engine finds the lines, others read them again.

1. Detect: RapidOCR (built in), or an engine served from its own
   environment that returns line positions (YomiToku, NDLOCR-Lite). The
   page tree is built by OCRmyPDF's RapidOCR layout code either way, so
   lines are fitted to the ink and grouped into paragraphs the same way.
2. Drop furigana (Japanese), optionally.
3. Cross-check: other engines' readings of each line, from their own line
   positions or from their page text.
4. Read again the lines that were scored low or that the engines disagree
   on, with the --hybrid-backend recognizer, and keep the readings that pass
   accept.judge.

OCRmyPDF itself is not modified: this subclasses the built-in
RapidOcrEngine, whose orientation and deskew detection are inherited.
"""

from __future__ import annotations

import logging
from difflib import SequenceMatcher
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

# Import the module, not names from it: pluggy registers every hook
# implementation it finds in a plugin module's namespace, and importing
# RapidOCR's hook functions here would register them twice.
from ocrmypdf.builtin_plugins import rapidocr_ocr
from ocrmypdf.hocrtransform import OcrClass, OcrElement
from ocrmypdf.models.ocr_element import BoundingBox
from ocrmypdf.rapidocr import load_page_image, ocr_tree_to_text

from ocrmypdf_hybrid import readings as rd
from ocrmypdf_hybrid.accept import Policy, judge
from ocrmypdf_hybrid.crops import crop_line, fold_vertical
from ocrmypdf_hybrid.engines import EngineError, call, get_engine, health, page_request
from ocrmypdf_hybrid.plugin import settings
from ocrmypdf_hybrid.recognizers import LineCrop, LineRecognizer, Reading, recognizer_for
from ocrmypdf_hybrid.vertical import order_vertical_page, vertical_text

if TYPE_CHECKING:
    from ocrmypdf._options import OcrOptions

    from ocrmypdf_hybrid.plugin import HybridOptions

log = logging.getLogger(__name__)

Point = tuple[float, float]
RAPIDOCR = 'rapidocr'


# --------------------------------------------------------------------------
# The page tree


def iter_lines(element: OcrElement) -> Iterator[OcrElement]:
    """Every text line under element, in reading order."""
    for child in element.children:
        if child.ocr_class in OcrClass.LINE_TYPES:
            yield child
        else:
            yield from iter_lines(child)


def is_vertical(line: OcrElement) -> bool:
    # RapidOCR's layout marks lines that read downward with textangle 270
    return line.textangle == 270


def line_quad(line: OcrElement) -> list[Point] | None:
    if line.poly and len(line.poly) == 4:
        return [(float(x), float(y)) for x, y in line.poly]
    if line.bbox is None:
        return None
    b = line.bbox
    return [(b.left, b.top), (b.right, b.top), (b.right, b.bottom), (b.left, b.bottom)]


def line_box(line: OcrElement) -> rd.Box:
    quad = line_quad(line)
    assert quad is not None
    return rd.Box.from_quad(quad, line.text, is_vertical(line))


def _hull(quad: Sequence[Point], width: float, height: float) -> BoundingBox:
    xs = [min(max(p[0], 0.0), width) for p in quad]
    ys = [min(max(p[1], 0.0), height) for p in quad]
    return BoundingBox(left=min(xs), top=min(ys), right=max(xs), bottom=max(ys))


def set_line_text(
    line: OcrElement, text: str, score: float | None, width: float, height: float
) -> None:
    """Replace a line's text, spreading new word boxes along the line."""
    # Private to OCRmyPDF's RapidOCR package: pin the OCRmyPDF version, or
    # copy the function here if it moves.
    from ocrmypdf.rapidocr.words import _words_from_text

    quad = line_quad(line)
    assert quad is not None
    words = _words_from_text(text, score or 0.0, quad, line.textangle)
    line.text = text
    line.confidence = score
    line.children = [
        OcrElement(
            ocr_class=OcrClass.WORD,
            bbox=_hull(w.quad, width, height),
            poly=w.quad,
            text=w.text,
            confidence=score,
            language=line.language,
        )
        for w in words
        if w.text.strip()
    ]


def remove_lines(page: OcrElement, doomed: set[int]) -> None:
    """Remove lines (by id) from the tree, and blocks left empty."""

    def prune(element: OcrElement) -> bool:
        kept = []
        for child in element.children:
            if child.ocr_class in OcrClass.LINE_TYPES:
                if id(child) not in doomed:
                    kept.append(child)
            elif child.ocr_class == OcrClass.WORD or prune(child):
                kept.append(child)
        element.children = kept
        return bool(kept)

    prune(page)


def tree_from_lines(
    lines: Sequence[dict[str, Any]], page: Any, language: str | None, page_number: int
) -> OcrElement:
    """Build the page tree from another engine's lines, with RapidOCR's
    layout: lines fitted to the ink, grouped into paragraphs and rows."""
    import numpy as np

    # Private to OCRmyPDF's RapidOCR package, as _words_from_text
    from ocrmypdf.rapidocr.layout import rapidocr_to_ocr_tree

    image = page.image
    kept = [ln for ln in lines if ln['text'].strip()]
    # Axis-aligned quads: engines differ in the corner order they report
    quads = []
    for ln in kept:
        b = rd.Box.from_quad(ln['quad'], ln['text'], ln['vertical'])
        quads.append([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]])
    return rapidocr_to_ocr_tree(
        quads or None,
        [ln['text'] for ln in kept],
        [float(ln['score']) for ln in kept],
        None,
        width=image.width,
        height=image.height,
        dpi=page.dpi,
        language=language,
        page_number=page_number,
        image=np.asarray(image.convert('L')),
    )


# --------------------------------------------------------------------------
# Readings and rereading


def cross_readings(
    lines: Sequence[OcrElement], input_file: Path, engines: Sequence[str], h: HybridOptions
) -> list[dict[str, str]]:
    """Each line's reading by each cross-check engine that has one."""
    out: list[dict[str, str]] = [{} for _ in lines]
    boxes = [line_box(line) for line in lines]
    for name in engines:
        engine = get_engine(name, h.engines)
        ops = (health(engine) or {}).get('ops', [])
        if 'page' in ops:
            found = call(engine, 'page', page_request(engine, input_file), h.timeout)
            others = [rd.Box.from_quad(f['quad'], f['text'], f['vertical']) for f in found]
            for i, box in enumerate(boxes):
                reading = rd.reading_in_place(box, others)
                if reading:
                    out[i][name] = reading
        elif 'page_text' in ops:
            text = call(engine, 'page_text', page_request(engine, input_file), h.timeout)
            for i, line in enumerate(lines):
                reading = rd.reading_in_text(line.text, text)
                if reading:
                    out[i][name] = reading
        else:
            log.warning(f"{name} gives no page readings to cross-check with")
    return out


def adopt_page_text(page, input_file, h, size, norm=None, language=None, *,
                    min_similarity=0.5) -> int:
    """Put h.text_from's reading of the whole page on the page's lines.

    The page text is cut into the lines by aligning it with their own
    readings in reading order (readings.split_by_alignment). A line whose
    share is too unlike its own reading, or empty, keeps its own. Returns
    the number of lines changed. If the engine fails on this page (a model
    that runs on past the timeout), the page keeps its own readings: one
    page is not worth the rest of the document.
    """
    engine = get_engine(h.text_from, h.engines)
    try:
        text = call(engine, 'page_text', page_request(engine, input_file), h.timeout)
    except EngineError as e:
        log.warning(f"{e}; this page keeps {h.detector}'s text")
        return 0
    if _ruby_wanted(h, language):
        lines = [line for line in iter_lines(page) if line_quad(line) is not None]
        ruby = rd.furigana_not_in([line_box(line) for line in lines], text)
        if ruby:
            log.info(f"Dropped {len(ruby)} furigana lines {h.text_from} doesn't read: "
                     f"{[lines[i].text for i in sorted(ruby)]}")
            remove_lines(page, {id(lines[i]) for i in ruby})
    order_vertical_page(page, list(iter_lines(page)))
    lines = [line for line in iter_lines(page) if line_quad(line) is not None]
    spaces = language not in _NO_SPACES
    changed = 0
    for line, share in zip(lines, rd.split_by_alignment(
            [ln.text for ln in lines], text, drop_ruby=_ruby_wanted(h, language),
            spaces=spaces)):
        if norm is not None and share:
            share = norm(share)
        # A word broken across lines: the page model often joins it, and its
        # hyphen then lines up with nothing
        if spaces and share and line.text.rstrip().endswith('-') and share[-1].isalpha():
            share += '-'
        mine = ' '.join(line.text.split()) if spaces else ''.join(line.text.split())
        if not share or share == mine:
            continue
        if SequenceMatcher(None, mine, share, autojunk=False).ratio() < min_similarity:
            log.debug(f"Kept {line.text!r}, unlike {h.text_from}'s {share!r}")
            continue
        log.debug(f"{line.text!r} -> {share!r} ({h.text_from})")
        set_line_text(line, share, line.confidence, *size)
        changed += 1
    log.info(f"{changed} of {len(lines)} lines take {h.text_from}'s text")
    return changed


def needs_reread(
    line: OcrElement, others: dict[str, str], *, reread_all: bool, reread_below: float
) -> bool:
    """Read a line again if asked to, if another engine reads its letters
    differently, or if it scored low and no other engine confirms it (two
    unrelated engines rarely make the same mistake)."""
    if reread_all:
        return True
    mine = rd.letters(line.text)
    theirs = [rd.letters(t) for t in others.values()]
    if any(t != mine for t in theirs):
        return True
    return (line.confidence or 0.0) < reread_below and mine not in theirs


def reread_lines(
    page: OcrElement,
    image: Image.Image,
    recognizer: LineRecognizer,
    *,
    language: str | None,
    reread_all: bool,
    reread_below: float,
    policy: Policy,
    others: Sequence[dict[str, str]] | None = None,
    detector: str = RAPIDOCR,
    fold: bool = True,
    normalize: Callable[[str], str] | None = None,
) -> int:
    """Read lines again, and keep the readings that pass policy.

    others holds the cross-check engines' readings for each line of
    iter_lines(page), if there are any. Returns how many lines changed.
    """
    all_lines = [line for line in iter_lines(page) if line_quad(line) is not None]
    if others is None:
        others = [{} for _ in all_lines]
    chosen = [
        (line, alt)
        for line, alt in zip(all_lines, others, strict=True)
        if needs_reread(line, alt, reread_all=reread_all, reread_below=reread_below)
    ]
    if not chosen:
        return 0
    rgb = image.convert('RGB')
    crops = []
    for line, alt in chosen:
        vertical = is_vertical(line)
        crop = crop_line(rgb, line_quad(line), vertical)  # type: ignore[arg-type]
        folded = fold_vertical(crop) if vertical and fold else None
        crops.append(LineCrop(
            folded or crop,
            vertical,
            line.text,
            line.confidence or 0.0,
            folded=folded is not None,
            aspect=max(crop.size) / max(min(crop.size), 1),
            readings={detector: line.text, **alt},
        ))
    results = recognizer.recognize(crops, language)
    if normalize is not None:
        results = [Reading(normalize(r.text), r.score) if r else None for r in results]
    changed = 0
    for (line, _), crop, reading in zip(chosen, crops, results, strict=True):
        text = judge(crop, reading, policy, language)
        if text is not None:
            set_line_text(line, text, reading.score if reading else None, *image.size)
            changed += 1
    log.debug(f"Read {len(chosen)} lines again, changed {changed}")
    return changed


def _drop_ruby(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    boxes = [rd.Box.from_quad(ln['quad'], ln['text'], ln['vertical']) for ln in lines]
    ruby = rd.furigana(boxes)
    if ruby:
        log.debug(f"Dropped {len(ruby)} furigana lines")
    return [ln for i, ln in enumerate(lines) if i not in ruby]


def _drop_ruby_from_tree(page: OcrElement) -> None:
    lines = list(iter_lines(page))
    ruby = rd.furigana([line_box(line) for line in lines])
    remove_lines(page, {id(lines[i]) for i in ruby})


#: Languages written without spaces between words
_NO_SPACES = ('jpn', 'jpn_vert', 'chi_sim', 'chi_tra', 'tha')


def _ruby_wanted(h: HybridOptions, language: str | None) -> bool:
    return h.ruby == 'drop' or (h.ruby == 'auto' and language == 'jpn')


class HybridOcrEngine(rapidocr_ocr.RapidOcrEngine):
    """A detecting engine, cross-checks, and a recognizer for doubtful lines."""

    def __str__(self) -> str:
        return f"Hybrid (RapidOCR {self.version()} + other engines)"

    @staticmethod
    def creator_tag(options: OcrOptions) -> str:
        h = settings(options)
        parts = [h.text_from or h.detector]
        if h.backend != 'none':
            parts.append(h.model if h.backend == 'ollama' else h.backend)
        return f"OCRmyPDF fpdf2 + {' + '.join(parts)}"

    @classmethod
    def generate_ocr(
        cls, input_file: Path, options: OcrOptions, page_number: int = 0
    ) -> tuple[OcrElement, str]:
        h = settings(options)
        language = options.languages[0] if options.languages else None
        page_image = load_page_image(input_file)
        norm = (rd.normalize_japanese
                if h.normalize == 'auto' and language == 'jpn' else None)

        if h.detector == RAPIDOCR:
            page, _ = super().generate_ocr(input_file, options, page_number)
            if _ruby_wanted(h, language):
                _drop_ruby_from_tree(page)
            if norm is not None:
                for line in iter_lines(page):
                    if (text := norm(line.text)) != line.text and line_quad(line):
                        set_line_text(line, text, line.confidence, *page_image.image.size)
        else:
            detector = get_engine(h.detector, h.engines)
            found = call(detector, 'page', page_request(detector, input_file), h.timeout)
            if norm is not None:
                found = [{**ln, 'text': norm(ln['text'])} for ln in found]
            if _ruby_wanted(h, language):
                found = _drop_ruby(found)
            page = tree_from_lines(found, page_image, language, page_number)

        if h.text_from:
            adopt_page_text(page, input_file, h, page_image.image.size, norm, language)

        recognizer = recognizer_for(h)
        if recognizer is not None:
            lines = [line for line in iter_lines(page) if line_quad(line) is not None]
            others = cross_readings(lines, input_file, h.crosscheck_engines, h)
            if norm is not None:
                others = [{k: norm(v) for k, v in alt.items()} for alt in others]
            reread_lines(
                page,
                page_image.image,
                recognizer,
                language=language,
                reread_all=h.reread == 'all',
                reread_below=h.reread_below,
                policy=Policy(min_similarity=h.min_similarity, trust_below=h.trust_below,
                              confirm_above=h.confirm_above),
                others=others,
                detector=h.detector,
                fold=h.fold == 'auto' and getattr(recognizer, 'fold', True),
                normalize=norm,
            )
        if order_vertical_page(page, list(iter_lines(page))):
            return page, vertical_text(page)
        return page, ocr_tree_to_text(page)
