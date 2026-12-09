"""OCRmyPDF plugin hooks for the hybrid engine.

Installed as a package, this module is found through the ``ocrmypdf`` entry
point; otherwise load it with ``--plugin ocrmypdf_hybrid.plugin``.
"""

from __future__ import annotations

import importlib.util
from argparse import ArgumentParser
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from ocrmypdf import hookimpl
from ocrmypdf.exceptions import BadArgsError, MissingDependencyError
from ocrmypdf.rapidocr import rec_model_for_languages

ENGINE = 'hybrid'

#: Engines offered directly as --ocr-engine NAME: each is the hybrid engine
#: with these settings, unless the matching --hybrid-* option is given
DIRECT: dict[str, dict] = {
    # Lines, positions and text from one engine
    'yomitoku': {'detector': 'yomitoku', 'backend': 'none'},
    'ndlocr': {'detector': 'ndlocr', 'backend': 'none'},
    'ndlocr-lite': {'detector': 'ndlocr-lite', 'backend': 'none'},
    # Sarashina reads whole pages without positions: NDLOCR-Lite (on the
    # CPU, leaving the GPU to Sarashina) places the lines, and each takes
    # its text from Sarashina's page. RapidOCR's lines were too rough for
    # this: furigana boxed with body text, and misread enough to misalign.
    'sarashina': {'detector': 'ndlocr-lite', 'backend': 'none', 'text_from': 'sarashina'},
    # OvisOCR3 reads whole pages too (best of the models tried on a poor
    # English scan): RapidOCR places the lines, each takes its text from
    # OvisOCR3's page, with the spaces between words
    'ovisocr': {'detector': 'rapidocr', 'backend': 'none', 'text_from': 'ovisocr'},
    # OCRia-1 (4B, llama.cpp) the same way
    'ocria': {'detector': 'rapidocr', 'backend': 'none', 'text_from': 'ocria'},
}


class HybridOptions(BaseModel):
    """Options of the hybrid engine, as options.hybrid.<field>."""

    detector: str = 'rapidocr'
    backend: str = 'ollama'
    crosscheck: str | None = None
    engines: str | None = None
    url: str = 'http://localhost:11434'
    model: str = 'deepseek-ocr:latest'
    prompt: str | None = None
    reread: Literal['low', 'all'] = 'low'
    reread_below: Annotated[float, Field(ge=0, le=1)] = 0.9
    min_similarity: Annotated[float, Field(ge=0, le=1)] = 0.5
    trust_below: Annotated[float, Field(ge=0, le=1)] = 0.5
    confirm_above: Annotated[float, Field(ge=0, le=1.01)] = 0.9
    ruby: Literal['auto', 'keep', 'drop'] = 'auto'
    fold: Literal['auto', 'never'] = 'auto'
    normalize: Literal['auto', 'never'] = 'auto'
    timeout: Annotated[float, Field(gt=0)] = 600.0
    start_timeout: Annotated[float, Field(gt=0)] = 600.0
    keep_servers: bool = False
    concurrency: Annotated[int, Field(ge=1)] = 2
    text_from: str | None = None

    @property
    def crosscheck_engines(self) -> list[str]:
        return [n.strip() for n in (self.crosscheck or '').split(',') if n.strip()]


def _selected(options) -> bool:
    return getattr(options, 'ocr_engine', 'auto') in (ENGINE, *DIRECT)


def settings(options) -> HybridOptions:
    """The hybrid options in effect: --ocr-engine NAME's settings for any
    the command line left unset."""
    h = options.hybrid
    preset = DIRECT.get(getattr(options, 'ocr_engine', None), {})
    update = {k: v for k, v in preset.items() if k not in h.model_fields_set}
    return h.model_copy(update=update) if update else h


def _offer_engine(parser: ArgumentParser) -> None:
    """Add 'hybrid' to --ocr-engine's choices.

    OCRmyPDF lists the engines it ships with; there is no hook for a plugin
    to add one, so the parser's own list is extended.
    """
    for action in parser._actions:
        if action.dest == 'ocr_engine' and action.choices is not None:
            new = [n for n in (ENGINE, *DIRECT) if n not in action.choices]
            action.choices = [*action.choices, *new]
            return


@hookimpl
def register_options():
    return {'hybrid': HybridOptions}


@hookimpl
def add_options(parser):
    _offer_engine(parser)
    g = parser.add_argument_group(
        "Hybrid OCR",
        "--ocr-engine hybrid: one engine finds the lines, others read them again. "
        "Engines other than RapidOCR and Ollama run as servers in their own "
        "environments; see ocrmypdf-hybrid list.",
    )
    g.add_argument(
        '--hybrid-detector', metavar='ENGINE',
        help="Engine that finds the text lines: rapidocr (default), or a served "
        "engine that gives line positions, such as yomitoku or ndlocr-lite.",
    )
    g.add_argument(
        '--hybrid-backend', metavar='ENGINE',
        help="Engine that reads doubtful lines again: ollama (default), none, or a "
        "served engine such as lightonocr-3.",
    )
    g.add_argument(
        '--hybrid-crosscheck', metavar='ENGINE[,ENGINE]',
        help="Engines whose readings decide which lines to read again, as "
        "tategaki-ocr does: lines whose letters they read differently, such as "
        "ndlocr-lite or sarashina.",
    )
    g.add_argument('--hybrid-engines', metavar='TOML',
                   help="Engine definitions (default ~/.config/ocrmypdf-hybrid/engines.toml).")
    g.add_argument('--hybrid-url', metavar='URL', help="Ollama server URL.")
    g.add_argument('--hybrid-model', metavar='NAME', help="Ollama vision model.")
    g.add_argument(
        '--hybrid-prompt', metavar='TEXT',
        help="Prompt sent to Ollama with each line, instead of the default.",
    )
    g.add_argument(
        '--hybrid-reread', choices=['low', 'all'],
        help="Read again only doubtful lines (default), or all lines.",
    )
    g.add_argument('--hybrid-reread-below', type=float, metavar='SCORE',
                   help="Lines the detector scored below this are doubtful (0.9).")
    g.add_argument(
        '--hybrid-min-similarity', type=float, metavar='RATIO',
        help="Keep the detector's reading when the new one differs more than this.",
    )
    g.add_argument(
        '--hybrid-trust-below', type=float, metavar='SCORE',
        help="Below this detector score, accept new readings however different.",
    )
    g.add_argument(
        '--hybrid-confirm-above', type=float, metavar='SCORE',
        help="Above this detector score, a new reading is kept only if another "
        "engine agrees with it (0.9; above 1 to never require that).",
    )
    g.add_argument(
        '--hybrid-ruby', choices=['auto', 'keep', 'drop'],
        help="Leave furigana out of the text layer (auto: for -l jpn).",
    )
    g.add_argument(
        '--hybrid-fold', choices=['auto', 'never'],
        help="Fold long vertical lines into side-by-side pieces for the recognizer.",
    )
    g.add_argument(
        '--hybrid-normalize', choices=['auto', 'never'],
        help="Put Japanese readings in print conventions (―― for |, ー after kanji, "
        "full-width ！？), as tategaki-ocr does (auto: for -l jpn).",
    )
    g.add_argument('--hybrid-timeout', type=float, metavar='SECONDS')
    g.add_argument('--hybrid-start-timeout', type=float, metavar='SECONDS',
                   help="How long to wait for a served engine to load (600).")
    g.add_argument('--hybrid-keep-servers', action='store_true', default=None,
                   help="Leave the engine servers this run starts running.")
    g.add_argument('--hybrid-concurrency', type=int, metavar='N',
                   help="Ollama requests in flight per OCRmyPDF worker.")
    g.add_argument(
        '--hybrid-text-from', metavar='ENGINE',
        help="Take each line's text from this engine's reading of the whole "
        "page, such as sarashina (what --ocr-engine sarashina does).",
    )


def _served(h: HybridOptions) -> list[str]:
    """Engines this run needs servers for, in order of use."""
    names = []
    if h.detector != 'rapidocr':
        names.append(h.detector)
    names += h.crosscheck_engines
    if h.text_from:
        names.append(h.text_from)
    if h.backend not in ('ollama', 'none'):
        names.append(h.backend)
    return list(dict.fromkeys(names))


@hookimpl
def check_options(options):
    if not _selected(options):
        return
    from ocrmypdf_hybrid.engines import ensure_running, get_engine, health

    h = settings(options)
    if options.pdf_renderer == 'sandwich':
        raise BadArgsError("--ocr-engine hybrid needs --pdf-renderer fpdf2.")
    # RapidOCR detects orientation and skew even when another engine
    # finds the lines
    if importlib.util.find_spec('rapidocr') is None:
        raise MissingDependencyError(
            "--ocr-engine hybrid needs RapidOCR: pip install 'ocrmypdf[rapidocr]'"
        )
    rec_model_for_languages(options.languages)

    engines = [get_engine(name, h.engines) for name in _served(h)]
    ensure_running(engines, timeout=h.start_timeout, keep=bool(h.keep_servers))
    ops = {e.name: set((health(e) or {}).get('ops', [])) for e in engines}
    if h.detector != 'rapidocr' and 'page' not in ops[h.detector]:
        raise BadArgsError(f"{h.detector} gives no line positions; it can't be the detector")
    for name in [*h.crosscheck_engines, *([h.text_from] if h.text_from else [])]:
        if not ops[name] & {'page', 'page_text'}:
            raise BadArgsError(f"{name} gives no page readings")
    if h.backend not in ('ollama', 'none') and 'lines' not in ops[h.backend]:
        raise BadArgsError(f"{h.backend} does not read line crops; it can't be the backend")
    if h.backend == 'ollama':
        from ocrmypdf_hybrid.recognizers.ollama import OllamaRecognizer

        OllamaRecognizer(h.url, h.model).check()


@hookimpl
def get_ocr_engine(options):
    if options is not None and _selected(options):
        from ocrmypdf_hybrid.engine import HybridOcrEngine

        return HybridOcrEngine()
    return None
