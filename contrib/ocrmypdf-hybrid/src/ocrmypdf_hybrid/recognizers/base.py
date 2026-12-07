"""The recognizer hook: what a line recognizer is given and returns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image


@dataclass(frozen=True, slots=True)
class LineCrop:
    """One text line, cropped from the page and squared up.

    Vertical lines (Japanese tategaki, for example) are left standing: the
    crop is tall, and the text reads top to bottom. A long vertical line is
    folded: cut into pieces set side by side, read right to left.
    """

    image: Image.Image
    vertical: bool
    #: What the detecting engine read, and how sure it was (0 to 1)
    rapidocr_text: str
    rapidocr_score: float
    folded: bool = False
    #: Length over thickness of the line's box, unfolded: about how many
    #: characters it holds
    aspect: float | None = None
    #: Every engine's reading of the line, by engine name, the detecting
    #: engine's included
    readings: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Reading:
    """What a recognizer read in a crop.

    score is the recognizer's confidence from 0 to 1, or None if it gives
    none (vision models do not).
    """

    text: str
    score: float | None = None


class LineRecognizer(Protocol):
    """Reads line crops. This is the hook a new backend implements.

    recognize is called once per page, from an OCRmyPDF worker (a process
    by default), with every line to be read again. It returns one reading
    per crop, in order, or None for a crop it could not read; the detecting
    engine's reading of that line is then kept.
    """

    def recognize(
        self, crops: Sequence[LineCrop], language: str | None
    ) -> list[Reading | None]: ...
