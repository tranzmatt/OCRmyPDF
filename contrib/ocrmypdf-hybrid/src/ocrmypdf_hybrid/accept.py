"""Decide whether a recognizer's reading replaces RapidOCR's.

Vision models read better than RapidOCR but fail differently: they can
"correct" spelling, read a neighbouring line, repeat themselves, or answer
with a sentence about the image. These checks keep RapidOCR's reading when
the new one cannot be right for the box it came from.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from difflib import SequenceMatcher

from ocrmypdf_hybrid.readings import letters
from ocrmypdf_hybrid.recognizers.base import LineCrop, Reading

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Policy:
    #: A reading must be at least this similar to RapidOCR's (0 to 1)...
    min_similarity: float = 0.5
    #: ...unless RapidOCR scored the line below this, and so read it badly
    trust_below: float = 0.5
    #: Most characters per line thickness of length; a square CJK glyph is
    #: about 1, narrow Latin text about 2.5
    max_chars_per_thickness: float = 4.0
    #: Where RapidOCR is trusted, a reading may be at most this many times
    #: as long as its, or as short (give or take two characters)
    max_growth: float = 1.25
    #: Where the detector scored a line at least this, a different reading
    #: is kept only if another engine read the same letters. Vision models
    #: make small, plausible edits (手中 -> 手, 越え -> 越えて) that no
    #: similarity test can tell from corrections.
    confirm_above: float = 0.9


def _squash(text: str) -> str:
    return ''.join(text.split())


def _capacity(crop: LineCrop) -> float:
    """How many characters at most fit in the crop's box."""
    if crop.aspect is not None:
        return crop.aspect + 2
    w, h = crop.image.size
    return max(w, h) / max(min(w, h), 1) + 2


def _foreign_to_japanese(text: str) -> set[str]:
    """Characters Japanese text never uses, such as Simplified Chinese ones.

    Code page 932 holds the JIS kanji and kana and the usual symbols; a vision
    model that drifts into Chinese writes characters outside it (书 for 書).
    """
    foreign = set()
    for char in set(text):
        try:
            char.encode('cp932')
        except UnicodeEncodeError:
            foreign.add(char)
    return foreign


def judge(
    crop: LineCrop,
    reading: Reading | None,
    policy: Policy,
    language: str | None = None,
) -> str | None:
    """The text to put on the line, or None to keep RapidOCR's."""
    if reading is None:
        return None
    new, old = _squash(reading.text), _squash(crop.rapidocr_text)
    if not new or new == old:
        return None
    if len(new) > policy.max_chars_per_thickness * _capacity(crop):
        log.debug(f"Rejected, too long for its box: {reading.text!r}")
        return None
    if language == 'jpn':
        added = _foreign_to_japanese(new) - set(old)
        if added:
            log.debug(f"Rejected, not Japanese {sorted(added)}: {reading.text!r}")
            return None
    similarity = SequenceMatcher(None, old, new, autojunk=False).ratio()
    # Another engine read the same letters independently: trust it
    others = [letters(t) for t in crop.readings.values()]
    if letters(reading.text) in others and letters(reading.text) != letters(old):
        log.debug(f"{crop.rapidocr_text!r} -> {reading.text!r} (confirmed)")
        return reading.text.strip()
    # Punctuation alone changed: vision models are least reliable here
    # (halving …… is common), so another engine must print the same
    # (whatever the score: with the letters agreed, a low one is about the
    # punctuation, where the reader is no better)
    if letters(reading.text) == letters(old):
        if new not in {_squash(t) for t in crop.readings.values()}:
            log.debug(
                f"Rejected, punctuation of {crop.rapidocr_text!r} "
                f"({crop.rapidocr_score:.2f}) unconfirmed: {reading.text!r}"
            )
            return None
    if crop.rapidocr_score >= policy.confirm_above:
        log.debug(
            f"Rejected, {crop.rapidocr_text!r} scored {crop.rapidocr_score:.2f} "
            f"and no other engine reads {reading.text!r}"
        )
        return None
    if crop.rapidocr_score >= policy.trust_below:
        if similarity < policy.min_similarity:
            log.debug(
                f"Rejected, unlike RapidOCR's {crop.rapidocr_text!r} "
                f"({similarity:.2f}): {reading.text!r}"
            )
            return None
        # A model shown a padded crop may read part of a neighbouring line
        # too; RapidOCR's box holds only this one
        if len(new) > policy.max_growth * len(old) + 2:
            log.debug(
                f"Rejected, longer than RapidOCR's {crop.rapidocr_text!r}: "
                f"{reading.text!r}"
            )
            return None
        # ...or stopped partway down a column
        if len(new) < len(old) / policy.max_growth - 2:
            log.debug(
                f"Rejected, shorter than RapidOCR's {crop.rapidocr_text!r}: "
                f"{reading.text!r}"
            )
            return None
    log.debug(
        f"{crop.rapidocr_text!r} ({crop.rapidocr_score:.2f}) -> {reading.text!r} "
        f"(similarity {similarity:.2f})"
    )
    return reading.text.strip()
