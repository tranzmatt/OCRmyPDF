"""Read line crops with an engine served from its own environment."""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import Sequence

from ocrmypdf_hybrid.engines import Engine, EngineError, call
from ocrmypdf_hybrid.recognizers.base import LineCrop, Reading

log = logging.getLogger(__name__)


def _b64(crop: LineCrop) -> str:
    buffer = io.BytesIO()
    crop.image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


class ServerRecognizer:
    def __init__(self, engine: Engine, timeout: float = 600.0):
        self.engine = engine
        self.timeout = timeout
        self.fold = engine.fold

    def recognize(
        self, crops: Sequence[LineCrop], language: str | None
    ) -> list[Reading | None]:
        payload = {
            'crops': [_b64(c) for c in crops],
            'hints': [
                {'vertical': c.vertical, 'folded': c.folded, 'language': language,
                 'readings': c.readings, 'expected': len(c.rapidocr_text)}
                for c in crops
            ],
        }
        try:
            results = call(self.engine, 'lines', payload, self.timeout)
        except EngineError as e:
            log.warning(f"{e}; keeping the detected readings")
            return [None] * len(crops)
        return [Reading(r['text'], r.get('score')) if r else None for r in results]
