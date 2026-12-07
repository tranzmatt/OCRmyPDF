"""Line recognizers. Add a backend by implementing LineRecognizer, or serve
one from its own environment (see ocrmypdf_hybrid.engines)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ocrmypdf_hybrid.recognizers.base import LineCrop, LineRecognizer, Reading

if TYPE_CHECKING:
    from ocrmypdf_hybrid.plugin import HybridOptions

__all__ = ['LineCrop', 'LineRecognizer', 'Reading', 'recognizer_for']


def recognizer_for(options: HybridOptions) -> LineRecognizer | None:
    """The recognizer --hybrid-backend names, or None for 'none'."""
    if options.backend == 'none':
        return None
    if options.backend == 'ollama':
        from ocrmypdf_hybrid.recognizers.ollama import OllamaRecognizer

        return OllamaRecognizer(
            options.url,
            options.model,
            prompt=options.prompt,
            timeout=options.timeout,
            concurrency=options.concurrency,
        )
    from ocrmypdf_hybrid.engines import get_engine
    from ocrmypdf_hybrid.recognizers.server import ServerRecognizer

    return ServerRecognizer(get_engine(options.backend, options.engines), options.timeout)
