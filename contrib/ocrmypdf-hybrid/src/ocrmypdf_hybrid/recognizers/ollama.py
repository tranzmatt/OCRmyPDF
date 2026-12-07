"""Read line crops with a vision model served by Ollama.

The model stays loaded in the Ollama server, so OCRmyPDF's worker processes
share one copy of it on the GPU instead of loading one each. Requests from
all workers queue at the server; OLLAMA_NUM_PARALLEL sets how many it serves
at once.

Only the standard library is used, so the plugin adds no HTTP dependency.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from ocrmypdf.exceptions import MissingDependencyError

from ocrmypdf_hybrid.recognizers.base import LineCrop, Reading

log = logging.getLogger(__name__)

_GENERIC = (
    "Transcribe the text in this image exactly as written, keeping its "
    "spelling, punctuation and capitalization. Output only the text, with no "
    "commentary, quotes or formatting."
)
_VERTICAL_JPN = (
    "This image is one column of vertical Japanese text, read from top to "
    "bottom. Transcribe it exactly, keeping kanji, kana and punctuation. "
    "Output only the text."
)
_FOLDED_JPN = (
    "This image is one line of vertical Japanese text, cut into pieces placed "
    "side by side: read the pieces from right to left, each from top to "
    "bottom. Transcribe it exactly, keeping kanji, kana and punctuation. "
    "Output only the text."
)
_JPN = (
    "This image is one line of Japanese text. Transcribe it exactly, keeping "
    "kanji, kana and punctuation. Output only the text."
)
#: Prompts for models trained on fixed instructions, by name prefix
_MODEL_PROMPTS = {
    'deepseek-ocr': "Free OCR.",
}

_FENCE = re.compile(r"^```\w*\s*|\s*```$")


_READINGS = (
    "\n\nOCR engines read it as follows. Any may be wrong, so trust the "
    "image over them:\n{listed}"
)


def default_prompt(
    model: str,
    language: str | None,
    vertical: bool,
    folded: bool = False,
    readings: dict[str, str] | None = None,
) -> str:
    for prefix, prompt in _MODEL_PROMPTS.items():
        if model.startswith(prefix):
            return prompt
    if language == 'jpn':
        prompt = _FOLDED_JPN if folded else _VERTICAL_JPN if vertical else _JPN
    else:
        prompt = _GENERIC
    # Only worth showing when engines disagree
    if readings and len(set(readings.values())) > 1:
        listed = '\n'.join(f"  {k}: {v}" for k, v in readings.items())
        prompt += _READINGS.format(listed=listed)
    return prompt


def clean(text: str, language: str | None) -> str:
    """Reduce a model's answer to one line of text."""
    text = _FENCE.sub('', text.strip()).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in '"\'`':
        text = text[1:-1]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Japanese joins wrapped lines without a space
    return ('' if language in ('jpn', 'chi_sim', 'chi_tra') else ' ').join(lines)


class OllamaRecognizer:
    def __init__(
        self,
        url: str,
        model: str,
        *,
        prompt: str | None = None,
        timeout: float = 60.0,
        concurrency: int = 2,
        max_tokens: int = 256,
    ):
        self.url = url.rstrip('/')
        self.model = model
        self.prompt = prompt
        self.timeout = timeout
        self.concurrency = max(1, concurrency)
        self.max_tokens = max_tokens
        self._think_supported = True

    # -- checking ahead of a run ---------------------------------------------

    def check(self) -> None:
        """Fail early if the server is down or lacks the model."""
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=10) as r:
                tags = json.load(r)
        except (urllib.error.URLError, OSError) as e:
            raise MissingDependencyError(
                f"Cannot reach Ollama at {self.url}: {e}. Start it with "
                "'ollama serve', or give --hybrid-url."
            ) from e
        names = {m.get('name') for m in tags.get('models', [])}
        wanted = self.model if ':' in self.model else f"{self.model}:latest"
        if wanted not in names:
            raise MissingDependencyError(
                f"Ollama at {self.url} has no model {self.model}. "
                f"Run: ollama pull {self.model}"
            )

    # -- reading -------------------------------------------------------------

    def recognize(
        self, crops: Sequence[LineCrop], language: str | None
    ) -> list[Reading | None]:
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(lambda c: self._read(c, language), crops))

    def _read(self, crop: LineCrop, language: str | None) -> Reading | None:
        prompt = self.prompt or default_prompt(
            self.model, language, crop.vertical, crop.folded, crop.readings
        )
        try:
            answer = self._chat(prompt, _png_b64(crop))
        except (urllib.error.URLError, OSError, ValueError) as e:
            log.warning(f"Ollama could not read a line, keeping RapidOCR's: {e}")
            return None
        text = clean(answer, language)
        return Reading(text) if text else None

    def _chat(self, prompt: str, image_b64: str) -> str:
        body = {
            'model': self.model,
            'messages': [{'role': 'user', 'content': prompt, 'images': [image_b64]}],
            'stream': False,
            'keep_alive': '15m',
            'options': {'temperature': 0, 'num_predict': self.max_tokens},
        }
        if self._think_supported:
            body['think'] = False  # reasoning only slows transcription
        try:
            return self._post(body)
        except urllib.error.HTTPError as e:
            # Models without a thinking mode reject the think field
            if e.code == 400 and self._think_supported:
                self._think_supported = False
                body.pop('think')
                return self._post(body)
            raise

    def _post(self, body: dict) -> str:
        request = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as r:
            return json.load(r)['message']['content']


def _png_b64(crop: LineCrop) -> str:
    buffer = io.BytesIO()
    crop.image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')
