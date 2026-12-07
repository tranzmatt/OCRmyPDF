"""Sarashina2.2-OCR: a Japanese OCR vision model, strong on vertical prose.

Env: tategaki-sarashina (pins transformers 4.57), which has tategaki_ocr
installed; its SarashinaOCRRunner holds the model. It returns text without
positions, so it reads line crops (lines) or whole pages for cross-checks
(page_text). Options: dtype (fp16, which fits 12 GB), device (auto),
max_new_tokens for a line (256).
"""

from __future__ import annotations

import re

LINE_PROMPT = """\
You are performing OCR on one line of a printed Japanese page.
{layout}
Transcribe exactly what is printed: kanji, kana, Latin letters, digits and
punctuation. Leave out furigana. Output only the text, with no commentary."""

VERTICAL = "The line is vertical text, read from top to bottom."
FOLDED = ("The line is vertical text cut into pieces placed side by side: read "
          "the pieces from right to left, each from top to bottom.")
HORIZONTAL = "The line is horizontal text, read from left to right."


def _strip_markup(text: str) -> str:
    text = re.sub(r"<!--.*?-->|<bbox>.*?</bbox>|<[^>]+>", "", text, flags=re.S)
    text = re.sub(r"^\s{0,3}(#+|[-*+]|\d+\.|>)\s+", "", text, flags=re.M)
    return text.replace("**", "").strip()


class Adapter:
    def __init__(self, dtype: str = 'fp16', device: str = 'auto',
                 max_new_tokens: str = '256'):
        from tategaki_ocr.sarashina_model import SarashinaOCRRunner

        self.runner = SarashinaOCRRunner(device=device, dtype=dtype)
        self.max_new_tokens = int(max_new_tokens)

    def lines(self, crops, hints):
        out = []
        for crop, hint in zip(crops, hints):
            layout = (FOLDED if hint.get('folded') else
                      VERTICAL if hint.get('vertical') else HORIZONTAL)
            # A line's worth of tokens: given more, Sarashina carries on
            # with text of its own after the line
            expected = int(hint.get('expected') or 0)
            budget = min(self.max_new_tokens, 2 * expected + 24) if expected else self.max_new_tokens
            text = self.runner.ocr(crop, LINE_PROMPT.format(layout=layout),
                                   max_new_tokens=budget)
            first = next((ln for ln in _strip_markup(text).splitlines() if ln.strip()), '')
            text = ''.join(first.split())
            out.append({'text': text, 'score': None} if text else None)
        return out

    def page_text(self, image):
        from tategaki_ocr.sarashina_model import PROMPT_JP_NOVEL

        return _strip_markup(self.runner.ocr(image, PROMPT_JP_NOVEL, max_new_tokens=6000))
