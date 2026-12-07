"""OvisOCR3 (ATH-MaaS/OvisOCR3): whole pages, with the task prompts shipped
in the model's repository (prompts/*.txt).

Env: transformers 5 (the ocrmypdf-hybrid/ovisocr image).

Options: model (ATH-MaaS/OvisOCR3), task (plain_ocr: a prompt file's name),
device (cuda), max_new_tokens (16384), min_pixels (448*448),
max_pixels (2880*2880): as the model card's example.

On a dense table (a character's stat block) the model can fall into a loop,
writing a table's |---| separator until max_new_tokens: ten minutes for one
page. Generation stops once the output repeats a short run of tokens, and
the repeats, and table separator rows (which print nothing), are cut.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

#: A run of up to LOOP_PERIOD tokens, repeated to fill LOOP_SPAN tokens
LOOP_PERIOD, LOOP_SPAN = 24, 96
# A repeated stretch at the end of the text; a Markdown table separator row
_TAIL_LOOP_RE = re.compile(r'(.{1,80}?)\1{4,}\s*$', re.S)
_SEPARATOR_RE = re.compile(r'^\s*\|?(\s*:?-+:?\s*\|)+\s*(:?-*:?)?\s*$', re.M)


def looping(ids, period: int = LOOP_PERIOD, span: int = LOOP_SPAN) -> bool:
    """Whether the last span tokens are one run of up to period tokens,
    repeated."""
    if len(ids) < span:
        return False
    tail = ids[-span:]
    return any(all(tail[i] == tail[i - p] for i in range(p, span))
               for p in range(1, period + 1))


def tidy(text: str) -> str:
    """Cut a loop's repeats off the end of the text, and drop Markdown
    table separator rows."""
    m = _TAIL_LOOP_RE.search(text)
    if m and len(m.group(0).strip()) >= 40:
        text = text[:m.start()] + m.group(1)
    text = _SEPARATOR_RE.sub('', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


class Adapter:
    def __init__(self, model: str = 'ATH-MaaS/OvisOCR3', task: str = 'plain_ocr',
                 device: str = 'cuda', max_new_tokens: str = '16384',
                 min_pixels: str = str(448 * 448), max_pixels: str = str(2880 * 2880)):
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        self.torch = torch
        root = Path(model) if Path(model).is_dir() else Path(snapshot_download(model))
        self.prompts = {p.stem: p.read_text(encoding='utf-8')
                        for p in (root / 'prompts').glob('*.txt')}
        self.task = task
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device).eval()
        self.processor = transformers.AutoProcessor.from_pretrained(model)
        self.max_new_tokens = int(max_new_tokens)
        self.pixels = {'min_pixels': int(min_pixels), 'max_pixels': int(max_pixels)}

    def _ask(self, image, task: str) -> str:
        import transformers

        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image.convert('RGB')},
            {'type': 'text', 'text': self.prompts[task]}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt', enable_thinking=False,
            processor_kwargs={'images_kwargs': self.pixels}).to(self.model.device)
        start = inputs['input_ids'].shape[-1]
        torch = self.torch

        class Loop(transformers.StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                tail = input_ids[:, max(start, input_ids.shape[-1] - LOOP_SPAN):]
                return torch.tensor([looping(row.tolist()) for row in tail],
                                    device=input_ids.device)

        with torch.inference_mode():
            ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                stopping_criteria=transformers.StoppingCriteriaList([Loop()]))
        return self.processor.decode(ids[0][start:], skip_special_tokens=True).strip()

    def page_text(self, image) -> str:
        text = self._ask(image, self.task)
        if self.task == 'word_spotting':  # a JSON list of {bbox, text}
            try:
                return ' '.join(w['text'] for w in json.loads(text))
            except (ValueError, KeyError, TypeError):
                pass
        return tidy(text)
