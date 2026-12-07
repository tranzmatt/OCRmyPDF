"""OvisOCR3 (ATH-MaaS/OvisOCR3): whole pages, with the task prompts shipped
in the model's repository (prompts/*.txt).

Env: transformers 5 (the ocrmypdf-hybrid/ovisocr image).

Options: model (ATH-MaaS/OvisOCR3), task (plain_ocr: a prompt file's name),
device (cuda), max_new_tokens (16384), min_pixels (448*448),
max_pixels (2880*2880): as the model card's example
"""

from __future__ import annotations

import json
from pathlib import Path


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
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image.convert('RGB')},
            {'type': 'text', 'text': self.prompts[task]}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt', enable_thinking=False,
            processor_kwargs={'images_kwargs': self.pixels}).to(self.model.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.processor.decode(ids[0][inputs['input_ids'].shape[-1]:],
                                     skip_special_tokens=True).strip()

    def page_text(self, image) -> str:
        text = self._ask(image, self.task)
        if self.task == 'word_spotting':  # a JSON list of {bbox, text}
            try:
                return ' '.join(w['text'] for w in json.loads(text))
            except (ValueError, KeyError, TypeError):
                pass
        return text
