"""TeleOCR (XingChen-AGI/TeleOCR): whole pages, in two steps.

Its GitHub client's method, without vLLM: the model lays out the page
('<box:x y ...><label:type><angle>' lines, coordinates 0-1000, on a
1036x1036 resize), then reads each block with its type's prompt.

Env: transformers 4.57 (the ocrmypdf-hybrid/tf4 image).

Options: model (XingChen-AGI/TeleOCR), device (cuda), max_new_tokens (2048,
per block)
"""

from __future__ import annotations

import re

_LAYOUT = re.compile(r'^<box:([\d\s]+)><label:(\w+)><([^>]+)>$')
_SKIP = {'image', 'list', 'equation_block'}
_PROMPTS = {
    'table': 'This is the image of a table. Please output the table in OTSL format.',
    'equation': 'Please write out the expression of the formula in the image using LaTeX format.',
}
_TEXT = 'Please output the text content from the image.'
_ANGLES = {'up': 0, 'right': 90, 'down': 180, 'left': 270}


class Adapter:
    def __init__(self, model: str = 'XingChen-AGI/TeleOCR', device: str = 'cuda',
                 max_new_tokens: str = '2048'):
        import torch
        import transformers

        self.torch = torch
        self.model = transformers.AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()
        self.processor = transformers.AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.max_new_tokens = int(max_new_tokens)

    def _ask(self, image, prompt: str, budget: int) -> str:
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helpful assistant.'}]},
            {'role': 'user', 'content': [{'type': 'image', 'image': image},
                                         {'type': 'text', 'text': '\n' + prompt}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                      repetition_penalty=1.05)
        return self.processor.decode(ids[0][inputs['input_ids'].shape[-1]:],
                                     skip_special_tokens=True).strip()

    def blocks(self, image) -> list[dict]:
        from PIL import Image

        image = image.convert('RGB')
        w, h = image.size
        layout = self._ask(image.resize((1036, 1036), Image.BICUBIC),
                           'Analyze the image layout.', 4096)
        out = []
        for line in layout.splitlines():
            m = _LAYOUT.match(line.strip())
            if not m:
                continue
            nums = list(map(int, m.group(1).split()))
            xs, ys = nums[0::2], nums[1::2]
            if not xs or len(xs) != len(ys):
                continue
            box = (min(xs) * w // 1000, min(ys) * h // 1000,
                   max(xs) * w // 1000, max(ys) * h // 1000)
            kind = m.group(2).lower()
            block = {'type': kind, 'bbox': box}
            if kind not in _SKIP and box[2] > box[0] and box[3] > box[1]:
                crop = image.crop(box)
                angle = next((v for k, v in _ANGLES.items() if k in m.group(3)), 0)
                if angle:
                    crop = crop.rotate(angle, expand=True)
                if min(crop.size) < 28:
                    s = 28 / min(crop.size)
                    crop = crop.resize((int(crop.width * s) + 1, int(crop.height * s) + 1),
                                       Image.BICUBIC)
                block['text'] = self._ask(crop, _PROMPTS.get(kind, _TEXT), self.max_new_tokens)
            out.append(block)
        return out

    def page_text(self, image) -> str:
        return '\n'.join(b['text'] for b in self.blocks(image) if b.get('text'))
