"""Any Hugging Face image-text-to-text model as a line reader.

Env: one whose transformers can load the model, such as tategaki-ocr
(transformers 5) for LightOnOCR-3 or Qwen3-VL.

Options:
    model           Hugging Face id or local path (Qwen/Qwen3-VL-4B-Instruct)
    model_class     transformers class to load it with
                    (AutoModelForImageTextToText)
    prompt          'instruct' (default): describe the line and ask for a
                    transcription, for instruction-following models such as
                    Qwen3-VL. 'none': the image alone, for models trained
                    without a prompt (LightOnOCR). Anything else is sent as
                    is, for models trained on a fixed one (GLM-OCR's
                    "Text Recognition:").
    readings        true: show other engines' readings in an 'instruct'
                    prompt, as tategaki-ocr's line check does
    page_prompt     prompt for whole pages (page_text): 'none', or text sent
                    as is (PaddleOCR-VL's "OCR:"); default: prompt, or 'none'
                    when prompt is 'instruct'
    page_tokens     most tokens for a whole page (4096)
    device (cuda), dtype (bf16), max_new_tokens (200),
    trust_remote_code (false), max_side (0: no limit; longest side in pixels
    to shrink crops to)
"""

from __future__ import annotations

import re

PROMPT = """\
The image shows ONE printed line of {language} text. {layout}
{readings}Transcribe exactly what is printed, keeping kanji, kana, Latin letters,
digits and punctuation as printed. Leave out furigana (small kana beside the
main characters). Reply with only the text on a single line."""

LAYOUTS = {
    'folded': ("It is vertical text cut into pieces placed side by side: read the "
               "pieces from right to left, each from top to bottom."),
    'vertical': "It is vertical text, read from top to bottom.",
    'horizontal': "It is horizontal text.",
}
LANGUAGES = {'jpn': 'Japanese', 'eng': 'English', 'chi_sim': 'Chinese', 'chi_tra': 'Chinese'}
_DTYPES = {'bf16': 'bfloat16', 'fp16': 'float16', 'fp32': 'float32'}
_NO_SPACE = ('jpn', 'chi_sim', 'chi_tra')
_MARKUP = re.compile(r"<[^>]+>|^\s{0,3}(#+|[-*+]|\d+\.|>)\s+|\*\*|`{3}\w*", re.M)


def _true(value: str) -> bool:
    return str(value).lower() in ('1', 'true', 'yes')


class Adapter:
    def __init__(self, model: str = 'Qwen/Qwen3-VL-4B-Instruct', device: str = 'cuda',
                 dtype: str = 'bf16', max_new_tokens: str = '200',
                 trust_remote_code: str = 'false', readings: str = 'true',
                 prompt: str = 'instruct', model_class: str = 'AutoModelForImageTextToText',
                 max_side: str = '0', page_prompt: str = '', page_tokens: str = '4096'):
        import torch
        import transformers

        self.torch = torch
        remote = _true(trust_remote_code)
        self.processor = transformers.AutoProcessor.from_pretrained(
            model, trust_remote_code=remote)
        self.model = getattr(transformers, model_class).from_pretrained(
            model, dtype=getattr(torch, _DTYPES.get(dtype, dtype)), device_map=device,
            trust_remote_code=remote,
        ).eval()
        self.max_new_tokens = int(max_new_tokens)
        self.show_readings = _true(readings)
        self.prompt = prompt
        self.max_side = int(max_side)
        self.page_prompt = page_prompt or ('none' if prompt == 'instruct' else prompt)
        self.page_tokens = int(page_tokens)

    def _generate(self, messages, budget: int) -> str:
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt')
        inputs.pop('token_type_ids', None)
        dtype = next(self.model.parameters()).dtype
        inputs = {k: (v.to(self.model.device, dtype=dtype) if v.is_floating_point()
                      else v.to(self.model.device)) for k, v in inputs.items()}
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        return self.processor.decode(ids[0][inputs['input_ids'].shape[1]:],
                                     skip_special_tokens=True)

    def page_text(self, image) -> str:
        """The whole page's text, in the model's reading order, Markdown
        stripped, one printed line or paragraph per line."""
        content = [{'type': 'image', 'image': image}]
        if self.page_prompt != 'none':
            content.append({'type': 'text', 'text': self.page_prompt})
        raw = self._generate([{'role': 'user', 'content': content}], self.page_tokens)
        return '\n'.join(ln.strip() for ln in _MARKUP.sub('', raw).splitlines() if ln.strip())

    def _instruction(self, hint: dict) -> str:
        layout = ('folded' if hint.get('folded') else
                  'vertical' if hint.get('vertical') else 'horizontal')
        readings = ''
        if self.show_readings and hint.get('readings'):
            listed = '\n'.join(f"  {k}: {v}" for k, v in hint['readings'].items())
            readings = ("OCR engines read it as follows; any may be wrong, so trust "
                        f"the image over them:\n{listed}\n")
        return PROMPT.format(language=LANGUAGES.get(hint.get('language'), 'printed'),
                             layout=LAYOUTS[layout], readings=readings)

    def _messages(self, crop, hint: dict) -> list:
        content = [{'type': 'image', 'image': crop}]
        if self.prompt == 'instruct':
            content.append({'type': 'text', 'text': self._instruction(hint)})
        elif self.prompt != 'none':
            content.append({'type': 'text', 'text': self.prompt})
        return [{'role': 'user', 'content': content}]

    def _answer(self, raw: str, hint: dict) -> str:
        if self.prompt == 'instruct':  # asked for one line
            return (raw.strip().splitlines() or [''])[0].strip()
        # OCR models write what they see, a column at a time or in Markdown
        lines = [ln.strip() for ln in _MARKUP.sub('', raw).splitlines() if ln.strip()]
        return ('' if hint.get('language') in _NO_SPACE else ' ').join(lines)

    def lines(self, crops, hints):
        out = []
        for crop, hint in zip(crops, hints):
            if self.max_side and max(crop.size) > self.max_side:
                crop = crop.copy()
                crop.thumbnail((self.max_side, self.max_side))
            # A line's worth of tokens: OCR models given more carry on past it
            expected = int(hint.get('expected') or 0)
            budget = (min(self.max_new_tokens, 2 * expected + 24) if expected
                      else self.max_new_tokens)
            text = self._answer(self._generate(self._messages(crop, hint), budget), hint)
            out.append({'text': text, 'score': None} if text else None)
        return out
