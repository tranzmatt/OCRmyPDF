"""MinerU2.5-Pro (opendatalab/MinerU2.5-Pro-2605-1.2B): whole pages, through
its own client's two-step extraction (layout, then each block).

Env: transformers 4.57 and mineru_vl_utils (the ocrmypdf-hybrid/mineru image).

Options: model (opendatalab/MinerU2.5-Pro-2605-1.2B), device (cuda)
"""

from __future__ import annotations


class Adapter:
    def __init__(self, model: str = 'opendatalab/MinerU2.5-Pro-2605-1.2B',
                 device: str = 'cuda'):
        import transformers
        from mineru_vl_utils import MinerUClient

        loaded = transformers.Qwen2VLForConditionalGeneration.from_pretrained(
            model, dtype='auto', device_map=device)
        processor = transformers.AutoProcessor.from_pretrained(model, use_fast=True)
        self.client = MinerUClient(backend='transformers', model=loaded,
                                   processor=processor, use_tqdm=False)

    def page_text(self, image) -> str:
        blocks = self.client.two_step_extract(image.convert('RGB'))
        return '\n'.join(b['content'].strip() for b in blocks if b.get('content'))
