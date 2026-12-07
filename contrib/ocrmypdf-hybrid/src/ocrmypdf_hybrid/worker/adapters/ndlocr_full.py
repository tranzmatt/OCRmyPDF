"""NDLOCR (full, v2): NDL's GPU OCR pipeline, run in its Docker image.

The image (ocr-v2-cli-py310, built from ndl-lab/ndlocr_cli) has its own
Python 3.10 and Pillow; the plugin runs this server inside it (see the
``docker`` key of engines.py), so the layout and recognition models load
once instead of per page. Runs NDLOCR's steps 2..3 (layout extraction, line
OCR), then its line ordering, as tategaki-ocr's ``main.py infer -p 2..3``
does. Page separation (0) and deskew (1) are left out: OCRmyPDF passes
single, deskewed pages, and line positions must stay in its pixels.

Options: root (/root/ocr_cli), config (config.yml there), procs (2..3),
device (cuda:0).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ndlocr_lite import lines_from_xml  # noqa: E402


class Adapter:
    def __init__(self, root: str = '/root/ocr_cli', config: str = 'config.yml',
                 procs: str = '2..3', device: str = 'cuda:0'):
        import yaml

        os.chdir(root)  # its config holds paths relative to the checkout
        sys.path.insert(0, root)
        from cli.core import OcrInferrer

        with open(config) as f:
            cfg = yaml.safe_load(f)
        start, end = int(procs[0]), int(procs[-1])
        cfg.update(
            config_file=config, proc_range={'start': start, 'end': end},
            partial_infer=(start, end) != (0, 3), save_image=False,
            save_xml=False, dump=False, ruby_only=False, input_structure='i',
        )
        cfg['layout_extraction']['device'] = device
        # Where its line OCR (hydra) writes logs; nothing else is saved
        cfg['output_root'] = cfg['input_root'] = tempfile.mkdtemp(prefix='ndlocr-')
        self.procs = OcrInferrer(cfg).proc_list

    def page(self, image):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            data = [{
                'img_path': str(Path(tmp, 'page.png')), 'img_file_name': 'page.png',
                'output_dir': tmp,
                'img': cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
            }]
            for proc in self.procs:
                out = []
                for idx, item in enumerate(data):
                    out.extend(proc.do(idx, item))
                data = out
        lines = []
        for item in data:
            lines.extend(lines_from_xml(item['xml'].getroot()))
        return lines
