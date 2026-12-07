"""YomiToku: Japanese document OCR with line positions and confidences.

Env: tategaki-ocr or nihongo-ocr-yomitoku. Models are CC BY-NC-SA 4.0
(non-commercial). Options: device (cuda), lite (false).
"""

from __future__ import annotations

import logging


class Adapter:
    def __init__(self, device: str = 'cuda', lite: str = 'false'):
        from yomitoku import DocumentAnalyzer

        for name in list(logging.root.manager.loggerDict):
            if name.startswith('yomitoku'):
                logging.getLogger(name).setLevel(logging.WARNING)
        configs = {}
        if lite.lower() in ('1', 'true', 'yes'):
            # As `yomitoku --lite`
            configs = {
                'ocr': {
                    'text_recognizer': {
                        'model_name': 'parseq-tiny-dynw-v5',
                        'source_downscale': True,
                    }
                }
            }
        self.analyzer = DocumentAnalyzer(configs=configs, device=device, visualize=False)

    def page(self, image):
        import numpy as np

        bgr = np.asarray(image)[:, :, ::-1].copy()
        results, _, _ = self.analyzer(bgr)
        return [
            {
                'quad': [[float(x), float(y)] for x, y in w.points],
                'text': w.content,
                'score': float(w.rec_score),
                'vertical': w.direction == 'vertical',
            }
            for w in results.words
        ]
