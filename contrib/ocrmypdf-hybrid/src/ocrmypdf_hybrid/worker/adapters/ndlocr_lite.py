"""NDLOCR-Lite v2: NDL's lightweight OCR, line positions and confidences.

Env: tategaki-ocr (or ndlocr-lite), which has the ``ndlocr-lite`` command.
Runs it once per page, so models load per page (a second or two on the CPU).
Options: device (cpu), command (ndlocr-lite).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

#: NDLOCR LINE types that hold running text; others are page numbers,
#: headers, figure labels and the like
TEXT_TYPES = ('本文', 'タイトル本文', 'キャプション', '頭注', '割注')


class Adapter:
    def __init__(self, device: str = 'cpu', command: str = 'ndlocr-lite'):
        here = Path(sys.executable).parent / command
        self.command = str(here) if here.exists() else shutil.which(command)
        if not self.command:
            raise RuntimeError(f"{command} not found in this environment")
        self.device = device

    def page(self, image):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp, 'page.png'), Path(tmp, 'out')
            image.save(src)
            proc = subprocess.run(
                [self.command, '--sourceimg', str(src), '--output', str(out),
                 '--device', self.device],
                capture_output=True, text=True,
            )
            xml = out / 'page.xml'
            if not xml.exists():
                raise RuntimeError(f"ndlocr-lite failed ({proc.returncode}): {proc.stdout[-500:]}")
            return lines_from_xml(ET.parse(xml).getroot())


def lines_from_xml(root) -> list[dict]:
    """The text lines of NDLOCR XML (NDLOCR-Lite and full NDLOCR share it)."""
    lines = []
    for ln in root.iter('LINE'):
        if ln.get('TYPE') not in TEXT_TYPES or not ln.get('STRING'):
            continue
        x, y, w, h = (int(float(ln.get(k))) for k in ('X', 'Y', 'WIDTH', 'HEIGHT'))
        lines.append({
            'quad': [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            'text': ln.get('STRING'),
            'score': float(ln.get('CONF') or 1.0),
            'vertical': h >= w,
        })
    return lines
