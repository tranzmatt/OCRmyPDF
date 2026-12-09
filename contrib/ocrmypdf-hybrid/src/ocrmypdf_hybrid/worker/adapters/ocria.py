"""OCRia-1 (llamaindex/OCRia-1-GGUF): whole pages, through llama.cpp's
llama-server, which this adapter starts beside itself (the
ocrmypdf-hybrid/ocria image has both).

Env: the ocrmypdf-hybrid/ocria image (llama.cpp server-cuda, plus Pillow).
The files come from the Hugging Face cache, downloaded beforehand:

    hf download llamaindex/OCRia-1-GGUF OCRia-1-Q8_0.gguf mmproj-OCRia-1-f16.gguf prompt.txt

Options: repo (llamaindex/OCRia-1-GGUF), quant (Q8_0), ctx (32768),
max_tokens (24576), max_time (480: seconds for one page, under the
client's 600 s timeout), max_pixels (8.5 MP: a letter page at 300 DPI, as
the GGUF card advises), llama_port (18743, the host's: containers run on
the host network), llama_server
(/app/llama-server), llama_args (more llama-server arguments, space
separated).

The model is asked as its card says: prompt.txt as the system message, the
page image alone as the user's, greedy, thinking off. It answers in
Markdown with HTML tables and tags of its own (page header and footer,
image markers); these become plain lines here. Generation is streamed, and
stopped at a loop, a count or max_time, as for OvisOCR3.
"""

from __future__ import annotations

import atexit
import base64
import html
import importlib.util
import io
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def _ovis():
    """The loop guard and tidy() of the ovis adapter (no torch at import)."""
    path = Path(__file__).with_name('ovis.py')
    spec = importlib.util.spec_from_file_location('ocr_adapter_ovis_guard', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_guard = _ovis()
tidy, counting = _guard.tidy, _guard.counting

#: Loops are looked for in characters here (the stream gives text, not
#: tokens): a run of up to LOOP_PERIOD characters, repeated, over LOOP_SPAN
LOOP_PERIOD, LOOP_SPAN, LOOP_REPEATS = 800, 384, 3


def looping(text: str) -> bool:
    return _guard.looping(text, LOOP_PERIOD, LOOP_SPAN, LOOP_REPEATS)


_FENCE_RE = re.compile(r'```markdown\n(.*?)(?:\n```|$)', re.S)
_MERMAID_RE = re.compile(r'```mermaid\n.*?(?:\n```|$)', re.S)
_IMAGE_RE = re.compile(r'!\[[^\]\n]*\]')
_TABLE_RE = re.compile(r'<table\b.*?(?:</table>|$)', re.S | re.I)
_ROW_RE = re.compile(r'<tr\b[^>]*>(.*?)(?:</tr>|(?=<tr\b)|$)', re.S | re.I)
_CELL_RE = re.compile(r'<t[hd]\b[^>]*>(.*?)(?:</t[hd]>|(?=<t[hd]\b)|$)', re.S | re.I)
_BREAK_RE = re.compile(r'<br\s*/?>', re.I)
_TAG_RE = re.compile(r'</?[a-z_]+\b[^>]*>', re.I)
_HEADING_RE = re.compile(r'^[ \t]{0,3}#{1,6}[ \t]+', re.M)
_BULLET_RE = re.compile(r'^([ \t]*)(?:\\\*|[*+-])[ \t]+', re.M)
_QUOTE_RE = re.compile(r'^[ \t]*>[ \t]?', re.M)
_STRONG_RE = re.compile(r'\*\*(.+?)\*\*|__(.+?)__', re.S)
_EM_RE = re.compile(r'(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])')
_STRIKE_RE = re.compile(r'~~\s*(.+?)\s*~~', re.S)
_MATH_RE = re.compile(r'\$\$?([^$]+?)\$\$?')
_ESCAPE_RE = re.compile(r'\\([\\`*_{}\[\]()#+\-.!|$~>])')


def _cells(row: str) -> list[str]:
    return [' '.join(_TAG_RE.sub(' ', _BREAK_RE.sub(' ', c)).split())
            for c in _CELL_RE.findall(row)]


def _table(m: re.Match) -> str:
    rows = [_cells(r) for r in _ROW_RE.findall(m.group(0))]
    return '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows if any(r)) + '\n'


def plain(answer: str) -> str:
    """OCRia's Markdown answer as the page's plain text, one printed line or
    table row per line."""
    m = _FENCE_RE.search(answer)
    text = m.group(1) if m else answer
    text = _MERMAID_RE.sub('', text)
    text = _IMAGE_RE.sub('', text)
    text = _TABLE_RE.sub(_table, text)
    text = _BREAK_RE.sub('\n', text)
    text = _TAG_RE.sub('', text)
    text = _HEADING_RE.sub('', text)
    text = _QUOTE_RE.sub('', text)
    text = _BULLET_RE.sub(r'\1', text)
    text = _STRONG_RE.sub(lambda m: m.group(1) or m.group(2), text)
    text = _EM_RE.sub(r'\1', text)
    text = _STRIKE_RE.sub(r'\1', text)
    text = _MATH_RE.sub(r'\1', text)
    text = _ESCAPE_RE.sub(r'\1', text)
    text = html.unescape(text)
    return re.sub(r'[ \t]+\n', '\n', text)


def _snapshot(repo: str) -> Path:
    hub = Path(os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface') / 'hub'
    snaps = sorted((hub / f"models--{repo.replace('/', '--')}" / 'snapshots').glob('*'),
                   key=lambda p: p.stat().st_mtime)
    if Path(repo).is_dir():
        return Path(repo)
    if not snaps:
        raise SystemExit(f"{repo} is not in {hub}: hf download it first")
    return snaps[-1]


class Adapter:
    def __init__(self, repo: str = 'llamaindex/OCRia-1-GGUF', quant: str = 'Q8_0',
                 ctx: str = '32768', max_tokens: str = '24576', max_time: str = '480',
                 max_pixels: str = str(8_500_000), llama_port: str = '18743',
                 llama_server: str = '/app/llama-server', llama_args: str = ''):
        root = _snapshot(repo)
        model = next(root.glob(f'*-{quant}.gguf'), None)
        mmproj = next(root.glob('mmproj-*.gguf'), None)
        if model is None or mmproj is None:
            raise SystemExit(f"No *-{quant}.gguf and mmproj-*.gguf in {root}")
        self.prompt = (root / 'prompt.txt').read_text(encoding='utf-8')
        self.max_tokens = int(max_tokens)
        self.max_time = float(max_time)
        self.max_pixels = int(max_pixels)
        self.url = f'http://127.0.0.1:{llama_port}'
        cmd = [llama_server, '-m', str(model), '--mmproj', str(mmproj), '--jinja',
               '-c', ctx, '-fa', 'on', '-ngl', '999', '--host', '127.0.0.1',
               '--port', llama_port, '--parallel', '1',
               # llama.cpp caps an image at 2,116 tokens unless told: a quarter
               # of a 300 DPI page. max_pixels / 32**2 (the merged patch)
               '--image-max-tokens', str(self.max_pixels // 1024 + 1),
               *llama_args.split()]
        print(' '.join(cmd), flush=True)
        self.server = subprocess.Popen(cmd)
        atexit.register(self.server.terminate)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                raise SystemExit(f"llama-server exited ({self.server.returncode})")
            try:
                with urllib.request.urlopen(f'{self.url}/health', timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)
        raise SystemExit("llama-server did not start within 600 s")

    def _png(self, image) -> str:
        image = image.convert('RGB')
        scale = min(1.0, (self.max_pixels / (image.width * image.height)) ** 0.5)
        if scale < 1:
            from PIL import Image
            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                 Image.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode('ascii')

    def ask(self, image) -> str:
        """The model's raw answer for a page, cut short at a loop, a count or
        max_time."""
        body = {
            'messages': [
                {'role': 'system', 'content': self.prompt},
                {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {
                    'url': f'data:image/png;base64,{self._png(image)}'}}]},
            ],
            'temperature': 0.0,
            'max_tokens': self.max_tokens,
            'stream': True,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        request = urllib.request.Request(
            f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
        parts: list[str] = []
        start = time.monotonic()
        checked = 0
        # Closing the connection early stops llama-server's generation
        with urllib.request.urlopen(request, timeout=self.max_time + 60) as r:
            for raw in r:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                choice = (json.loads(data).get('choices') or [{}])[0]
                parts.append((choice.get('delta') or {}).get('content') or '')
                if len(parts) - checked >= 32:
                    checked = len(parts)
                    text = ''.join(parts)
                    tail = text[-LOOP_PERIOD * LOOP_REPEATS:]
                    if looping(tail) or counting(text[-4000:]):
                        print(f"Stopped a loop after {len(text)} characters", flush=True)
                        break
                    if time.monotonic() - start > self.max_time:
                        print(f"Stopped at max_time after {len(text)} characters", flush=True)
                        break
        return ''.join(parts)

    def page_text(self, image) -> str:
        return tidy(plain(self.ask(image)))
