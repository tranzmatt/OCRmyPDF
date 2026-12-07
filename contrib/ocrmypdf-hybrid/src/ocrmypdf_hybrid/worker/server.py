"""Serve one OCR engine to OCRmyPDF over local HTTP.

Runs inside the engine's own environment (conda env, venv), with only the
standard library and the engine's packages: nothing of OCRmyPDF or this
plugin needs installing there. The plugin starts it with that environment's
Python:

    python server.py --adapter yomitoku --port 8731 [--option device=cuda ...]

The engine is loaded once, before the server answers /health, so every
OCRmyPDF worker shares one copy on the GPU. Requests are served one at a
time.

An adapter is a module in adapters/ (or a path) with a class Adapter, built
with the --option values as keyword arguments, that has any of:

    page(image) -> [{"quad": [[x, y] * 4], "text": str, "score": float,
                     "vertical": bool}, ...]
        Text lines with their positions, clockwise from top left, in the
        image's pixels.
    lines(crops, hints) -> [{"text": str, "score": float | None} | None, ...]
        Read line crops; hints[i] holds "vertical", "language", "folded" and
        "readings" (other engines' readings, name -> text) for crops[i].
    page_text(image) -> str
        The page's text in reading order, without positions.

Images are PIL images. Page images are passed by path (the server runs on
the same machine), or inline as base64 (image_data) to a server in a
container; crops as base64 PNG.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

OPS = ('page', 'lines', 'page_text')


def load_adapter(name: str, options: dict[str, str]):
    path = Path(name)
    if path.suffix != '.py':
        path = Path(__file__).parent / 'adapters' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'ocr_adapter_{path.stem}', path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"No adapter at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adapter(**options)


def _image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')


def make_handler(adapter, name: str):
    lock = threading.Lock()
    ops = [op for op in OPS if callable(getattr(adapter, op, None))]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per request is noise
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/health':
                self._send(200, {'adapter': name, 'ops': ops})
            else:
                self._send(404, {'error': 'not found'})

        def do_POST(self):
            op = self.path.strip('/')
            if op not in ops:
                self._send(404, {'error': f"{name} does not do {op}"})
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                req = json.loads(self.rfile.read(length))
                with lock:
                    if op == 'lines':
                        crops = [_image(c) for c in req['crops']]
                        result = adapter.lines(crops, req.get('hints') or [{}] * len(crops))
                    else:
                        if 'image_data' in req:  # sent inline, to a container
                            image = _image(req['image_data'])
                        else:
                            with Image.open(req['image']) as im:
                                image = im.convert('RGB')
                        result = getattr(adapter, op)(image)
                self._send(200, {'result': result})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {'error': f"{type(e).__name__}: {e}"})

    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--option', action='append', default=[], metavar='KEY=VALUE')
    args = parser.parse_args(argv)
    options = dict(o.split('=', 1) for o in args.option)
    print(f"Loading {args.adapter} {options}", flush=True)
    adapter = load_adapter(args.adapter, options)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(adapter, args.adapter))
    print(f"Serving {args.adapter} on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
