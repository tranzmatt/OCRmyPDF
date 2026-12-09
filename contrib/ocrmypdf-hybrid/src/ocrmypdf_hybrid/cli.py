"""ocrmypdf-hybrid: OCR books with the engines, build their images, and
manage their servers.

    ocrmypdf-hybrid ocr book.pdf                  # OCRia-1: book-ocria.pdf + .txt
    ocrmypdf-hybrid ocr -e sarashina a.pdf b.pdf  # Japanese; model loaded once
    ocrmypdf-hybrid build ocria                   # Docker images (docker/build.sh)
    ocrmypdf-hybrid doctor                        # images, models, GPU

ocrmypdf starts the servers it needs and stops them when it finishes. To
keep models loaded over many runs, start them here first; ocrmypdf then
uses them and leaves them running:

    ocrmypdf-hybrid serve yomitoku sarashina
    for f in *.pdf; do ocrmypdf --ocr-engine hybrid ... "$f" ocr/"$f"; done
    ocrmypdf-hybrid stop yomitoku sarashina
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ocrmypdf_hybrid.engines import (
    _image_exists,
    config_path,
    ensure_running,
    get_engine,
    health,
    load_engines,
    log_file,
    python_for,
    start,
    stop,
)
from ocrmypdf_hybrid.plugin import DIRECT, ENGINE, HybridOptions, _served

#: The language each --ocr-engine preset reads
LANGUAGE = {'yomitoku': 'jpn', 'ndlocr': 'jpn', 'ndlocr-lite': 'jpn', 'sarashina': 'jpn',
            'ovisocr': 'eng', 'ocria': 'eng'}
#: docker/ of a source checkout (an editable install), with build.sh
DOCKER_DIR = Path(__file__).resolve().parents[2] / 'docker'


def ocr_command(inp: Path, out: Path, engine: str, language: str, sidecar: bool,
                extra: list[str]) -> list[str]:
    """The ocrmypdf command line for one book."""
    cmd = [sys.executable, '-m', 'ocrmypdf', '-l', language, '--ocr-engine', engine]
    if engine in DIRECT or engine == ENGINE:
        cmd += ['--pdf-renderer', 'fpdf2']
    # Scans run through Acrobat's image conversion carry an empty structure
    # tree, which ocrmypdf otherwise takes for a born-digital PDF and refuses
    cmd += ['--tagged-pdf-mode', 'ignore']
    if sidecar:
        cmd += ['--sidecar', str(out.with_suffix('.txt'))]
    return [*cmd, *extra, str(inp), str(out)]


def run_ocr(args) -> int:
    """Each input to <stem>-<engine>.pdf (and .txt) beside it, one at a time,
    with the engine's servers started once for all of them."""
    if args.output and len(args.inputs) > 1:
        raise SystemExit("-o names one output: give one input")
    language = args.language or LANGUAGE.get(args.engine, 'eng')
    jobs = []
    for inp in map(Path, args.inputs):
        if not inp.is_file():
            raise SystemExit(f"{inp}: no such file")
        out = Path(args.output) if args.output else inp.with_name(f"{inp.stem}-{args.engine}.pdf")
        if out.exists() and not args.force:
            raise SystemExit(f"{out} exists (--force to replace it)")
        jobs.append((inp, out))
    if args.engine in DIRECT and not args.dry_run:
        served = _served(HybridOptions(**DIRECT[args.engine]))
        ensure_running([get_engine(n, args.engines) for n in served],
                       timeout=600.0, keep=args.keep_servers)
    env = dict(os.environ)
    if args.engines:
        env['OCRMYPDF_HYBRID_ENGINES'] = args.engines
    status = 0
    for n, (inp, out) in enumerate(jobs, 1):
        cmd = ocr_command(inp, out, args.engine, language, not args.no_sidecar, args.extra)
        print(f"[{n}/{len(jobs)}] {inp.name} -> {out.name}", flush=True)
        if args.dry_run:
            print('  ' + ' '.join(cmd))
            continue
        rc = subprocess.run(cmd, env=env, check=False).returncode
        if rc:
            print(f"  ocrmypdf exited with {rc}", file=sys.stderr)
            status = rc
    return status


def run_build(args) -> int:
    script = DOCKER_DIR / 'build.sh'
    if not script.is_file():
        raise SystemExit(f"No {script}: build needs the source checkout (an editable install)")
    return subprocess.run(['sh', str(script), *args.names], check=False).returncode


def _model_cached(model: str) -> bool | None:
    if Path(model).is_dir():
        return True
    if '/' not in model:
        return None
    hub = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface')) / 'hub'
    return any((hub / f"models--{model.replace('/', '--')}" / 'snapshots').glob('*/'))


def run_doctor(args) -> int:
    ok = True
    for tool in ('docker', 'nvidia-smi', 'tesseract'):
        print(f"{tool:14} {shutil.which(tool) or 'not found'}")
    if shutil.which('nvidia-smi'):
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total',
                              '--format=csv,noheader'], capture_output=True, text=True)
        print(f"{'GPU':14} {gpu.stdout.strip() or gpu.stderr.strip()}")
    print(f"{'build files':14} {DOCKER_DIR if DOCKER_DIR.is_dir() else 'none (not a source checkout)'}")
    print()
    for e in load_engines(args.engines).values():
        notes = []
        built = bool(e.docker) and _image_exists(e.docker)
        if e.docker:
            notes.append(f"image {e.docker}: {'built' if built else 'NOT BUILT'}")
        # With its image built, an engine runs there; its conda env is unused
        if e.env and not built:
            try:
                python_for(e)
                notes.append(f"env {e.env}: ok")
            except Exception:
                notes.append(f"env {e.env}: MISSING")
                ok = False
        model = (e.options or {}).get('model')
        if model:
            cached = _model_cached(model)
            if cached is not None:
                notes.append(f"model {model}: {'cached' if cached else 'NOT DOWNLOADED'}")
        if health(e):
            notes.append('running')
        print(f"{e.name:14} " + '; '.join(notes))
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='ocrmypdf-hybrid', description=__doc__.splitlines()[0])
    parser.add_argument('--engines', metavar='TOML', help=f"Engine definitions ({config_path()})")
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help="Engines, their environments, and which are running")
    o = sub.add_parser('ocr', help="OCR PDFs with an engine, output beside each",
                       description=run_ocr.__doc__)
    o.add_argument('inputs', nargs='+', metavar='INPUT')
    o.add_argument('-e', '--engine', default='ocria',
                   help="An --ocr-engine name (ocria, ovisocr: English; sarashina, yomitoku: Japanese)")
    o.add_argument('-l', '--language', help="ocrmypdf -l (default: the engine's)")
    o.add_argument('-o', '--output', help="Output PDF, for one input")
    o.add_argument('--no-sidecar', action='store_true', help="No .txt beside the PDF")
    o.add_argument('--force', action='store_true', help="Replace outputs that exist")
    o.add_argument('--keep-servers', action='store_true',
                   help="Leave the engine servers running afterwards")
    o.add_argument('-n', '--dry-run', action='store_true', help="Print the commands only")
    o.epilog = "More ocrmypdf options go after --: ocr book.pdf -- --jobs 2"
    b = sub.add_parser('build', help="Build the engines' Docker images (all by default)")
    b.add_argument('names', nargs='*', metavar='IMAGE')
    sub.add_parser('doctor', help="Check tools, images, models and the GPU")
    for name in ('serve', 'stop'):
        p = sub.add_parser(name)
        p.add_argument('names', nargs='+', metavar='ENGINE')
    sub.choices['serve'].add_argument('--timeout', type=float, default=600.0)
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    args = parser.parse_args(argv)

    if args.command == 'ocr':
        args.extra = extra
        return run_ocr(args)
    if args.command == 'build':
        return run_build(args)
    if args.command == 'doctor':
        return run_doctor(args)
    if args.command == 'list':
        for e in load_engines(args.engines).values():
            info = health(e)
            state = f"running: {', '.join(info.get('ops', []))}" if info else 'stopped'
            try:
                where = f"docker {e.docker}" if e.docker else str(python_for(e).parent.parent)
            except Exception as ex:  # an env that is missing
                where = f"MISSING ({ex.__class__.__name__})"
            print(f"{e.name:14} {e.adapter:17} :{e.port}  {state:28} {where}")
        return 0

    status = 0
    for name in args.names:
        engine = get_engine(name, args.engines)
        if args.command == 'serve':
            if health(engine):
                print(f"{name}: already running")
                continue
            try:
                start(engine, args.timeout)
                print(f"{name}: running on {engine.url} (log: {log_file(engine)})")
            except Exception as ex:
                print(f"{name}: {ex}", file=sys.stderr)
                status = 1
        else:
            print(f"{name}: {'stopped' if stop(engine) else 'not started by ocrmypdf-hybrid'}")
    return status


if __name__ == '__main__':
    sys.exit(main())
