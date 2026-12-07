"""ocrmypdf-hybrid: list the engines, and start or stop their servers.

ocrmypdf starts the servers it needs and stops them when it finishes. To
keep models loaded over many runs, start them here first; ocrmypdf then
uses them and leaves them running:

    ocrmypdf-hybrid serve yomitoku sarashina
    for f in *.pdf; do ocrmypdf --ocr-engine hybrid ... "$f" ocr/"$f"; done
    ocrmypdf-hybrid stop yomitoku sarashina
"""

from __future__ import annotations

import argparse
import sys

from ocrmypdf_hybrid.engines import (
    config_path,
    get_engine,
    health,
    load_engines,
    log_file,
    python_for,
    start,
    stop,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='ocrmypdf-hybrid', description=__doc__.splitlines()[0])
    parser.add_argument('--engines', metavar='TOML', help=f"Engine definitions ({config_path()})")
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help="Engines, their environments, and which are running")
    for name in ('serve', 'stop'):
        p = sub.add_parser(name)
        p.add_argument('names', nargs='+', metavar='ENGINE')
    sub.choices['serve'].add_argument('--timeout', type=float, default=600.0)
    args = parser.parse_args(argv)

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
