"""OCR engines that run in their own environments, served over local HTTP.

Each engine is an adapter (worker/adapters/*.py, or a path to your own) run
by worker/server.py with the Python of the environment that has the
engine's packages, typically a conda env. The plugin starts the servers it
needs before OCR begins, from the main OCRmyPDF process, and stops them
when OCRmyPDF exits; OCRmyPDF's workers only send requests. A server that
is already running (``ocrmypdf-hybrid serve``) is used and left running,
which saves model loading time over many files.

Engines are defined below and in a TOML file, by default
~/.config/ocrmypdf-hybrid/engines.toml ($OCRMYPDF_HYBRID_ENGINES):

    [engines.my-reader]
    env = "my-env"                   # conda env; or python = "/path/to/python"
    adapter = "transformers_vlm"     # or adapter = "/path/to/my_adapter.py"
    port = 8741
    options = { model = "org/model", prompt = "none" }

An entry with the name of a built-in engine changes only the keys it gives.

An engine shipped as a Docker image runs in a container instead, with the
image's own Python (it needs Pillow), on the host's network:

    [engines.ndlocr]
    docker = "ocr-v2-cli-py310:latest"
    docker_args = ["--gpus", "all", "--shm-size=1g"]   # the default
    adapter = "ndlocr_full"
    port = 8737
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import base64
import fcntl
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ocrmypdf.exceptions import BadArgsError, MissingDependencyError

log = logging.getLogger(__name__)

SERVER = Path(__file__).parent / 'worker' / 'server.py'
CONFIG_ENV = 'OCRMYPDF_HYBRID_ENGINES'
DEFAULT_CONFIG = Path.home() / '.config' / 'ocrmypdf-hybrid' / 'engines.toml'
STATE_DIR = Path.home() / '.cache' / 'ocrmypdf-hybrid'


@dataclass(frozen=True)
class Engine:
    name: str
    adapter: str
    port: int
    env: str | None = None
    python: str | None = None
    options: dict[str, str] = field(default_factory=dict)
    host: str = '127.0.0.1'
    #: A Docker image to run the server in, rather than a local Python;
    #: python then names the image's interpreter (python3)
    docker: str | None = None
    docker_args: tuple[str, ...] = ('--gpus', 'all', '--shm-size=1g')
    #: Load models from the Hugging Face cache only (HF_HUB_OFFLINE), unless
    #: OCRMYPDF_HYBRID_ONLINE=1. Off for engines whose loading asks the Hub
    #: for files a model lacks, which offline mode turns into an error.
    offline: bool = True
    #: Fold long vertical lines into side-by-side pieces before this engine
    #: reads them. Off for models that read a tall strip better whole
    #: (GLM-OCR, LightOnOCR); --hybrid-fold never turns it off for all.
    fold: bool = True

    @property
    def container(self) -> str:
        return f'ocrmypdf-hybrid-{self.name}'

    @property
    def url(self) -> str:
        return f'http://{self.host}:{self.port}'


#: Our engine images (docker/build.sh) run as the calling user, so that
#: what they write to the mounted Hugging Face cache is the user's
_AS_USER = ('--gpus', 'all', '--shm-size=1g', '--user', f'{os.getuid()}:{os.getgid()}')

#: Engines known without a config file. env names are conda envs as set up
#: by tategaki-ocr (setup.sh); override them in engines.toml.
BUILTIN: dict[str, Engine] = {
    e.name: e
    for e in (
        # YomiToku asks the Hub for a config.json its models lack: offline,
        # that is an error rather than a 404
        # Docker image when built (docker/build.sh), else the conda env
        Engine('yomitoku', 'yomitoku', 8731, env='tategaki-ocr', offline=False,
               docker='ocrmypdf-hybrid/yomitoku', docker_args=_AS_USER),
        Engine('ndlocr-lite', 'ndlocr_lite', 8732, env='tategaki-ocr'),
        Engine('sarashina', 'sarashina', 8733, env='tategaki-sarashina',
               docker='ocrmypdf-hybrid/sarashina', docker_args=_AS_USER),
        # The one vision model that read page05's lines as well as YomiToku
        # (14 of 15): a re-reader. Trained without a prompt; reads a tall
        # column better whole than folded.
        Engine(
            'lightonocr-3',
            'transformers_vlm',
            8735,
            env='tategaki-ocr',
            docker='ocrmypdf-hybrid/lightonocr',
            docker_args=_AS_USER,
            options={'model': 'lightonai/LightOnOCR-3-4B', 'prompt': 'none'},
            fold=False,
        ),
        # PaddleOCR-VL-1.6: whole pages (page_text) or line crops, ~2 GB
        Engine(
            'paddleocr-vl',
            'transformers_vlm',
            8738,
            env='tategaki-ocr',
            docker='ocrmypdf-hybrid/paddleocr-vl',
            docker_args=_AS_USER,
            options={'model': 'PaddlePaddle/PaddleOCR-VL-1.6', 'prompt': 'OCR:'},
            fold=False,
        ),
        # Whole-page readers (page_text) in two steps, layout then blocks
        Engine('mineru-pro', 'mineru', 8739, env='nihongo-ocr-mineru',
               docker='ocrmypdf-hybrid/mineru', docker_args=_AS_USER),
        Engine('ovisocr', 'ovis', 8742, env='tategaki-ocr',
               docker='ocrmypdf-hybrid/ovisocr', docker_args=_AS_USER),
        # OCRia-1, Q8_0 GGUF through llama-server: no conda env, image only
        Engine('ocria', 'ocria', 8743, docker='ocrmypdf-hybrid/ocria', docker_args=_AS_USER),
        Engine('teleocr', 'teleocr', 8740, env='nihongo-ocr-mineru',
               docker='ocrmypdf-hybrid/teleocr', docker_args=_AS_USER),
        # Full NDLOCR v2, image built from ndl-lab/ndlocr_cli as tategaki-ocr does
        Engine('ndlocr', 'ndlocr_full', 8737, docker='ocr-v2-cli-py310:latest'),
    )
}


def config_path(path: str | os.PathLike | None = None) -> Path:
    return Path(path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG)


def load_engines(path: str | os.PathLike | None = None) -> dict[str, Engine]:
    engines = dict(BUILTIN)
    file = config_path(path)
    if not file.exists():
        return _fall_back_to_envs(engines)
    with file.open('rb') as f:
        table = tomllib.load(f).get('engines', {})
    for name, entry in table.items():
        keys = {k: v for k, v in entry.items() if k in Engine.__dataclass_fields__}
        if 'options' in keys:
            keys['options'] = {k: str(v) for k, v in keys['options'].items()}
        if 'docker_args' in keys:
            keys['docker_args'] = tuple(str(a) for a in keys['docker_args'])
        # Naming an env or a python chooses it over a built-in's image
        if ('env' in keys or 'python' in keys) and 'docker' not in keys:
            keys['docker'] = None
        if name in engines:
            engines[name] = replace(engines[name], **keys)
        else:
            if 'adapter' not in keys or 'port' not in keys:
                raise BadArgsError(f"{file}: engine {name} needs adapter and port")
            engines[name] = Engine(name=name, **keys)
    return _fall_back_to_envs(engines)


def _fall_back_to_envs(engines: dict[str, Engine]) -> dict[str, Engine]:
    """An engine with both an image and an env uses the image if it has
    been built, and the env otherwise."""
    return {
        name: (replace(e, docker=None)
               if e.docker and (e.env or e.python) and not _image_exists(e.docker) else e)
        for name, e in engines.items()
    }


@functools.cache
def _image_exists(image: str) -> bool:
    if not shutil.which('docker'):
        return False
    return subprocess.run(['docker', 'image', 'inspect', image],
                          capture_output=True, check=False).returncode == 0


def get_engine(name: str, config: str | os.PathLike | None = None) -> Engine:
    engines = load_engines(config)
    if name not in engines:
        raise BadArgsError(
            f"Unknown engine {name!r}; known: {', '.join(sorted(engines))}. "
            f"Define others in {config_path(config)}."
        )
    return engines[name]


# --------------------------------------------------------------------------
# Talking to a server


class EngineError(RuntimeError):
    pass


def health(engine: Engine, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(f'{engine.url}/health', timeout=timeout) as r:
            return json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def page_request(engine: Engine, image: str | os.PathLike) -> dict:
    """How to hand a page image to an engine: by path, or inline to a
    container, which cannot see OCRmyPDF's temporary files."""
    if engine.docker:
        return {'image_data': base64.b64encode(Path(image).read_bytes()).decode('ascii')}
    return {'image': str(image)}


@contextlib.contextmanager
def _turn(engine: Engine):
    """Wait for the engine's server to be free. A server reads one request
    at a time, while OCRmyPDF's workers send pages at once: queued behind
    the lock here rather than in the server, a request's timeout counts only
    its own work. The lock is a file's, so it holds across worker processes."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    port = engine.url.rsplit(':', 1)[-1].strip('/')
    with open(STATE_DIR / f'{engine.name}-{port}.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def call(engine: Engine, op: str, payload: dict, timeout: float = 600.0) -> Any:
    with _turn(engine):
        return _call(engine, op, payload, timeout)


def _call(engine: Engine, op: str, payload: dict, timeout: float) -> Any:
    request = urllib.request.Request(
        f'{engine.url}/{op}',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.load(r)['result']
    except urllib.error.HTTPError as e:
        try:
            detail = json.load(e).get('error', '')
        except ValueError:
            detail = ''
        raise EngineError(f"{engine.name} {op}: HTTP {e.code} {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise EngineError(f"{engine.name} {op}: {e}") from e


# --------------------------------------------------------------------------
# Starting and stopping servers


def _conda_base() -> Path | None:
    exe = os.environ.get('CONDA_EXE')
    if exe:
        return Path(exe).resolve().parents[1]
    for guess in ('anaconda3', 'miniconda3', 'miniforge3', 'mambaforge'):
        if (Path.home() / guess / 'envs').is_dir():
            return Path.home() / guess
    return None


def python_for(engine: Engine) -> Path:
    if engine.docker:
        raise ValueError(f"{engine.name} runs in Docker image {engine.docker}")
    if engine.python:
        return Path(engine.python)
    if engine.env is None:
        return Path(sys.executable)
    candidates = []
    base = _conda_base()
    if base is not None:
        candidates.append(base / 'envs' / engine.env / 'bin' / 'python')
    if Path(engine.env).is_absolute():
        candidates.insert(0, Path(engine.env) / 'bin' / 'python')
    for c in candidates:
        if c.exists():
            return c
    raise MissingDependencyError(
        f"No Python for engine {engine.name}: conda env {engine.env!r} not found. "
        f"Set env or python for it in {config_path()}."
    )


def _pid_file(engine: Engine) -> Path:
    return STATE_DIR / 'run' / f'{engine.name}.pid'


def log_file(engine: Engine) -> Path:
    return STATE_DIR / 'logs' / f'{engine.name}.log'


def _server_args(engine: Engine, server: str, adapter: str) -> list[str]:
    cmd = [server, '--adapter', adapter, '--port', str(engine.port), '--host', engine.host]
    for k, v in engine.options.items():
        cmd += ['--option', f'{k}={v}']
    return cmd


def _online(engine: Engine) -> bool:
    return not engine.offline or os.environ.get('OCRMYPDF_HYBRID_ONLINE') == '1'


def _hf_cache() -> Path:
    if os.environ.get('HF_HOME'):
        return Path(os.environ['HF_HOME'])
    return Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'huggingface'


def _docker_command(engine: Engine) -> list[str]:
    """docker run for an engine's server: the worker directory mounted
    read-only, the host's Hugging Face cache too (read-only and offline,
    unless OCRMYPDF_HYBRID_ONLINE=1), the host's network, and --init so the
    server stops on SIGTERM."""
    if not shutil.which('docker'):
        raise MissingDependencyError(f"Engine {engine.name} needs docker, not found")
    inside = '/opt/ocrmypdf-hybrid'
    mounts = ['-v', f'{SERVER.parent}:{inside}:ro']
    hf = _hf_cache()
    if hf.is_dir():
        mounts += ['-v', f'{hf}:/opt/hf-cache{"" if _online(engine) else ":ro"}',
                   '-e', 'HF_HOME=/opt/hf-cache']
    if not _online(engine):
        mounts += ['-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1']
    adapter = engine.adapter
    if adapter.endswith('.py'):  # an adapter of your own: mount its directory
        mounts += ['-v', f'{Path(adapter).resolve().parent}:{inside}-adapter:ro']
        adapter = f'{inside}-adapter/{Path(adapter).name}'
    return [
        'docker', 'run', '--rm', '--init', '--name', engine.container,
        '--network', 'host', '-e', 'PYTHONUNBUFFERED=1', *mounts,
        *engine.docker_args, '--entrypoint', engine.python or 'python3',
        engine.docker, *_server_args(engine, f'{inside}/server.py', adapter),
    ]


def _remove_container(engine: Engine) -> None:
    """Remove a container of the engine's name left by a crash."""
    subprocess.run(['docker', 'rm', '-f', engine.container],
                   capture_output=True, check=False)


def _stop_container(engine: Engine) -> None:
    # Started with --rm: once stopped, Docker removes it
    subprocess.run(['docker', 'stop', engine.container],
                   capture_output=True, check=False)


def start(engine: Engine, timeout: float = 600.0) -> subprocess.Popen:
    """Start an engine's server and wait until its model is loaded."""
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    env.pop('PYTHONPATH', None)
    # Models are downloaded beforehand (hf download, ollama pull): load them
    # from the cache, never fetch at OCR time. OCRMYPDF_HYBRID_ONLINE=1 allows it.
    if not _online(engine):
        env.setdefault('HF_HUB_OFFLINE', '1')
        env.setdefault('TRANSFORMERS_OFFLINE', '1')
    if engine.docker:
        cmd = _docker_command(engine)
        _remove_container(engine)  # left over from a crash
        where = f"Docker image {engine.docker}"
    else:
        python = python_for(engine)
        cmd = [str(python), *_server_args(engine, str(SERVER), engine.adapter)]
        # What `conda activate` would set that matters to CUDA libraries
        prefix = python.parent.parent
        env['CONDA_PREFIX'] = str(prefix)
        env['PATH'] = f"{python.parent}{os.pathsep}{env.get('PATH', '')}"
        where = prefix.name
    logf = log_file(engine)
    logf.parent.mkdir(parents=True, exist_ok=True)
    _pid_file(engine).parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Starting {engine.name} in {where} (log: {logf})")
    with logf.open('w') as out:
        proc = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, env=env,
            start_new_session=True, cwd=str(STATE_DIR),
        )
    _pid_file(engine).write_text(str(proc.pid))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = logf.read_text(errors='replace')[-2000:]
            raise MissingDependencyError(
                f"Engine {engine.name} failed to start (exit {proc.returncode}):\n{tail}"
            )
        if health(engine, timeout=1.0):
            return proc
        time.sleep(0.5)
    stop_pid(proc.pid)
    if engine.docker:
        _remove_container(engine)
    raise MissingDependencyError(
        f"Engine {engine.name} did not start within {timeout:.0f}s; see {logf}"
    )


def stop_pid(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def stop(engine: Engine) -> bool:
    """Stop a server started by this plugin; True if one was running."""
    pid_file = _pid_file(engine)
    if not pid_file.exists():
        return False
    pid = int(pid_file.read_text())
    pid_file.unlink()
    if engine.docker:
        _stop_container(engine)
    stop_pid(pid)
    return True


_started: list[Engine] = []
_owner_pid = os.getpid()


def _stop_started() -> None:
    # Forked workers inherit this handler; only the process that started the
    # servers stops them
    if os.getpid() != _owner_pid:
        return
    for engine in _started:
        stop(engine)
    _started.clear()


def ensure_running(engines: list[Engine], *, timeout: float, keep: bool) -> None:
    """Start any of the engines whose server is not running.

    Servers this call starts are stopped when the process exits, unless keep.
    """
    global _owner_pid
    for engine in engines:
        info = health(engine)
        if info is not None:
            if info.get('adapter') != engine.adapter:
                raise BadArgsError(
                    f"Port {engine.port} serves {info.get('adapter')}, not "
                    f"{engine.name}'s {engine.adapter}; change one of their ports."
                )
            continue
        start(engine, timeout)
        if not keep:
            if not _started:
                _owner_pid = os.getpid()
                atexit.register(_stop_started)
            _started.append(engine)
