# ocrmypdf-hybrid

OCR engines for OCRmyPDF beyond Tesseract and RapidOCR, chosen for Japanese
books. Each is a new `--ocr-engine` choice:

| `--ocr-engine` | Lines and positions | Text | GPU |
|---|---|---|---|
| `yomitoku` | YomiToku | YomiToku | ~2.5 GB |
| `ndlocr` | full NDLOCR (Docker) | NDLOCR | ~3.5 GB at peak |
| `ndlocr-lite` | NDLOCR-Lite | NDLOCR-Lite | none (CPU) |
| `sarashina` | NDLOCR-Lite (CPU) | Sarashina's reading of the page, split into the lines | ~8 GB |

```bash
ocrmypdf -l jpn --ocr-engine yomitoku in.pdf out.pdf
```

Each drops furigana from the text layer (`-l jpn`), puts Japanese
punctuation in print form (`――`, full-width `！？`), and orders vertical
pages right to left with paragraphs joined across columns, so the text
copies and searches in reading order. Each puts one model on the GPU, in its
own conda env or Docker container, for the run, and stops it at the end.

On a scanned light-novel page (`nihongo-ocr/Examples/page05.jpg`, vertical
text with furigana), against what is printed:

| Engine | Misreadings | Time (incl. model load) |
|---|---|---|
| `yomitoku` | the ―― before エデン left out | 12 s |
| `ndlocr-lite` | the page number and a repeated heading left out | 15 s |
| `ndlocr` | プロローグ as プフロローグ, 豊饒 as 豊饉; the page number and a heading left out | 19 s |
| `sarashina` | としたら as としたなら, a ち added after the page's last word; heading lines merged | 30 s |
| `rapidocr` (built in) | most punctuation dropped, furigana kept, columns out of order | 11 s |

One page is not a benchmark: try them on your own books.

## Install

From a checkout of OCRmyPDF with this directory in it (`contrib/`), as one
uv tool: `ocrmypdf` with the plugin, and the `ocrmypdf-hybrid` command.
Both are editable, so a `git pull` takes effect without reinstalling:

```bash
cd OCRmyPDF   # the checkout
uv tool install --force --python 3.12 --editable . \
    --with-editable contrib/ocrmypdf-hybrid --with-executables-from ocrmypdf-hybrid
ocrmypdf-hybrid build      # the engines' Docker images (see "In Docker")
ocrmypdf-hybrid doctor     # tools, GPU, images, models
```

`uv tool install --force ocrmypdf` goes back to OCRmyPDF from PyPI alone.

## Quick use: `ocrmypdf-hybrid ocr`

The flags each engine wants, each output beside its input, and the engine's
model loaded once for all the inputs:

```bash
ocrmypdf-hybrid ocr book.pdf                    # OCRia-1 -> book-ocria.pdf, book-ocria.txt
ocrmypdf-hybrid ocr *.pdf                       # one after another
ocrmypdf-hybrid ocr -e sarashina vol1.pdf       # -l jpn follows the engine
ocrmypdf-hybrid ocr -e yomitoku page.png -- --image-dpi 300   # more ocrmypdf options after --
ocrmypdf-hybrid ocr -n book.pdf                 # print the ocrmypdf command only
```

It adds `--pdf-renderer fpdf2`, a `.txt` sidecar (`--no-sidecar` to skip
it) and `--tagged-pdf-mode ignore`: scans run through Acrobat's image
conversion carry an empty structure tree, which `ocrmypdf` otherwise takes
for a born-digital PDF and refuses. An output that exists is kept unless
`--force`.

## English: `--ocr-engine ovisocr`

```bash
ocrmypdf -l eng --ocr-engine ovisocr in.pdf out.pdf
```

RapidOCR (built in) finds the lines and their positions; each line then
takes its text from OvisOCR3's reading of the whole page, aligned letter by
letter, with the spaces between words. A line whose share is too unlike its
own reading keeps its own. A word broken across lines keeps its hyphen, and
a drop cap or bullet RapidOCR missed goes to the line it starts.

On five pages of a poorly scanned 1990s game sourcebook (150 dpi; display
type, white on black, stat tables, text over art), character errors in the
PDF's text layer against a hand transcription of ~5,100 characters:

| `--ocr-engine` | Errors | Time per page |
|---|---|---|
| `tesseract` | 9.4% | ~3 s |
| `rapidocr` | 0.7% | ~13 s |
| `ovisocr` | 0.5% | ~45 s (RTX 3060) |

OvisOCR3's own page text scored 0.3%. What the text layer loses: RapidOCR
reads a three-column contents page across the columns, and lines whose order
differs that much from OvisOCR3's keep RapidOCR's text; and OvisOCR3
misreads some display type (B as D) that RapidOCR read right.

The whole 130-page book took 88 minutes (~41 s/page), every page with
text, and the five pages scored as above. On a dense stat table OvisOCR3
can loop on a table's `|---|` separator; the adapter stops it once the
output repeats and cuts the repeats, and the table's lines keep RapidOCR's
text. A page OvisOCR3 still fails on keeps RapidOCR's text, with a warning.

### `--ocr-engine ocria`

The same, with OCRia-1 (LlamaIndex, 4B) reading the pages: the Q8_0 GGUF
through llama.cpp, ~7 GB of VRAM. Its own page text scored 0.1% on the five
pages (OvisOCR3: 0.3%). On the book's 168-page companion rulebook it took
73 minutes (~26 s/page) with no loops and no failed pages; OvisOCR3 took
2 h 35 min there, and four pages failed (stat tables, counting). Where the two
differ, OCRia-1 is usually the one right (asphyxiation, ROLEPLAYING), and
OvisOCR3 at times writes a plausible sentence of its own over a blurred one.
Download its files first:

```bash
hf download llamaindex/OCRia-1-GGUF OCRia-1-Q8_0.gguf mmproj-OCRia-1-f16.gguf prompt.txt
ocrmypdf-hybrid build ocria
ocrmypdf-hybrid ocr -e ocria book.pdf           # -> book-ocria.pdf, book-ocria.txt
```

Its licence allows personal use, research and companies under $2M a year;
not a product competing with LlamaParse.

## Combining engines: `--ocr-engine hybrid`

`hybrid` combines engines the way [tategaki-ocr](../../../../Nihongo/tategaki-ocr)
does (the engines above are presets of it; any `--hybrid-*` option changes
one):

1. **Detect**: one engine finds the text lines and reads them: RapidOCR
   (built in), YomiToku, NDLOCR or NDLOCR-Lite.
2. **Drop furigana** (`-l jpn`), and normalize Japanese print conventions
   (`――` for `|`/`ー`, full-width `！？`).
3. **Cross-check**: other engines' readings of each line, from their own line
   positions (NDLOCR, NDLOCR-Lite) or their page text (Sarashina).
4. **Re-read** the doubtful lines (scored low and unconfirmed, or read
   differently by a cross-check) with a line reader: LightOnOCR-3, or a
   vision model in Ollama.
5. **Accept** a new reading only if it passes `accept.py` (below).
6. **Order** vertical pages right to left, with paragraphs rebuilt across
   columns, so the PDF's text layer copies and searches in reading order.

OCRmyPDF itself is not modified. The plugin subclasses the built-in
`RapidOcrEngine` (whose orientation and deskew detection it keeps), registers
through the `ocrmypdf` entry point, and adds `hybrid` to `--ocr-engine`.

## Engines in their own environments

YomiToku, NDLOCR-Lite, Sarashina and LightOnOCR-3 pin
conflicting torch and transformers versions, so each runs in its own conda
env, as a small server (`worker/server.py`) that keeps the model loaded. The
server needs only the standard library, Pillow and the engine's own
packages: nothing is installed into the env. All OCRmyPDF workers share one
copy of the model on the GPU.

`ocrmypdf` starts the servers a run needs, from the main process, and stops
them when it exits. Servers already running are used and left running:

    ocrmypdf-hybrid list                       # engines, envs, running or not
    ocrmypdf-hybrid serve yomitoku ndlocr-lite # keep models loaded across runs
    ocrmypdf-hybrid stop yomitoku ndlocr-lite

Logs are in `~/.cache/ocrmypdf-hybrid/logs/`.

| Engine | Env (default) | Does | Notes |
|---|---|---|---|
| `yomitoku` | tategaki-ocr | page (lines + scores) | Best detector for Japanese; 2.5 GB VRAM. CC BY-NC-SA models. |
| `ndlocr` | Docker `ocr-v2-cli-py310` | page | Full NDLOCR v2 (layout + line OCR + order); ~11 s to load, 1.6 s/page. Scores are nearly all 1.0: a cross-check, not a judge of doubtful lines. |
| `ndlocr-lite` | tategaki-ocr | page | CPU, ~2 s/page. Cross-check. |
| `sarashina` | tategaki-sarashina | lines, page_text | Page model: a cross-check (page_text), weak on line crops. ~8 GB fp16. |
| `lightonocr-3` | Docker `lightonocr` | lines, page_text | LightOnOCR-3-4B; ~9 GB. Re-reader: 14 of 15 page05 lines right, read whole (not folded). Best on an English test scan (0.3% character errors). |
| `paddleocr-vl` | Docker `paddleocr-vl` | lines, page_text | PaddleOCR-VL-1.6; ~2 GB. 0.5% character errors on the English test scan. |
| `ovisocr` | Docker `ovisocr` | page_text | OvisOCR3 (0.85B). 0.3% character errors on the English test scan, ~25 s/page. |
| `ocria` | Docker `ocria` | page_text | OCRia-1 (4B, Q8_0 GGUF through llama.cpp; ~7 GB). 0.1% character errors on the English test scan, ~25 s/page; no loops on the four Rulebook pages where OvisOCR3 looped. Personal and small-company use only (OCRia-1 licence). |
| `mineru-pro` | Docker `mineru` | page_text | MinerU2.5-Pro (1.2B), layout then blocks. 0.5% on the English test scan. |
| `teleocr` | Docker `teleocr` | page_text | TeleOCR (1.4B), layout then blocks. |

These are the engines that did best on Japanese in tategaki-ocr's tests
and here. Others tried on page05 read worse and were dropped: GLM-OCR (12 of
15 lines), Qwen3-VL-4B, manga-ocr (11), LightOnOCR-2 (2).

Add or change engines in `~/.config/ocrmypdf-hybrid/engines.toml` (or
`--hybrid-engines FILE`); `transformers_vlm` loads any Hugging Face
image-text-to-text model:

```toml
[engines.my-reader]
adapter = "transformers_vlm"        # or a path to your own adapter .py
env = "tategaki-ocr"                # or docker = "image:tag"
port = 8741
fold = false                        # read tall columns whole
options = { model = "org/model", prompt = "none" }

[engines.yomitoku]                  # override a built-in: only the keys given
env = "nihongo-ocr-yomitoku"
```

### In Docker

Any engine can run in a Docker image instead of a conda env: give it
`docker = "<image>"` in place of `env`. The image needs Python with Pillow
(`python` names its interpreter, `python3` by default). The plugin runs
`worker/server.py` in a container named `ocrmypdf-hybrid-<engine>`, with
`worker/` and the Hugging Face cache mounted read-only, on the host's
network, with `docker_args` (default `--gpus all --shm-size=1g`), and
`docker stop`s it when OCRmyPDF exits. Page images are sent to it inline.

```toml
[engines.my-reader]
docker = "my-image:latest"
docker_args = ["--gpus", "all"]
```

The images here are layered, so torch is stored once and each engine adds
only its own packages:

| Image | Adds | On top of |
|---|---|---|
| `base` | Python 3.12, torch 2.15.0 with its CUDA 13.2 libraries (only the host's driver is needed) | `python:3.12-slim` |
| `tf4` | transformers 4.57.1, for Sarashina, MinerU2.5-Pro, TeleOCR | `base` |
| `tf5` | transformers 5.24.1, for LightOnOCR-3, OvisOCR3, PaddleOCR-VL-1.6 | `base` |
| `yomitoku` | YomiToku 0.16.3 | `base` |
| `sarashina` | tategaki-ocr's Sarashina loader | `tf4` |
| `lightonocr`, `paddleocr-vl`, `ovisocr` | nothing: transformers 5 has the models built in; the tag only names the engine's image | `tf5` |
| `mineru` | MinerU's client (`mineru_vl_utils`) | `tf4` |
| `teleocr` | nothing: the model's own code needs only transformers 4.57 | `tf4` |
| `ocria` | Pillow, for the worker server; the adapter starts llama-server beside it | `ghcr.io/ggml-org/llama.cpp:server-cuda` (build 13043 or later: older builds can't load the GGUF) |

One torch serves every engine. OvisOCR3 reads a page 2.4x faster on torch
2.15 than on 2.9.1 (CUDA 12.8); YomiToku and Sarashina give the same text on
both, and MinerU2.5-Pro and TeleOCR score the same. A CUDA 12 base can still
be built with the build arguments in `docker/base/Dockerfile`.

Build with Docker Compose (each engine's layers first) or `build.sh`:

    docker compose -f docker/compose.yaml build             # every image
    docker compose -f docker/compose.yaml build ovisocr     # base, tf5, ovisocr
    sh docker/build.sh yomitoku                             # the same, without compose

`ocrmypdf` starts the engines it needs and stops them at exit. To keep a
model loaded across runs, start its engine with compose; `ocrmypdf` finds it
on its port, uses it and leaves it running:

    docker compose -f docker/compose.yaml up -d ovisocr
    docker compose -f docker/compose.yaml down ovisocr

The Sarashina image installs tategaki-ocr's Sarashina loader from its source
(`TATEGAKI_OCR`, default `~/Code/MachineLearning/Nihongo/tategaki-ocr`).
Once an image is built, the engine runs in it, as you; until then, in its
conda env. To keep a conda env when the image exists, name it in
`engines.toml` (`env = "tategaki-ocr"`).

Models load from the cache only (`HF_HUB_OFFLINE=1`): download them first,
or set `OCRMYPDF_HYBRID_ONLINE=1`. An engine with `offline = false` may ask
the Hub; YomiToku needs it, as it looks up a `config.json` its models lack.

An adapter is a class `Adapter(**options)` with any of `page(image)`,
`lines(crops, hints)` and `page_text(image)`; see `worker/server.py`.

## Use

```bash
# Just YomiToku's reading, furigana dropped, vertical order fixed
ocrmypdf -l jpn --ocr-engine yomitoku in.pdf out.pdf

# YomiToku lines, NDLOCR cross-check, LightOnOCR-3 re-reads lines in doubt
ocrmypdf -l jpn --ocr-engine hybrid --hybrid-detector yomitoku \
    --hybrid-crosscheck ndlocr --hybrid-backend lightonocr-3 in.pdf out.pdf

# RapidOCR lines, a model in Ollama re-reads the doubtful ones
ocrmypdf --ocr-engine hybrid --hybrid-model deepseek-ocr in.pdf out.pdf
```

`-v1` logs every change and every rejected reading. Keep VRAM in mind:
YomiToku + Sarashina, or YomiToku + LightOnOCR-3, about fill 12 GB, and Ollama's
models count too.

## What a re-read must pass (`accept.py`)

Vision models make small, plausible edits (手中→手, 越え→越えて, ……→…),
finish the word into the next column (成り立→成り立ち), stop partway, read a
neighbouring line, drift into Simplified Chinese, or ramble. A new reading
replaces the detector's only if:

- it fits the line's box (measured unfolded), and isn't much longer or shorter
  where the detector is trusted (score ≥ `--hybrid-trust-below`, 0.5);
- for `-l jpn`, it adds no characters outside code page 932;
- where the detector scored the line ≥ `--hybrid-confirm-above` (0.9), another
  engine read the same letters;
- a change to punctuation alone is printed exactly so by another engine;
- otherwise it is similar to the detector's (`--hybrid-min-similarity`).

A reading another engine confirms letter for letter is kept. Long vertical
columns are **folded** into side-by-side pieces, cut between characters, so
vision models don't shrink them to illegibility (`--hybrid-fold never` to
turn off).

## Tried on

RTX 3060 12 GB, a scanned light-novel page (`nihongo-ocr/Examples/page05.jpg`,
vertical text with furigana):

- Re-reading all 15 lines: LightOnOCR-3 differed from YomiToku on 2 (だが→ただ,
  a dropped ――); Sarashina on line crops on 6 (dropped 中, added て,
  truncated columns). The rules above kept YomiToku's text in every case.
- With servers running: about 15 s for the page with YomiToku + NDLOCR-Lite.

One page is not a benchmark: measure on your own books before trusting a
reader to correct YomiToku. (YomiToku's own text was the reference here, and
it left out one ―― that the other engines read.)

## Not done

- Cloud checkers (tategaki-ocr's Claude line check) are not wired in.
- `ocrmypdf.rapidocr.layout.rapidocr_to_ocr_tree` and
  `ocrmypdf.rapidocr.words._words_from_text` are private to OCRmyPDF: pin
  its version.
