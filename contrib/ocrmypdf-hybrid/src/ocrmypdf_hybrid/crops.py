"""Crop text lines out of the page image for a recognizer."""

from __future__ import annotations

from collections.abc import Sequence
from math import hypot

from PIL import Image

Point = tuple[float, float]

#: Padding around a line, as a fraction of its thickness. Recognizers misread
#: glyphs cut at the edge of a tight detection box.
PAD_FRACTION = 0.15
#: Crops thinner than this many pixels across the line are enlarged; vision
#: models read small text poorly.
MIN_THICKNESS = 48


def _dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _unit(a: Point, b: Point) -> Point:
    d = _dist(a, b) or 1.0
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)


def _padded(quad: Sequence[Point], pad: float) -> list[Point]:
    """Grow a quad (clockwise from top left) outward by pad pixels each side."""
    tl, tr, br, bl = quad
    ux, uy = _unit(tl, tr)  # along the top edge
    vx, vy = _unit(tl, bl)  # down the left edge
    return [
        (tl[0] - pad * (ux + vx), tl[1] - pad * (uy + vy)),
        (tr[0] + pad * (ux - vx), tr[1] + pad * (uy - vy)),
        (br[0] + pad * (ux + vx), br[1] + pad * (uy + vy)),
        (bl[0] - pad * (ux - vx), bl[1] - pad * (uy - vy)),
    ]


def crop_line(page: Image.Image, quad: Sequence[Point], vertical: bool) -> Image.Image:
    """Crop a line's quad from the page, squared up to a rectangle.

    The crop keeps the page's orientation: a vertical line comes out tall,
    reading top to bottom.
    """
    tl, tr, br, bl = quad
    across = (_dist(tl, tr) + _dist(bl, br)) / 2
    down = (_dist(tl, bl) + _dist(tr, br)) / 2
    thickness = across if vertical else down
    tl, tr, br, bl = _padded(quad, PAD_FRACTION * thickness)
    width = max(1, round((_dist(tl, tr) + _dist(bl, br)) / 2))
    height = max(1, round((_dist(tl, bl) + _dist(tr, br)) / 2))
    # PIL wants the source corners as upper left, lower left, lower right,
    # upper right
    data = (*tl, *bl, *br, *tr)
    crop = page.transform(
        (width, height),
        Image.Transform.QUAD,
        data,
        resample=Image.Resampling.BICUBIC,
        fillcolor='white',
    )
    if thickness < MIN_THICKNESS:
        scale = MIN_THICKNESS / max(thickness, 1.0)
        crop = crop.resize(
            (round(width * scale), round(height * scale)), Image.Resampling.LANCZOS
        )
    return crop


#: Vertical crops longer than this many times their width are folded
FOLD_ASPECT = 12
#: Gap between folded pieces, in pixels
FOLD_GAP = 8


def fold_vertical(crop: Image.Image) -> Image.Image | None:
    """Cut a long vertical line into pieces set side by side, right to left.

    Vision models scale an image down to their input size, and a column
    thirty times taller than it is wide comes out a few pixels across; folded,
    it keeps its detail. Cuts fall in the gaps between characters, where the
    row of pixels with least ink is, near each cut. Returns None if the crop
    is short enough to read as it is.
    """
    w, h = crop.size
    if h <= FOLD_ASPECT * w:
        return None
    piece = max(6 * w, round((h * w) ** 0.5))  # roughly square result
    grey = crop.convert('L')
    px = grey.load()
    ink = [sum(255 - px[x, y] for x in range(w)) for y in range(h)]
    window = max(1, w // 2)
    cuts = [0]
    while h - cuts[-1] > piece:
        target = cuts[-1] + piece
        lo, hi = max(cuts[-1] + 1, target - window), min(h - 1, target + window)
        cuts.append(min(range(lo, hi + 1), key=lambda y: (ink[y], abs(y - target))))
    cuts.append(h)
    pieces = [crop.crop((0, a, w, b)) for a, b in zip(cuts, cuts[1:])]
    tallest = max(p.height for p in pieces)
    out = Image.new(crop.mode, ((w + FOLD_GAP) * len(pieces) - FOLD_GAP, tallest), 'white')
    x = out.width
    for p in pieces:  # first piece at the right
        x -= w
        out.paste(p, (x, 0))
        x -= FOLD_GAP
    return out
