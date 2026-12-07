"""Tests that need no GPU and no Ollama: a fake recognizer stands in."""

from __future__ import annotations

from argparse import ArgumentParser

import pytest
from PIL import Image, ImageDraw

from ocrmypdf.hocrtransform import OcrClass, OcrElement
from ocrmypdf.models.ocr_element import BoundingBox

from ocrmypdf_hybrid.accept import Policy, judge
from ocrmypdf_hybrid.crops import MIN_THICKNESS, crop_line
from ocrmypdf_hybrid.engine import reread_lines
from ocrmypdf_hybrid.plugin import _offer_engine
from ocrmypdf_hybrid.recognizers import LineCrop, Reading
from ocrmypdf_hybrid.recognizers.ollama import clean, default_prompt


class FakeRecognizer:
    def __init__(self, answers):
        self.answers = answers
        self.seen: list[LineCrop] = []

    def recognize(self, crops, language):
        self.seen.extend(crops)
        return [self.answers.get(c.rapidocr_text) for c in crops]


def _line(text, score, quad, textangle=None):
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    bbox = BoundingBox(left=min(xs), top=min(ys), right=max(xs), bottom=max(ys))
    word = OcrElement(ocr_class=OcrClass.WORD, bbox=bbox, text=text, confidence=score)
    return OcrElement(
        ocr_class=OcrClass.LINE,
        bbox=bbox,
        poly=quad,
        text=text,
        confidence=score,
        textangle=textangle,
        language='eng',
        children=[word],
    )


def _page(*lines):
    par = OcrElement(ocr_class=OcrClass.PARAGRAPH, children=list(lines))
    return OcrElement(
        ocr_class=OcrClass.PAGE,
        bbox=BoundingBox(left=0, top=0, right=1000, bottom=1000),
        children=[par],
    )


H = [(100.0, 100.0), (700.0, 100.0), (700.0, 140.0), (100.0, 140.0)]
H2 = [(100.0, 200.0), (700.0, 200.0), (700.0, 240.0), (100.0, 240.0)]
V = [(500.0, 300.0), (540.0, 300.0), (540.0, 900.0), (500.0, 900.0)]


def test_crop_keeps_vertical_lines_standing_and_enlarges_thin_ones():
    page = Image.new('RGB', (1000, 1000), 'white')
    ImageDraw.Draw(page).rectangle((510, 320, 530, 880), fill='black')
    crop = crop_line(page, V, vertical=True)
    assert crop.height > crop.width
    assert crop.width >= MIN_THICKNESS
    assert crop_line(page, H, vertical=False).width > crop_line(page, H, False).height


def test_reread_replaces_only_unsure_lines_and_rebuilds_words():
    sure = _line('Invoice 1234', 0.99, H)
    unsure = _line('Tota1 du€ 5O.00', 0.70, H2)
    fake = FakeRecognizer({'Tota1 du€ 5O.00': Reading('Total due 50.00')})
    page = _page(sure, unsure)
    changed = reread_lines(
        page,
        Image.new('L', (1000, 1000), 255),
        fake,
        language='eng',
        reread_all=False,
        reread_below=0.9,
        policy=Policy(),
    )
    assert changed == 1
    assert [c.rapidocr_text for c in fake.seen] == ['Tota1 du€ 5O.00']
    assert unsure.text == 'Total due 50.00'
    assert [w.text for w in unsure.children] == ['Total', 'due', '50.00']
    # Words stay inside the line, left to right
    lefts = [w.bbox.left for w in unsure.children]
    assert lefts == sorted(lefts) and lefts[0] >= 100 and unsure.children[-1].bbox.right <= 700
    assert sure.text == 'Invoice 1234'


def test_vertical_japanese_line_is_sent_standing():
    line = _line('東京都千代田区', 0.6, V, textangle=270)
    fake = FakeRecognizer({'東京都千代田区': Reading('東京都千代田区丸の内')})
    reread_lines(
        _page(line),
        Image.new('L', (1000, 1000), 255),
        fake,
        language='jpn',
        reread_all=False,
        reread_below=0.9,
        policy=Policy(),
    )
    assert fake.seen[0].vertical
    assert line.text == '東京都千代田区丸の内'


@pytest.mark.parametrize(
    ('old', 'score', 'new', 'kept'),
    [
        ('Tota1 due', 0.8, 'Total due', True),
        ('Total due', 0.95, 'Total dues', False),  # confident, unconfirmed
        ('Total due', 0.8, 'The image shows an invoice total', False),  # unlike
        ('x#~', 0.2, 'Total due', True),  # RapidOCR read nothing useful
        ('Total', 0.2, 'Total ' * 60, False),  # runaway, too long for the box
        ('Total due', 0.8, 'Total  due', False),  # no change
        # read part of the line above as well
        (
            '32 Track MIDI Sequence Recorder',
            0.85,
            'The Synthsequencer 32 Track MIDI Sequence Recorder',
            False,
        ),
    ],
)
def test_judge(old, score, new, kept):
    crop = LineCrop(Image.new('L', (600, 40)), False, old, score)
    assert (judge(crop, Reading(new), Policy()) is not None) == kept


def test_judge_rejects_chinese_in_japanese():
    crop = LineCrop(Image.new('L', (900, 40)), False, '請求書番号：第二〇二六号', 0.8)
    assert judge(crop, Reading('请求书番号：第二〇二六号'), Policy(), 'jpn') is None
    assert judge(crop, Reading('請求書番号：第二〇二七号'), Policy(), 'jpn')


def test_clean_and_prompts():
    assert clean('```\nTotal due\n```', 'eng') == 'Total due'
    assert clean('「東京\n都」', 'jpn') == '「東京都」'  # Japanese quotes are text
    assert default_prompt('deepseek-ocr:latest', 'jpn', True) == 'Free OCR.'
    assert 'vertical Japanese' in default_prompt('gemma4:12b', 'jpn', True)


def test_offer_engine_extends_choices():
    parser = ArgumentParser()
    parser.add_argument('--ocr-engine', choices=['auto', 'tesseract'])
    _offer_engine(parser)
    _offer_engine(parser)
    assert parser.parse_args(['--ocr-engine', 'hybrid']).ocr_engine == 'hybrid'
    action = next(a for a in parser._actions if a.dest == 'ocr_engine')
    assert list(action.choices).count('hybrid') == 1


def test_split_by_alignment_keeps_english_spaces():
    from ocrmypdf_hybrid.readings import split_by_alignment

    # RapidOCR's lines, misread; the page model's text, with its own line breaks
    lines = ['CLEANUP: After an incldent, AD', 'Police, Normal Pol1ce, and para-', 'medics arrive.']
    page = 'CLEANUP: After an incident, AD Police,\nNormal Police, and para-\nmedics arrive.'
    assert split_by_alignment(lines, page, spaces=True) == [
        'CLEANUP: After an incident, AD', 'Police, Normal Police, and para-', 'medics arrive.']
    # Without spaces, as for Japanese
    assert split_by_alignment(lines, page)[0] == 'CLEANUP:Afteranincident,AD'


def test_split_by_alignment_spaces_from_page_not_lines():
    from ocrmypdf_hybrid.readings import split_by_alignment

    # The line engine ran words together; the page model didn't
    assert split_by_alignment(['THEKNIGHT SABERS'], 'THE KNIGHT SABERS', spaces=True) == [
        'THE KNIGHT SABERS']
    # A word the page model has that no line has goes to the line before it
    assert split_by_alignment(['one', 'three'], 'one two three', spaces=True) == [
        'one two', 'three']


def test_ovisocr_preset():
    from types import SimpleNamespace

    from ocrmypdf_hybrid.plugin import HybridOptions, settings

    h = settings(SimpleNamespace(hybrid=HybridOptions(), ocr_engine='ovisocr'))
    assert (h.detector, h.backend, h.text_from) == ('rapidocr', 'none', 'ovisocr')


def test_split_by_alignment_bullet_opens_next_line():
    from ocrmypdf_hybrid.readings import split_by_alignment

    # The line engine missed the bullet: it belongs to the line it starts
    assert split_by_alignment(['bodyguard boomers.', 'TERRORIST SITUATIONS'],
                              'bodyguard boomers. • TERRORIST SITUATIONS', spaces=True) == [
        'bodyguard boomers.', '• TERRORIST SITUATIONS']


def test_split_by_alignment_drop_cap_starts_next_line():
    from ocrmypdf_hybrid.readings import split_by_alignment

    # The line engine missed the drop cap L; it is part of the next line's word
    assert split_by_alignment(['THE ADP ARE ALSO WATCHING.', 'ATER, IRIS FOLLOWS'],
                              'THE ADP ARE ALSO WATCHING. LATER, IRIS FOLLOWS', spaces=True) == [
        'THE ADP ARE ALSO WATCHING.', 'LATER, IRIS FOLLOWS']
    # A word of its own between lines still goes to the line before
    assert split_by_alignment(['one', 'three'], 'one two three', spaces=True) == ['one two', 'three']


def test_failed_page_text_keeps_the_page(monkeypatch, caplog):
    from types import SimpleNamespace
    import ocrmypdf_hybrid.engine as eng
    from ocrmypdf_hybrid.engines import EngineError
    from ocrmypdf_hybrid.plugin import HybridOptions

    def timed_out(*a, **k):
        raise EngineError("ovisocr page_text: timed out")

    monkeypatch.setattr(eng, 'get_engine', lambda name, path=None: SimpleNamespace(name=name))
    monkeypatch.setattr(eng, 'page_request', lambda e, f: {})
    monkeypatch.setattr(eng, 'call', timed_out)
    page = _page(_line('Hello world', 0.95, [(10, 10), (200, 10), (200, 40), (10, 40)]))
    h = HybridOptions(detector='rapidocr', backend='none', text_from='ovisocr')
    assert eng.adopt_page_text(page, 'p.png', h, (400, 100), language='eng') == 0
    assert [ln.text for ln in eng.iter_lines(page)] == ['Hello world']
    assert 'keeps rapidocr' in caplog.text
