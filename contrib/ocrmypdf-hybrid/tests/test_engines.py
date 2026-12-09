"""Served engines, cross-checks and furigana, without a GPU or conda envs."""

from __future__ import annotations

import sys
import textwrap

import pytest
from PIL import Image, ImageDraw

from ocrmypdf.hocrtransform import OcrClass, OcrElement
from ocrmypdf.models.ocr_element import BoundingBox

from ocrmypdf_hybrid import engines as eng
from ocrmypdf_hybrid import readings as rd
from ocrmypdf_hybrid.accept import Policy, judge
from ocrmypdf_hybrid.crops import FOLD_ASPECT, fold_vertical
from ocrmypdf_hybrid.engine import needs_reread, remove_lines, tree_from_lines
from ocrmypdf_hybrid.recognizers import LineCrop, Reading
from ocrmypdf_hybrid.recognizers.server import ServerRecognizer


def test_letters_ignore_punctuation_width_and_old_kanji():
    assert rd.letters('「戰いだ！」') == rd.letters('戦いだ!')
    assert rd.letters('ＭＫ－２') == 'mk2'


def test_reading_in_place_joins_a_column_split_in_two():
    line = rd.Box(100, 0, 140, 600, '吾輩は猫である。名前はまだ無い', True)
    others = [
        rd.Box(102, 310, 138, 600, '名前はまだ無い', True),
        rd.Box(101, 0, 139, 300, '吾輩は猫である。', True),
        rd.Box(40, 0, 80, 600, 'どこで生れたか', True),  # the next column
    ]
    assert rd.reading_in_place(line, others) == '吾輩は猫である。名前はまだ無い'
    assert rd.reading_in_place(rd.Box(300, 0, 340, 600, 'x', True), others) is None


def test_reading_in_text_finds_the_line_in_a_page():
    page = 'どこで生れたかとんと見当がつかぬ。\n何でも薄暗いじめじめした所で'
    assert rd.reading_in_text('とんと見当がつかめ', page) == 'とんと見当がつかぬ'


def test_furigana_is_thin_short_kana():
    body = [rd.Box(x, 0, x + 50, 900, '何でも薄暗いじめじめした所で', True) for x in (100, 200, 300)]
    ruby = rd.Box(152, 40, 168, 120, 'かおる', True)
    thin_kanji = rd.Box(252, 40, 268, 120, '一', True)
    # From a scanned novel page: body columns 82 px, the kana chapter title
    # 71 px and a horizontal running head 56 px are text, not furigana
    heading = rd.Box(400, 0, 443, 300, 'プロローグ', True)
    running_head = rd.Box(0, 0, 300, 34, 'プロローグ', False)
    found = rd.furigana([*body, ruby, thin_kanji, heading, running_head])
    assert found == {3}


@pytest.mark.parametrize(
    ('text', 'score', 'others', 'expected'),
    [
        ('猫である', 0.99, {}, False),
        ('猫である', 0.5, {}, True),
        ('猫である', 0.5, {'ndlocr-lite': '猫である。'}, False),  # confirmed
        ('猫である', 0.99, {'ndlocr-lite': '描である'}, True),  # disagreement
    ],
)
def test_needs_reread(text, score, others, expected):
    line = OcrElement(ocr_class=OcrClass.LINE, text=text, confidence=score)
    assert needs_reread(line, others, reread_all=False, reread_below=0.9) == expected


def test_judge_trusts_a_reading_another_engine_confirms():
    crop = LineCrop(Image.new('L', (40, 600)), True, '言葉は猫である', 0.95,
                    readings={'yomitoku': '言葉は猫である', 'sarashina': '吾輩は猫である'})
    assert judge(crop, Reading('吾輩は猫である'), Policy(min_similarity=0.95), 'jpn')


def test_fold_vertical_cuts_between_characters():
    w, h = 40, 40 * 30
    crop = Image.new('L', (w, h), 'white')
    d = ImageDraw.Draw(crop)
    for y in range(0, h, 40):  # one 'character' every 40 px, 8 px gaps
        d.rectangle((8, y + 4, 32, y + 35), fill='black')
    folded = fold_vertical(crop)
    assert folded is not None and folded.width > w and folded.height < h
    # No piece starts or ends inside a character: the top and bottom rows
    # of every piece are white
    px = folded.load()
    assert all(px[x, 0] == 255 for x in range(folded.width))
    assert fold_vertical(crop.crop((0, 0, w, w * FOLD_ASPECT))) is None


def test_remove_lines_prunes_empty_blocks():
    keep = OcrElement(ocr_class=OcrClass.LINE, text='a')
    drop = OcrElement(ocr_class=OcrClass.LINE, text='b')
    page = OcrElement(ocr_class=OcrClass.PAGE, children=[
        OcrElement(ocr_class=OcrClass.PARAGRAPH, children=[keep]),
        OcrElement(ocr_class=OcrClass.PARAGRAPH, children=[drop]),
    ])
    remove_lines(page, {id(drop)})
    assert [p.children for p in page.children] == [[keep]]


def test_tree_from_detector_lines():
    from ocrmypdf.rapidocr import PageImage

    image = Image.new('L', (1000, 1000), 'white')
    d = ImageDraw.Draw(image)
    d.rectangle((105, 105, 695, 135), fill='black')
    d.rectangle((510, 310, 530, 890), fill='black')
    lines = [
        {'quad': [[100, 100], [700, 100], [700, 140], [100, 140]], 'text': 'Total due 50.00',
         'score': 0.9, 'vertical': False},
        # corners in another order, as some engines report them
        {'quad': [[540, 900], [500, 900], [500, 300], [540, 300]], 'text': '吾輩は猫である',
         'score': 0.8, 'vertical': True},
    ]
    page = tree_from_lines(lines, PageImage(image, 300.0), 'jpn', 0)
    from ocrmypdf_hybrid.engine import iter_lines, is_vertical

    got = {ln.text: is_vertical(ln) for ln in iter_lines(page)}
    assert got == {'Total due 50.00': False, '吾輩は猫である': True}


def test_engines_config_overrides_and_adds(tmp_path):
    cfg = tmp_path / 'engines.toml'
    cfg.write_text(textwrap.dedent('''
        [engines.yomitoku]
        env = "nihongo-ocr-yomitoku"
        [engines.my-reader]
        env = "my-env"
        adapter = "transformers_vlm"
        port = 8741
        options = { model = "org/model", trust_remote_code = true }
    '''))
    engines = eng.load_engines(cfg)
    assert engines['yomitoku'].env == 'nihongo-ocr-yomitoku'
    assert engines['yomitoku'].port == 8731  # unchanged
    assert engines['my-reader'].options == {'model': 'org/model', 'trust_remote_code': 'True'}


def test_server_round_trip(tmp_path):
    import base64

    """Start the real server with this Python and a stub adapter."""
    adapter = tmp_path / 'stub.py'
    adapter.write_text(textwrap.dedent('''
        class Adapter:
            def __init__(self, prefix="read:"):
                self.prefix = prefix
            def lines(self, crops, hints):
                return [{"text": f"{self.prefix}{c.size[0]}x{c.size[1]}:{h.get('vertical')}",
                         "score": None} for c, h in zip(crops, hints)]
            def page(self, image):
                return [{"quad": [[0, 0], [9, 0], [9, 9], [0, 9]], "text": "x",
                         "score": 1.0, "vertical": False}]
    '''))
    engine = eng.Engine('stub', str(adapter), 8799, python=sys.executable,
                        options={'prefix': 'R'})
    proc = eng.start(engine, timeout=60)
    try:
        assert set(eng.health(engine)['ops']) == {'lines', 'page'}
        crops = [LineCrop(Image.new('L', (30, 400)), True, '', 0.0)]
        assert ServerRecognizer(engine).recognize(crops, 'jpn') == [Reading('R30x400:True')]
        page = tmp_path / 'p.png'
        Image.new('L', (10, 10)).save(page)
        assert eng.call(engine, 'page', {'image': str(page)})[0]['text'] == 'x'
        inline = {'image_data': base64.b64encode(page.read_bytes()).decode()}
        assert eng.call(engine, 'page', inline)[0]['text'] == 'x'
        with pytest.raises(eng.EngineError, match='does not do page_text'):
            eng.call(engine, 'page_text', {'image': str(page)})
    finally:
        eng.stop(engine)
        proc.wait(10)
    assert eng.health(engine) is None


def test_judge_measures_a_folded_crop_by_its_unfolded_box():
    text = '原初の森の記憶もまた時の流れの中に消え、二度と戻れぬその想いは'
    folded = LineCrop(Image.new('L', (300, 300)), True, text.replace('記憶', '記意'), 0.8,
                      folded=True, aspect=35.0)
    assert judge(folded, Reading(text), Policy(), 'jpn') == text


@pytest.mark.parametrize(
    ('new', 'kept'),
    [
        # Sarashina on a scanned novel page; YomiToku (0.99) had each right
        ('そう、あの時代、人々はその繁栄の中、すべてを手に収めたと信じていた。', False),
        ('そう、あの時代、人々はその繁栄の中、すべてを手中に収めた', False),
        # agreeing with the cross-check engine
        ('そう、あの時代、人々はその繁栄の中、すべてを手中に納めたと信じていた。', True),
    ],
)
def test_a_confident_line_changes_only_with_support(new, kept):
    old = 'そう、あの時代、人々はその繁栄の中、すべてを手中に収めたと信じていた。'
    crop = LineCrop(Image.new('L', (40, 1500)), True, old, 0.99, aspect=37,
                    readings={'yomitoku': old,
                              'ndlocr-lite': 'そう、あの時代、人々はその繁栄の中、すべてを手中に納めたと信じていた。'})
    assert (judge(crop, Reading(new), Policy(), 'jpn') is not None) == kept


def test_judge_rejects_a_truncated_reading():
    old = 'だが、失った楽園の代償として得た力の真の意味を悟るには、人は、まだ時間を待たなけれ'
    crop = LineCrop(Image.new('L', (40, 1500)), True, old, 0.7, aspect=43)
    assert judge(crop, Reading('だが、失った楽園の代償として得た力の真の意味を悟るには、'), Policy(), 'jpn') is None


@pytest.mark.parametrize(
    ('ndlocr', 'kept'),
    [('に、種としての記憶は沈んでいく。深く…', False),
     ('に、種としての記憶は沈んでいく。深く…。', True)],
)
def test_punctuation_change_needs_an_engine_that_prints_it(ndlocr, kept):
    old = 'に、種としての記憶は沈んでいく。深く……。'
    crop = LineCrop(Image.new('L', (40, 900)), True, old, 0.85, aspect=20,
                    readings={'yomitoku': old, 'ndlocr-lite': ndlocr})
    got = judge(crop, Reading('に、種としての記憶は沈んでいく。深く…。'), Policy(), 'jpn')
    assert (got is not None) == kept


def test_docker_engine(tmp_path, monkeypatch):
    import base64

    from ocrmypdf_hybrid import engines as E

    monkeypatch.setattr(E.shutil, 'which', lambda _: '/usr/bin/docker')
    monkeypatch.delenv('OCRMYPDF_HYBRID_ONLINE', raising=False)
    # As on a machine without the built-in engines' images
    monkeypatch.setattr(E, '_image_exists', lambda image: False)
    (tmp_path / 'hf').mkdir()
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf'))
    toml = tmp_path / 'engines.toml'
    toml.write_text(
        '[engines.mine]\ndocker = "img:1"\ndocker_args = ["--gpus", "device=0"]\n'
        f'adapter = "{tmp_path}/my.py"\nport = 8790\noptions = {{ a = 1 }}\n'
    )
    e = E.get_engine('mine', toml)
    assert e.docker_args == ('--gpus', 'device=0')
    cmd = E._docker_command(e)
    assert cmd[:7] == ['docker', 'run', '--rm', '--init', '--name', 'ocrmypdf-hybrid-mine', '--network']
    assert f'{tmp_path}:/opt/ocrmypdf-hybrid-adapter:ro' in cmd
    assert f'{tmp_path}/hf:/opt/hf-cache:ro' in cmd
    assert 'HF_HUB_OFFLINE=1' in cmd and 'HF_HOME=/opt/hf-cache' in cmd
    i = cmd.index('img:1')
    assert cmd[i - 1] == 'python3' and cmd[i - 2] == '--entrypoint'
    assert cmd[i + 1:] == ['/opt/ocrmypdf-hybrid/server.py', '--adapter',
                           '/opt/ocrmypdf-hybrid-adapter/my.py', '--port', '8790',
                           '--host', '127.0.0.1', '--option', 'a=1']
    page = tmp_path / 'p.png'
    page.write_bytes(b'png')
    assert E.page_request(e, page) == {'image_data': base64.b64encode(b'png').decode()}
    assert E.page_request(E.get_engine('yomitoku'), page) == {'image': str(page)}
    assert E.get_engine('ndlocr').docker == 'ocr-v2-cli-py310:latest'


def test_dropped_dash_is_rejected_even_on_a_low_score():
    # LightOnOCR-3 on page05; YomiToku scored the line 0.28 for its dash
    old = '人間――かつて、森を追われた一群のサルたちの末裔。'
    crop = LineCrop(Image.new('L', (40, 900)), True, old, 0.28, aspect=25,
                    readings={'yomitoku': old})
    assert judge(crop, Reading('人間かつて、森を追われた一群のサルたちの末裔。'), Policy(), 'jpn') is None


def test_split_by_alignment_gives_back_missed_punctuation():
    # RapidOCR's columns (no punctuation, one split) against Sarashina's page
    lines = ['人間かつて森を追われた', '一群のサルたちの末裔', 'エデン']
    page = '人間――かつて、森を追われた一群のサルたちの末裔。\n\n「エデン」。'
    assert rd.split_by_alignment(lines, page) == [
        '人間――かつて、森を追われた', '一群のサルたちの末裔。', '「エデン」。']


@pytest.mark.parametrize(('raw', 'want'), [
    ('人間-かつて', '人間――かつて'), ('人間——かつて', '人間――かつて'),
    ('-エデン。', '――エデン。'), ('MRX-009', 'MRX-009'),
])
def test_normalize_dashes(raw, want):
    assert rd.normalize_japanese(raw) == want


def test_split_by_alignment_leaves_out_ruby_between_lines():
    lines = ['人間かつて森を追われた一群のサルたちの末裔。', '過酷な生存競争に打ち勝ち']
    page = '人間――かつて、森を追われた一群のサルたちの末裔。かこく過酷な生存競争に打ち勝ち、'
    got = rd.split_by_alignment(lines, page, drop_ruby=True)
    assert got == ['人間――かつて、森を追われた一群のサルたちの末裔。', '過酷な生存競争に打ち勝ち、']
    assert 'かこく' in ''.join(rd.split_by_alignment(lines, page))


def test_engine_uses_its_image_if_built_else_its_env(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, '_image_exists', lambda image: image == 'ocrmypdf-hybrid/yomitoku')
    engines = eng.load_engines(tmp_path / 'none.toml')
    assert engines['yomitoku'].docker == 'ocrmypdf-hybrid/yomitoku'
    assert engines['sarashina'].docker is None
    assert engines['sarashina'].env == 'tategaki-sarashina'
    # Naming an env in the config chooses it over a built image
    cfg = tmp_path / 'engines.toml'
    cfg.write_text('[engines.yomitoku]\nenv = "my-env"\n')
    assert eng.load_engines(cfg)['yomitoku'].docker is None


def test_calls_to_one_engine_take_turns(monkeypatch, tmp_path):
    import threading
    import time as _time

    monkeypatch.setattr(eng, 'STATE_DIR', tmp_path)
    busy, overlaps = [0], []

    def fake_call(engine, op, payload, timeout):
        busy[0] += 1
        overlaps.append(busy[0])
        _time.sleep(0.05)
        busy[0] -= 1

    monkeypatch.setattr(eng, '_call', fake_call)
    engine = eng.get_engine('ovisocr')
    threads = [threading.Thread(target=eng.call, args=(engine, 'page_text', {})) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert overlaps == [1, 1, 1, 1]


def _ovis_module():
    import importlib.util
    from pathlib import Path

    path = Path(eng.__file__).parent / 'worker' / 'adapters' / 'ovis.py'
    spec = importlib.util.spec_from_file_location('ovis_adapter', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ovis_stops_a_loop_and_cuts_it():
    ovis = _ovis_module()
    assert ovis.looping([7, 8, 9] * 40)
    assert not ovis.looping(list(range(200)))
    assert not ovis.looping([7, 8, 9] * 10)
    text = "NOTES\nIris is proud.\n\n| | INT | PRE |\n|---|---|" + "---|" * 500
    assert ovis.tidy(text) == "NOTES\nIris is proud.\n\n| | INT | PRE |"
    assert ovis.tidy("Contents.....") == "Contents....."
    # A whole row repeated: a longer loop
    row = list(range(60))
    assert ovis.looping(row * 3) and not ovis.looping(row * 2)
    rows = "\n".join(["| Knife | 1D6 | 2 | 3 | Melee |"] * 5)
    assert ovis.tidy("Weapons\n" + rows) == "Weapons\n| Knife | 1D6 | 2 | 3 | Melee |"
    # Counting: a long run of lines going up by one, not a table of 1-20
    count = "\n".join(str(n) for n in range(2000, 2300))
    assert ovis.counting(count) and ovis.tidy("STRENGTH\nText.\n" + count) == "STRENGTH\nText."
    assert ovis.tidy("STRENGTH\nText.\n" + count + "\n23") == "STRENGTH\nText."
    table = "\n".join(str(n) for n in range(1, 21))
    assert not ovis.counting(table) and ovis.tidy("Roll\n" + table) == "Roll\n" + table


def _adapter_module(name):
    import importlib.util
    from pathlib import Path

    path = Path(eng.__file__).parent / 'worker' / 'adapters' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'{name}_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ocria_answer_becomes_plain_lines():
    ocria = _adapter_module('ocria')
    answer = (
        "```markdown\n<page_header>BUBBLEGUM CRISIS <page_number>22</page_number></page_header>\n\n"
        "## LIFEPATH\n\n**Step 1:** roll *1D10* for your <u>origin</u> &amp; style.\n\n"
        "\\* Knife\n- Gun\n\n![photo: Priss on her motoroid]\n\n"
        "<table><tr><th colspan=\"2\">Weapons</th></tr><tr><td>Knife</td><td>1D6</td></tr></table>\n\n"
        "```mermaid\ngraph TD; A-->B\n```\n```"
    )
    assert [ln for ln in ocria.plain(answer).split('\n') if ln] == [
        'BUBBLEGUM CRISIS 22', 'LIFEPATH', 'Step 1: roll 1D10 for your origin & style.',
        'Knife', 'Gun', '| Weapons |', '| Knife | 1D6 |']
    assert ocria.looping('| 2 | 3 |\n' * 60) and not ocria.looping('abc')
