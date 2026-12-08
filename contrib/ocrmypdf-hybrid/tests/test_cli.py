"""The ocrmypdf-hybrid ocr wrapper."""

from __future__ import annotations

import pytest

from ocrmypdf_hybrid import cli


def test_ocr_names_outputs_and_passes_options(tmp_path, capsys):
    a, b = tmp_path / 'a.pdf', tmp_path / 'b.pdf'
    a.write_bytes(b'%PDF'), b.write_bytes(b'%PDF')
    assert cli.main(['ocr', '-n', str(a), str(b), '--', '--jobs', '2']) == 0
    out = capsys.readouterr().out
    assert 'a.pdf -> a-ovisocr.pdf' in out and 'b.pdf -> b-ovisocr.pdf' in out
    line = next(ln for ln in out.splitlines() if 'a-ovisocr.pdf' in ln and '-m ocrmypdf' in ln)
    for part in ('-l eng', '--ocr-engine ovisocr', '--pdf-renderer fpdf2',
                 '--tagged-pdf-mode ignore', f'--sidecar {tmp_path / "a-ovisocr.txt"}',
                 '--jobs 2'):
        assert part in line


def test_ocr_language_follows_the_engine(tmp_path, capsys):
    a = tmp_path / 'p.png'
    a.write_bytes(b'')
    cli.main(['ocr', '-n', '-e', 'sarashina', '--no-sidecar', str(a)])
    out = capsys.readouterr().out
    assert '-l jpn' in out and '--sidecar' not in out


def test_ocr_keeps_existing_output(tmp_path):
    a = tmp_path / 'a.pdf'
    a.write_bytes(b'%PDF')
    (tmp_path / 'a-ovisocr.pdf').write_bytes(b'%PDF')
    with pytest.raises(SystemExit, match='exists'):
        cli.main(['ocr', '-n', str(a)])
    assert cli.main(['ocr', '-n', '--force', str(a)]) == 0
