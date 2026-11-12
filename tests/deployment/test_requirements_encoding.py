"""Requirements must be readable by pip on a Chinese Windows locale."""

import locale
from pathlib import Path

from pip._internal.req.req_file import get_file_content

ROOT = Path(__file__).resolve().parents[2]


def test_python38_requirements_decode_with_gbk_locale(monkeypatch):
    path = ROOT / "requirements-py38.txt"
    raw = path.read_bytes()
    expected = raw.decode("utf-8")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "gbk")
    # pip 24 falls back to locale; pip 25 prefers UTF-8. Keep the declaration
    # required even when the newer reader could infer the encoding without it.
    assert raw.splitlines()[0] == b"# -*- coding: utf-8 -*-"
    location, content = get_file_content(str(path), session=None)
    assert location == str(path)
    assert content == expected
