"""Search identities use stable native Windows evidence, not localized shell text."""
import platform
import sys
import json
import os
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service.cnn_search_resume import search_identity
from tests.service.test_cnn_resume import _context, _data


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native identity contract")
def test_search_identity_is_independent_of_console_platform_rendering(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    monkeypatch.setattr(platform, "platform", lambda: "Windows-10-10.0.26200-SP0")
    first = search_identity(context)
    monkeypatch.setattr(platform, "platform", lambda: "Windows-10-10.0.26100-SP0")
    assert search_identity(context) == first

    def unavailable():
        raise UnicodeDecodeError("utf-8", b"\xb0", 0, 1, "localized shell output")

    monkeypatch.setattr(platform, "platform", unavailable)
    assert search_identity(context) == first


@pytest.mark.parametrize("field,value", [
    ("major", 11), ("minor", 1), ("build", 26201), ("platform", 3),
    ("service_pack", "changed"), ("service_pack_major", 1), ("service_pack_minor", 1),
    ("suite_mask", 257), ("product_type", 2), ("platform_version", (10, 0, 26101)),
])
def test_native_version_changes_remain_distinct(tmp_path, monkeypatch, field, value):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    version = dict(major=10, minor=0, build=26200, platform=2, service_pack="",
                   service_pack_major=0, service_pack_minor=0, suite_mask=256,
                   product_type=1, platform_version=(10, 0, 26100))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "getwindowsversion", lambda: SimpleNamespace(**version), raising=False)
    first = search_identity(context)
    assert first["contract"] == "cnn-search-resume-v2"
    assert first["platform"] == {
        "contract": "windows-native-runtime-v1", "system": "Windows",
        "process_bits": struct.calcsize("P") * 8, "major": 10, "minor": 0,
        "build": 26200, "platform": 2, "service_pack": "",
        "service_pack_major": 0, "service_pack_minor": 0, "suite_mask": 256,
        "product_type": 1, "platform_version": [10, 0, 26100],
    }
    version[field] = value
    assert search_identity(context) != first


def test_unavailable_native_version_does_not_fallback_to_shell(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    monkeypatch.setattr(sys, "platform", "win32")

    def unavailable():
        raise OSError("native version unavailable")

    monkeypatch.setattr(sys, "getwindowsversion", unavailable, raising=False)
    monkeypatch.setattr(platform, "platform", lambda: pytest.fail("must not fallback to shell identity"))
    with pytest.raises(OSError, match="native version unavailable"):
        search_identity(context)


@pytest.mark.skipif(sys.platform == "win32", reason="Non-Windows identity remains unchanged")
def test_non_windows_keeps_existing_platform_observation(tmp_path):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    assert search_identity(context)["platform"] == platform.platform()


@pytest.mark.skipif(sys.platform != "win32", reason="Actual Windows subprocess creation flags")
def test_complete_search_identity_matches_across_real_process_modes(tmp_path):
    data = _data(tmp_path / "data.npz")
    raw = data.read_bytes()
    code = (
        "import json,sys; from pathlib import Path; "
        "from dsnnml.service.cnn_search_resume import search_identity; "
        "from tests.service.test_cnn_resume import _context; "
        "print(json.dumps(search_identity(_context(Path(sys.argv[1]),Path(sys.argv[2]))),sort_keys=True))"
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    values = []
    for flags in (0, subprocess.CREATE_NO_WINDOW):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code,
                                 str(tmp_path / "run"), str(data)],
                                cwd=str(Path(__file__).resolve().parents[2]), env=env,
                                creationflags=flags, capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert result.returncode == 0, result.stderr
        values.append(json.loads(result.stdout))
    assert values[0] == values[1]
    assert values[0]["platform"]["contract"] == "windows-native-runtime-v1"
    assert data.read_bytes() == raw and not list((tmp_path / "run").iterdir())
