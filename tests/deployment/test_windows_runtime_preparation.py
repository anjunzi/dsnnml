"""Fake files only; never touch an interpreter's DLLs or system runtime."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts import prepare_windows_native_runtime as prep


@pytest.fixture
def environment(tmp_path, monkeypatch):
    targets = {"Lib/a.dll": b"first", "Lib/b.dll": b"second"}
    for name, data in targets.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr(prep, "TARGETS", {n: hashlib.sha256(d).hexdigest() for n, d in targets.items()})
    monkeypatch.setattr(prep, "current_environment", lambda _: tmp_path)
    return tmp_path


def test_preview_never_probes_or_mutates(environment, monkeypatch, capsys):
    monkeypatch.setattr(prep, "probe_system_runtime", lambda: pytest.fail("probe started"))
    assert prep.main(["--expected-environment", str(environment)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["action"] == "preview" and not report["acceptance_verified"]
    assert all(row["state"] == "original" for row in prep.inspect(environment))


def test_apply_idempotent_and_restore_preserves_exact_bytes(environment, monkeypatch):
    monkeypatch.setattr(prep, "probe_system_runtime", lambda: {"test": True})
    before = {p.name: p.read_bytes() for p in (environment / "Lib").iterdir()}
    args = ["--expected-environment", str(environment)]
    prep.main(args + ["--apply"])
    prep.main(args + ["--apply"])
    assert all(row["state"] == "preserved" for row in prep.inspect(environment))
    prep.main(args + ["--restore"])
    prep.main(args + ["--restore"])
    assert before == {p.name: p.read_bytes() for p in (environment / "Lib").iterdir()}


@pytest.mark.parametrize("fault", ["checksum", "missing", "both", "lock"])
def test_invalid_state_refuses_without_touching_first_file(environment, fault):
    second = environment / "Lib/b.dll"
    if fault == "checksum":
        second.write_bytes(b"unknown")
    elif fault == "missing":
        second.unlink()
    elif fault == "both":
        Path(str(second) + prep.SUFFIX).write_bytes(second.read_bytes())
    else:
        (environment / ".dsnnml-native-runtime.lock").write_text("other owner")
    with pytest.raises((ValueError, FileExistsError)):
        prep.change(environment)
    assert (environment / "Lib/a.dll").read_bytes() == b"first"


def test_failed_probe_prevents_all_mutation(environment, monkeypatch):
    def failed():
        raise ValueError("system runtime probe failed")
    monkeypatch.setattr(prep, "probe_system_runtime", failed)
    with pytest.raises(ValueError, match="probe"):
        prep.main(["--expected-environment", str(environment), "--apply"])
    assert all(row["state"] == "original" for row in prep.inspect(environment))


def test_partial_rename_can_be_restored(environment, monkeypatch):
    original = Path.rename
    def rename(path, destination):
        if path.name == "b.dll":
            raise PermissionError("file in use")
        return original(path, destination)
    with monkeypatch.context() as context:
        context.setattr(Path, "rename", rename)
        with pytest.raises(PermissionError):
            prep.change(environment)
    assert [r["state"] for r in prep.inspect(environment)] == ["preserved", "original"]
    prep.change(environment, restore=True)
    assert [r["state"] for r in prep.inspect(environment)] == ["original", "original"]


def test_escape_rejected_before_read(environment):
    with pytest.raises(ValueError, match="escapes"):
        prep.owned_path(environment, "../outside.dll")


@pytest.mark.parametrize("case", ["base", "wrong", "relative", "missing_config", "system_packages"])
def test_interpreter_environment_identity_rejected(tmp_path, monkeypatch, case):
    (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = false")
    monkeypatch.setattr(prep.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(prep.sys, "base_prefix", str(tmp_path.parent))
    monkeypatch.setattr(prep.sys, "platform", "win32")
    monkeypatch.setattr(prep.sys, "version_info", (3, 8, 10))
    expected = tmp_path
    if case == "base":
        monkeypatch.setattr(prep.sys, "base_prefix", str(tmp_path))
    elif case == "wrong":
        expected = tmp_path / "other"
    elif case == "relative":
        expected = Path("relative")
    elif case == "missing_config":
        (tmp_path / "pyvenv.cfg").unlink()
    else:
        (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = true")
    with pytest.raises(ValueError):
        prep.current_environment(expected)


def test_hardlink_and_symbolic_path_are_rejected(environment, monkeypatch):
    source = environment / "Lib/a.dll"
    os.link(source, environment / "duplicate")
    with pytest.raises(ValueError, match="hardlinked"):
        prep.inspect(environment)
    (environment / "duplicate").unlink()
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p == source or original(p))
    with pytest.raises(ValueError, match="links/reparse"):
        prep.inspect(environment)
