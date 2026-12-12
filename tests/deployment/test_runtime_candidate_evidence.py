"""Dependency receipt identity, with simulated metadata and no environment mutation."""

import hashlib
import sys
from types import SimpleNamespace

import pytest
import tomli

from scripts import verify_python_runtime_candidate as probe


@pytest.fixture
def simulated_runtime(monkeypatch):
    imported, closed = [], []
    monkeypatch.setattr(probe.importlib, "import_module", lambda name: imported.append(name))
    monkeypatch.setattr(tomli, "loads", lambda raw: {"project": {
        "dependencies": [], "optional-dependencies": {"service": [], "inference": []},
    }})
    monkeypatch.setattr(probe, "version", lambda name: "1.0")
    monkeypatch.setattr(probe, "metadata", lambda name: {"Requires-Python": ">=3.8"})
    storage = SimpleNamespace(remove_session=lambda: closed.append("session"),
                              engine=SimpleNamespace(dispose=lambda: closed.append("engine")))
    monkeypatch.setitem(sys.modules, "optuna", SimpleNamespace(
        storages=SimpleNamespace(RDBStorage=lambda url: storage),
        samplers=SimpleNamespace(RandomSampler=lambda seed: None),
        create_study=lambda **kwargs: SimpleNamespace(trials=[]),
    ))
    return imported, closed


@pytest.mark.parametrize("mutate", [False, True])
def test_receipt_hashes_the_bytes_actually_checked(tmp_path, monkeypatch, simulated_runtime, mutate):
    path = tmp_path / "candidate.txt"
    original = b"probe-fixture==1.0\n"
    path.write_bytes(original)

    def installed_version(name):
        assert name == "probe-fixture"
        if mutate:
            path.write_bytes(b"unexamined-fixture==99.0\n")
        return "1.0"

    monkeypatch.setattr(probe, "version", installed_version)
    result = probe.inspect_candidate(path)
    assert result["candidate_sha256"] == hashlib.sha256(original).hexdigest()
    assert result["packages"] == [{"package": "probe-fixture", "version": "1.0"}]
    assert not result["production_approved"] and not result["training_executed"]
    assert simulated_runtime[1] == ["session", "engine"]


@pytest.mark.parametrize("content", [
    "probe-fixture", "probe-fixture>=1", "probe-fixture==1.*", "probe-fixture==1,!=2",
    "probe-fixture @ https://example.invalid/package.whl", "probe-fixture[extra]==1",
    "probe-fixture==1; python_version >= '3.8'", "", "# only comments\n",
    "probe-fixture==1\nprobe_fixture==1\n",
])
def test_candidate_requires_nonempty_unambiguous_fixed_pins(tmp_path, simulated_runtime, content):
    path = tmp_path / "candidate.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="exact|duplicate|empty"):
        probe.inspect_candidate(path)
    assert simulated_runtime[0] == []


@pytest.mark.parametrize("fault", ["version", "python"])
def test_mismatch_refused_before_native_imports(tmp_path, monkeypatch, simulated_runtime, fault):
    path = tmp_path / "candidate.txt"
    path.write_text("probe-fixture==1\n", encoding="utf-8")
    if fault == "version":
        monkeypatch.setattr(probe, "version", lambda name: "2")
    else:
        monkeypatch.setattr(probe, "metadata", lambda name: {"Requires-Python": ">=99"})
    with pytest.raises(ValueError, match="mismatch"):
        probe.inspect_candidate(path)
    assert simulated_runtime[0] == []


def test_cli_preserves_existing_report_before_inspection(tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    report.write_bytes(b"original evidence")
    monkeypatch.setattr(sys, "argv", ["probe", "--requirements", "missing.txt", "--report", str(report)])
    monkeypatch.setattr(probe, "inspect_candidate", lambda path: pytest.fail("must not inspect"))
    with pytest.raises(ValueError, match="existing report"):
        probe.main()
    assert report.read_bytes() == b"original evidence"
