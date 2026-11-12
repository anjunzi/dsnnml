import json

import pytest

from scripts.audit_execution_context import INPUT_DIRS, require_unchanged, snapshot, write_report


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='example'\n", encoding="utf-8")
    for name in INPUT_DIRS:
        (root / name).mkdir()
    (root / "dsnnml/model.py").write_bytes(b"# model\n")
    return root


def test_reports_are_observations_not_execution_proof(source, tmp_path):
    evidence = tmp_path / "old.xml"
    evidence.write_bytes(b"<testsuites/>")
    report = snapshot(source, [evidence])
    assert not report["historical_evidence_execution_bound"]
    assert report["observed_evidence"][0]["size"] == 13
    require_unchanged(report, snapshot(source))


@pytest.mark.parametrize("name", ["dsnnml/model.py", "scripts/runner.py", "tests/test_model.py",
                                 "contracts/test.json", "configs/model.yaml", "requirements-py38.txt"])
def test_relevant_input_change_invalidates_context(source, name):
    before = snapshot(source)
    (source / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed during execution"):
        require_unchanged(before, snapshot(source))


def test_generated_cache_is_ignored(source):
    before = snapshot(source)
    cache = source / "dsnnml/__pycache__"
    cache.mkdir()
    (cache / "model.pyc").write_bytes(b"generated")
    require_unchanged(before, snapshot(source))


def test_environment_change_invalidates_context(source, monkeypatch):
    before = snapshot(source)
    monkeypatch.setattr("scripts.audit_execution_context.platform.python_version", lambda: "changed")
    with pytest.raises(ValueError, match="changed during execution"):
        require_unchanged(before, snapshot(source))


def test_missing_inputs_do_not_produce_success(source):
    (source / "contracts").rmdir()
    with pytest.raises(ValueError, match="missing"):
        snapshot(source)


def test_evidence_missing_is_rejected(source, tmp_path):
    with pytest.raises(ValueError, match="existing regular file"):
        snapshot(source, [tmp_path / "missing"])


def test_report_cannot_overwrite_existing_evidence(tmp_path):
    path = tmp_path / "report.json"
    write_report(path, {"original": True})
    with pytest.raises(FileExistsError):
        write_report(path, {"original": False})
    assert json.loads(path.read_text("utf-8")) == {"original": True}
