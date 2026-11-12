"""Evidence indexing is not an assertion that unlisted tests fail."""

import hashlib
import json

import pytest

from scripts import audit_acceptance_evidence as module
from scripts.audit_acceptance_evidence import reconcile


def test_unlisted_is_not_indexed_not_failed():
    report = reconcile({"tests/test_a.py": "a"}, {})
    assert report["counts"]["not_indexed"] == 1
    assert report["execution_performed"] is False


def test_current_partial_selection_is_retained():
    record = {"path": "tests/test_a.py", "sha256": "a", "selection": "not cuda"}
    report = reconcile({record["path"]: "a"}, {"ledger": {
        "files": [record], "limitations": ["CPU only"]}})
    item = report["files"][0]
    assert item["status"] == "indexed_current"
    assert item["references"][0]["record"]["selection"] == "not cuda"
    assert item["references"][0]["ledger_limitations"] == ["CPU only"]


def test_stale_digest_does_not_count_as_current():
    report = reconcile({"tests/test_a.py": "new"}, {"ledger": {"files": [
        {"path": "tests/test_a.py", "sha256": "old"}]}})
    assert report["counts"]["stale_or_conflicting_index"] == 1


def test_modes_preserve_batch_without_summing_pass_counts():
    report = reconcile({"tests/test_a.py": "a"}, {"ledger": {"modes": [
        {"batch": "B1", "passed": 30, "files": [
            {"path": "tests/test_a.py", "sha256": "a"}]}]}})
    assert report["counts"]["indexed_current"] == 1
    assert report["files"][0]["references"][0]["context"]["batch"] == "B1"
    assert "passed" not in report["counts"]


def test_conflicting_references_are_not_silently_overwritten():
    files = [{"path": "tests/test_a.py", "sha256": value} for value in ("a", "old")]
    report = reconcile({"tests/test_a.py": "a"}, {"ledger": {"files": files}})
    assert report["files"][0]["status"] == "stale_or_conflicting_index"
    assert len(report["files"][0]["references"]) == 2


def test_removed_test_reference_stays_visible():
    report = reconcile({}, {"ledger": {"files": [
        {"path": "tests/test_removed.py", "sha256": "a"}]}})
    assert "tests/test_removed.py" in report["references_without_current_test_file"]


def test_audit_reads_real_files_without_importing_tests(tmp_path, monkeypatch):
    tests = tmp_path / "tests"
    tests.mkdir()
    source = b"raise RuntimeError('must not import')\n"
    (tests / "test_owned.py").write_bytes(source)
    design = tmp_path / "design"
    design.mkdir()
    raw = json.dumps({"files": [{"path": "tests/test_owned.py",
                                "sha256": hashlib.sha256(source).hexdigest()}]}).encode()
    (design / "ledger.json").write_bytes(raw)
    monkeypatch.setattr(module, "LEDGERS", ("ledger.json",))
    report = module.audit(tmp_path)
    assert report["counts"]["indexed_current"] == 1
    assert report["ledger_sha256"]["ledger.json"] == hashlib.sha256(raw).hexdigest()
    assert (tests / "test_owned.py").read_bytes() == source
    assert not (tests / "__pycache__").exists()


def test_missing_test_root_is_not_empty_success(tmp_path):
    with pytest.raises(ValueError, match="tests directory is missing"):
        module.audit(tmp_path)


def test_missing_ledger_is_not_silently_ignored(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr(module, "LEDGERS", ("missing.json",))
    with pytest.raises(FileNotFoundError):
        module.audit(tmp_path)
