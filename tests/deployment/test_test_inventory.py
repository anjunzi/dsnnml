import hashlib

import pytest

from scripts.audit_test_inventory import inventory


def test_inventory_never_imports_tests_and_is_not_safety_approval(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    source = b"raise RuntimeError('must not import')\nfrom tests.helper import fixture\ndef test_one(): pass\n# cuda mocked\n"
    (tests / "test_demo.py").write_bytes(source)
    (tests / "helper.py").write_text("raise RuntimeError('helper')", encoding="utf-8")
    report = inventory(tmp_path)
    assert report == inventory(tmp_path)
    assert not report["execution_performed"] and not report["safety_approved"]
    assert report["test_file_count"] == 1
    item = report["files"][0]
    assert item["sha256"] == hashlib.sha256(source).hexdigest()
    assert item["test_function_definitions"] == 1
    assert item["review_status"] == "unreviewed"
    assert "tests.helper.fixture" in item["test_helper_imports"]
    assert "device" in item["review_hints"]
    (tests / "test_demo.py").write_bytes(source + b"# changed\n")
    assert inventory(tmp_path)["test_sources_sha256"] != report["test_sources_sha256"]


def test_parse_failure_stays_unreviewed(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_broken.py").write_text("def broken(", encoding="utf-8")
    item = inventory(tmp_path)["files"][0]
    assert item["parse_error"] == "SyntaxError"
    assert item["review_status"] == "unreviewed"


def test_missing_test_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        inventory(tmp_path)
