import copy
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.sensitivity_report_store import SensitivityReportStore
from dsnnml.service.sensitivity_source import _digest


def report():
    value = {"contract": "service-sensitivity-evaluation-v1", "report": {"中文": "结果"},
             "persisted": False, "created_jobs": 0}
    value["report_sha256"] = _digest(value)
    return value


def test_atomic_report_reopens_and_replays(tmp_path):
    store = SensitivityReportStore(tmp_path / "reports")
    value = report()
    before = copy.deepcopy(value)
    key = store.put(value)
    assert store.put(value) == key
    assert value == before
    assert SensitivityReportStore(store.root).get(key) == value
    assert [p.name for p in store.root.iterdir()] == [key + ".json"]


def test_corruption_missing_and_traversal_refused(tmp_path):
    store = SensitivityReportStore(tmp_path / "reports")
    with pytest.raises(ValueError):
        store.get("../other")
    with pytest.raises(FileNotFoundError):
        store.get("0" * 64)
    value = report()
    key = store.put(value)
    (store.root / (key + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        store.get(key)
    with pytest.raises(ValueError):
        store.put(value)


def test_bad_digest_never_creates_directory(tmp_path):
    store = SensitivityReportStore(tmp_path / "reports")
    value = report()
    value["created_jobs"] = 1
    with pytest.raises(ValueError):
        store.put(value)
    assert not store.root.exists()


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_failed_publish_leaves_no_downloadable_or_pending_file(tmp_path, monkeypatch, operation):
    from dsnnml.service import analysis_report_store as module

    store = SensitivityReportStore(tmp_path / "reports")
    def fail(*args, **kwargs):
        raise OSError("injected publish failure")
    monkeypatch.setattr(module.os, operation, fail)
    with pytest.raises(OSError, match="publish failure"):
        store.put(report())
    assert list(store.root.iterdir()) == []


def test_two_identical_publishers_produce_one_valid_report(tmp_path):
    # Two tiny writers test identity/atomicity, not throughput or capacity.
    root = tmp_path / "reports"
    value = report()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: SensitivityReportStore(root).put(value), range(2)))
    assert results[0] == results[1]
    assert SensitivityReportStore(root).get(results[0]) == value
    assert len(list(root.iterdir())) == 1
