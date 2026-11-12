"""Source-only admission observation, no child creation, no training."""

import pytest

from dsnnml.service.cnn_parallel_recovery import prepare_parallel_retry_admission
from tests.service.test_cnn_parallel_stopped_authority import prepared


def test_source_preview_never_reads_or_creates_a_child(tmp_path):
    repository, records, _, _ = prepared(tmp_path)
    original = repository.get_run_with_order
    reads = []
    def read(name):
        reads.append(name)
        assert name == "root", "admission must not need a child Run"
        return original(name)
    repository.get_run_with_order = read
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = prepare_parallel_retry_admission(repository, tmp_path, "root", records["root"]["order"])
    assert reads and set(result["contexts"]) == {"root"}
    assert [r["run"]["job_id"] for r in result["records"]] == ["root"]
    assert result["plan"]["prior_elapsed_seconds"] == 10.
    assert not result["resume_authorized"]
    assert result["plan"]["actions"][0]["action"] == "start"
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    records["root"]["run"]["status"] = "running"
    with pytest.raises(ValueError):
        result["recheck"]()


def test_wrong_order_or_nonfailed_source_cannot_pass(tmp_path):
    repository, records, _, _ = prepared(tmp_path)
    with pytest.raises(ValueError, match="order differs"):
        prepare_parallel_retry_admission(repository, tmp_path, "root", {})
    records["root"]["run"]["status"] = "succeeded"
    with pytest.raises(ValueError):
        prepare_parallel_retry_admission(repository, tmp_path, "root", records["root"]["order"])
