"""Synthetic stopped-source receipts; not proof of real process ownership."""

import hashlib
import json

import pytest

from dsnnml.service.cnn_parallel_recovery import prepare_parallel_retry_admission
from tests.service.test_cnn_parallel_stopped_authority import prepared


def test_unsealed_source_requires_exact_hard_exit_receipt(tmp_path):
    repository, records, _, attempt = prepared(tmp_path)
    journal_path = attempt / "parallel-search-state.json"
    state = json.loads(journal_path.read_bytes())
    state["phase"] = "running"
    state["worker_exits"] = None
    raw = json.dumps(state).encode()
    journal_path.write_bytes(raw)
    receipt_path = attempt / "parallel-supervised-exit.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["journal_sha256"] = hashlib.sha256(raw).hexdigest()
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    order = records["root"]["order"]
    with pytest.raises(ValueError):
        prepare_parallel_retry_admission(repository, tmp_path, "root", order)
    receipt["kind"] = "cnn_parallel_hard_exit"
    receipt["tree_observation"]["exitcode"] = 23
    receipt["commit_window"] = {"observations": [], "checkpoint_bytes": 0, "recovery_authorized": False}
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    before = {str(p): p.read_bytes() for p in attempt.rglob("*") if p.is_file()}
    result = prepare_parallel_retry_admission(repository, tmp_path, "root", order)
    assert result["plan"]["prior_elapsed_seconds"] == 10.
    assert result["plan"]["actions"][0]["action"] == "start"
    assert not result["resume_authorized"]
    assert before == {str(p): p.read_bytes() for p in attempt.rglob("*") if p.is_file()}
    receipt["commit_window"]["checkpoint_bytes"] = 1
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="sealed checkpoint window differs"):
        prepare_parallel_retry_admission(repository, tmp_path, "root", order)
    receipt["commit_window"]["checkpoint_bytes"] = 0
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    # A checkpoint manifest appearing outside the parent's recorded generation
    # must not be silently used, even with a matching supervisor receipt.
    directory = attempt / "trial-001/checkpoints/in_progress"
    directory.mkdir(parents=True)
    (directory / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecorded"):
        prepare_parallel_retry_admission(repository, tmp_path, "root", order)
