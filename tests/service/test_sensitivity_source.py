import hashlib
import json

import pytest

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.sensitivity_source import read_sensitivity_source


class Manager:
    def __init__(self, root):
        self.root = root / "source"
        self.root.mkdir()
        (self.root / "onnx").mkdir()
        self.record = {"job_id": "source", "status": "succeeded"}
        self.order_path("source").write_text(json.dumps({"recipe_snapshot": {"nodes": []}}))
        self.model_path("source").write_bytes(b"synthetic-byte-binding-only")

    def get(self, job_id):
        return dict(self.record) if job_id == "source" else None

    def order_path(self, job_id):
        return self.root / "order.json"

    def model_path(self, job_id):
        return self.root / "onnx/blackbox_step.onnx"


def checksum(manager):
    return hashlib.sha256(manager.model_path("source").read_bytes()).hexdigest()


def test_owned_bytes_are_pinned_not_claimed_as_valid_model(tmp_path):
    manager = Manager(tmp_path)
    before = {p: p.read_bytes() for p in manager.root.rglob("*") if p.is_file()}
    raw, evidence = read_sensitivity_source(manager, "source", checksum(manager))
    assert hashlib.sha256(raw).hexdigest() == evidence["model_sha256"]
    assert not evidence["model_contract_checked"]
    assert not evidence["physical_semantics_verified"]
    assert before == {p: p.read_bytes() for p in manager.root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["missing", "failed", "hash", "order", "model_missing", "path", "changed"])
def test_source_refused(tmp_path, monkeypatch, problem):
    manager = Manager(tmp_path)
    expected = checksum(manager)
    job_id = "missing" if problem == "missing" else "source"
    if problem == "failed":
        manager.record["status"] = "failed"
    elif problem == "hash":
        expected = "0" * 64
    elif problem == "order":
        manager.order_path("source").write_text("{}")
    elif problem == "model_missing":
        manager.model_path("source").unlink()
    elif problem == "path":
        monkeypatch.setattr(manager, "model_path", lambda job: tmp_path / "elsewhere.onnx")
    elif problem == "changed":
        calls = []
        def changed(job):
            calls.append(job)
            return dict(manager.record, status="succeeded" if len(calls) == 1 else "failed")
        monkeypatch.setattr(manager, "get", changed)
    with pytest.raises(CandidateParentError):
        read_sensitivity_source(manager, job_id, expected)
