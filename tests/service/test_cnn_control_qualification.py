"""Temporary maintainer lists only; no real policy approval or training."""

import json

import pytest

from dsnnml.service import cnn_control_qualification as qualification
from dsnnml.service import cnn_control_registry as registry
from dsnnml.service.cnn_control_plan import read_control_plan
from tests.service.test_cnn_control_preview import source
from tests.service.test_cnn_control_registry import changed, report


def manifest(plan, status="approved"):
    return {"contract": "cnn-control-maintainer-qualifications-v1", "revision": "1",
            "policies": [{**read_control_plan(plan)["policy_reference"], "status": status}]}


def test_registered_bytes_and_revocation_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "preview_cnn_control_policy", report)
    raw, plan = source()
    store = registry.CNNControlRegistry(tmp_path / "registry")
    registered = store.register(raw, plan)
    path = tmp_path / "qualifications.json"
    authority = qualification.MaintainerControlQualifications(path)
    path.write_text(json.dumps(manifest(plan)))
    qualified = qualification.inspect_qualified_control_policy(store, authority, plan)
    assert qualified["qualified"] is True and qualified["training_ready"] is False
    assert qualified["policy_bytes"] == raw
    path.write_text(json.dumps(manifest(plan, "revoked")))
    with pytest.raises(qualification.ControlQualificationError, match="qualification_revoked"):
        qualification.inspect_qualified_control_policy(store, authority, plan)
    assert store.inspect(plan) == registered  # no mutation/deletion of policy bytes
    other = changed(plan, qualification="2")
    with pytest.raises(qualification.ControlQualificationError, match="qualification_not_found"):
        authority.inspect(other)
    path.write_text(json.dumps(manifest(other)))
    assert qualification.inspect_qualified_control_policy(store, authority, other)["qualified"] is True


@pytest.mark.parametrize("fault", ["missing", "empty", "duplicate", "extra", "status", "revision", "digest", "deep", "oversize"])
def test_invalid_trust_source_is_not_approval(tmp_path, fault):
    _, plan = source()
    path = tmp_path / "qualifications.json"
    value = manifest(plan)
    if fault == "empty":
        raw = b""
    elif fault == "deep":
        raw = b"[" * 2000 + b"0" + b"]" * 2000
    elif fault == "oversize":
        raw = b" " * (256 * 1024 + 1)
    else:
        if fault == "duplicate":
            value["policies"] *= 2
        elif fault == "extra":
            value["policies"][0]["qualified"] = True
        elif fault == "status":
            value["policies"][0]["status"] = True
        elif fault == "revision":
            value["revision"] = 1
        elif fault == "digest":
            value["policies"][0]["policy_sha256"] = "not-a-digest"
        raw = json.dumps(value).encode()
    if fault != "missing":
        path.write_bytes(raw)
    with pytest.raises(qualification.ControlQualificationError, match="qualification_source_invalid"):
        qualification.MaintainerControlQualifications(path).inspect(plan)


@pytest.mark.parametrize("field", ["policy_sha256", "architecture_sha256", "initial_sha256", "target_component"])
def test_approval_for_other_scope_is_not_reusable(tmp_path, field):
    _, plan = source()
    value = manifest(plan)
    value["policies"][0][field] = "b" * 64 if field.endswith("sha256") else "LSTMBlackbox"
    path = tmp_path / "qualifications.json"
    path.write_text(json.dumps(value))
    with pytest.raises(qualification.ControlQualificationError, match="qualification_binding_mismatch"):
        qualification.MaintainerControlQualifications(path).inspect(plan)


def test_change_between_reads_rejected(tmp_path, monkeypatch):
    _, plan = source()
    path = tmp_path / "qualifications.json"
    path.write_text(json.dumps(manifest(plan)))
    original = qualification._read
    def read(*args):
        raw = original(*args)
        path.write_text(json.dumps(manifest(plan, "revoked")))
        return raw
    monkeypatch.setattr(qualification, "_read", read)
    with pytest.raises(qualification.ControlQualificationError, match="qualification_changed_during_read"):
        qualification.MaintainerControlQualifications(path).inspect(plan)
