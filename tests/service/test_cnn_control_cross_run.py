"""Trusted internal adapter cross-Run recovery, not public retry admission."""

import json
from dataclasses import FrozenInstanceError

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_control import CNNControlResumeBinding, CNNControlSession
from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from tests.service.test_cnn_control_adapter import session_for
from tests.service.test_cnn_resume import _context, _data, _Interrupt, _same_training, _store


def resume_session(origin, context, source):
    # Test-only fixed callback: does not prove persistent budget admission.
    return CNNControlSession(origin.initial, origin.policy, lambda: 30.,
        resume_binding=CNNControlResumeBinding(context.runtime.run_id, source))


def test_explicit_routing_cannot_change_control_identity_or_allow_fresh(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    parent = _context(tmp_path / "parent", data)
    original = session_for(parent)
    child = _context(tmp_path / "child", data, source="parent")
    session = resume_session(original, child, "parent")
    assert session.fingerprint == original.fingerprint
    session.validate_context(child, _parameters(child))
    with pytest.raises(ValueError, match="verified checkpoint"):
        session.attach(None, None)
    child.runtime.metadata["resume_source_run_id"] = "other"
    with pytest.raises(ValueError):
        session.validate_context(child, _parameters(child))
    with pytest.raises(FrozenInstanceError):
        session._resume_binding.source_run_id = "other"
    with pytest.raises(ValueError):
        CNNControlResumeBinding("child", "../parent")
    with pytest.raises(ValueError):
        CNNControlResumeBinding("parent", "parent")
    child.runtime.metadata["resume_source_run_id"] = "parent"
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("no fresh fallback"))
    with pytest.raises(ValueError, match="source checkpoint rejected"):
        execute_cnn_field(child, _controller=resume_session(original, child, "parent"))


def test_two_generations_match_continuous_controlled_training(tmp_path):
    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 3, "channels": [2], "batch_size": 9}
    baseline = _context(tmp_path / "baseline", data, parameters=parameters)
    baseline.runtime.metadata["defer_cnn_checkpoint_cleanup"] = True
    expected = execute_cnn_field(baseline, _controller=session_for(baseline))
    parent = _context(tmp_path / "parent", data, parameters=parameters)
    parent.cancellation_token = _Interrupt(point="cnn_epoch_complete", occurrence=1)
    origin = session_for(parent)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(parent, _controller=origin)
    original_files = {str(p): p.read_bytes() for p in _store(parent).root.iterdir() if p.is_file()}
    child = _context(tmp_path / "child", data, source="parent", parameters=parameters)
    child.cancellation_token = _Interrupt(point="cnn_epoch_complete", occurrence=1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(child, _controller=resume_session(origin, child, "parent"))
    child_checkpoint, status = _store(child).load(_store(child).root)
    assert status == "restored" and child_checkpoint["completed_epoch"] == 2
    assert child_checkpoint["control_decision"]["outcome"] == "accepted"
    assert original_files == {str(p): p.read_bytes() for p in _store(parent).root.iterdir() if p.is_file()}
    final = _context(tmp_path / "final", data, source="child", parameters=parameters)
    final.runtime.metadata["defer_cnn_checkpoint_cleanup"] = True
    result = execute_cnn_field(final, _controller=resume_session(origin, final, "child"))
    assert result.outputs["summary"]["resumed_from_epoch"] == 2
    assert result.outputs["summary"]["resume_source_job_id"] == "child"
    _same_training(expected, result)
    actual_payload, _ = _store(final).load(_store(final).root)
    expected_payload, _ = _store(baseline).load(_store(baseline).root)
    assert actual_payload["history"] == expected_payload["history"]
    assert json.loads(actual_payload["control_snapshot"])["identity"]["run_id"] == "parent"
    for name, tensor in expected_payload["model_state_dict"].items():
        assert torch.equal(actual_payload["model_state_dict"][name], tensor)
    assert actual_payload["optimizer_state_dict"]["param_groups"] == expected_payload["optimizer_state_dict"]["param_groups"]
    for key, moments in expected_payload["optimizer_state_dict"]["state"].items():
        for name, tensor in moments.items():
            assert torch.equal(actual_payload["optimizer_state_dict"]["state"][key][name], tensor)
