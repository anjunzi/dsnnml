"""The synthetic completed-phase helper must settle failed invocations too."""

import json
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from tests.service import test_temporal_pretraining_execution as helper


@pytest.mark.parametrize("failure", [None, "PODReducer", "LSTMBlackbox"])
def test_completed_phase_helper_settles_returned_invocation(tmp_path, monkeypatch, failure):
    jobs = tmp_path / "jobs"
    source = jobs / "source"
    source.mkdir(parents=True)
    retained = source / "evidence.bin"
    retained.write_bytes(b"synthetic retained evidence")
    events = []
    registered = {"job_id": "pending-child", "status": "running", "immutable": "keep"}
    stored = dict(registered)
    token = object()
    repository = SimpleNamespace(
        get_run=lambda run_id: dict(stored),
        upsert_run=lambda value: (events.append(("settled", dict(value))), stored.update(value)),
    )
    monkeypatch.setattr(helper, "started_retry", lambda path: ({}, jobs, repository, registered, token))
    monkeypatch.setattr(helper, "node_context", lambda *args, component="PODReducer", **kwargs: component)
    monkeypatch.setattr(helper, "StageManifestStore", lambda path: object())
    error = OSError("synthetic " + str(failure) + " execution failure")
    result = SimpleNamespace(output_artifacts={"coefficients": "synthetic-coefficients"})

    def execute(component, store):
        events.append(("execute", component))
        assert stored["status"] == "running"
        if component == failure:
            raise error
        return result

    def returned(value):
        assert value is token
        events.append(("returned",))

    monkeypatch.setattr(helper, "execute", execute)
    monkeypatch.setattr(helper.authority, "returned", returned)
    if failure is None:
        actual = helper.completed_phase_retry(tmp_path)
        assert actual == (jobs, registered, "LSTMBlackbox", result)
    else:
        with pytest.raises(OSError) as caught:
            helper.completed_phase_retry(tmp_path)
        assert caught.value is error
    expected = ["PODReducer"] if failure == "PODReducer" else ["PODReducer", "LSTMBlackbox"]
    assert events == [("execute", component) for component in expected] + [
        ("returned",), ("settled", {**registered, "status": "failed"})]
    assert retained.read_bytes() == b"synthetic retained evidence"
    assert stored == {**registered, "status": "failed"}


@pytest.mark.parametrize("case", ["before_training", "after_checkpoint"])
@pytest.mark.parametrize("settlement", ["returned", "status"])
def test_shared_phase_source_is_restored_even_if_settlement_fails(tmp_path, monkeypatch, case, settlement):
    jobs = tmp_path / "jobs"
    pointer = jobs / "source/stages/pod.json"
    pointer.parent.mkdir(parents=True)
    original = b'{"synthetic": true}'
    pointer.write_bytes(original)
    run_id = "lstm-reject-source_changed" if case == "before_training" else "changed-after-epoch"
    registered = {"job_id": run_id, "status": "running"}
    token = object()
    events = []
    failure = RuntimeError("synthetic settlement failed: " + settlement)

    def returned(value):
        assert value is token
        events.append("returned")
        if settlement == "returned":
            raise failure

    def update(value):
        assert value["status"] == "failed"
        events.append("status")
        raise failure

    repository = SimpleNamespace(get_run=lambda run: dict(registered), upsert_run=update)
    context = SimpleNamespace(component="LSTMBlackbox", node_id="network", stage_id="stage-2",
                              runtime=SimpleNamespace(run_id=run_id), envelope=object())
    monkeypatch.setattr(helper, "start_from", lambda source, child: ({}, jobs, repository, registered, token))
    monkeypatch.setattr(helper, "node_context", lambda *args, **kwargs: context)
    monkeypatch.setattr(helper, "StageManifestStore", lambda path: object())
    monkeypatch.setattr(helper.authority, "returned", returned)
    calls = []

    def execute(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            return SimpleNamespace(output_artifacts={"coefficients": "synthetic-coefficients"})
        assert pointer.read_bytes() == original + b" "
        raise helper.NodeExecutionError(context, OSError("synthetic source changed"))

    monkeypatch.setattr(helper, "execute", execute)
    if case == "after_checkpoint":
        def checkpoint_failure(*args, **kwargs):
            pointer.write_bytes(original + b" ")
            progress = jobs / run_id / "checkpoints/in_progress"
            progress.mkdir(parents=True)
            (progress / "synthetic.pt").write_bytes(b"synthetic checkpoint stand-in")
            (progress / "synthetic-resume.json").write_text(
                json.dumps({"completed_epoch": 1, "checkpoint_file": "synthetic.pt"}), encoding="utf-8")
            raise helper.NodeExecutionError(context, OSError("synthetic source changed after checkpoint"))

        monkeypatch.setattr(helper, "NodeExecutionRequest", lambda **kwargs: object())
        monkeypatch.setattr(helper, "NodeProcessExecutor", lambda **kwargs: SimpleNamespace(execute=checkpoint_failure))
    with pytest.raises(RuntimeError) as caught:
        if case == "before_training":
            helper.test_lstm_refuses_changed_phase_or_own_pod_before_training(None, "source_changed")
        else:
            helper.test_phase_change_after_checkpoint_commit_preserves_partial_without_success(None)
    assert caught.value is failure
    assert events == (["returned"] if settlement == "returned" else ["returned", "status"])
    assert pointer.read_bytes() == original
