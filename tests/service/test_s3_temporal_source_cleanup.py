"""Synthetic source ownership settles independently of child stop evidence."""

import json
from copy import deepcopy
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import node_runner, node_worker, order_repository, s3_temporal_recovery
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service import test_s3_temporal_lineage as helper


@pytest.mark.parametrize("failure", [None, "PODReducer", "LSTMBlackbox"])
def test_supervised_source_settles_returned_invocation(tmp_path, monkeypatch, failure):
    stored, events = {}, []
    token = object()

    def reserve(**kwargs):
        stored.update(deepcopy(kwargs["initial_run"]))

    def update(value):
        events.append(("status", value["status"]))
        stored.update(deepcopy(value))

    repository = SimpleNamespace(reserve=reserve, upsert_run=update,
        get_run=lambda name: deepcopy(stored), get_run_with_order=lambda name: {"run": deepcopy(stored)})
    monkeypatch.setattr(order_repository, "ProductionOrderRepository", lambda path: repository)
    monkeypatch.setattr(helper, "source", lambda path: SimpleNamespace(to_dict=lambda: {"synthetic": True}))
    monkeypatch.setattr(helper, "build_production_node_runner_registry", lambda component: object())
    monkeypatch.setattr(helper, "StageManifestStore", lambda path: object())
    def context_for(order, jobs, run_id, *, component="PODReducer", upstream=None):
        runtime = node_runner.NodeRuntimeResources.from_local_workspace("source", tmp_path / "jobs/source")
        return SimpleNamespace(stage_id="stage-1", node_id=component, runtime=runtime,
                               envelope=SimpleNamespace(component=component))

    monkeypatch.setattr(s3_temporal_recovery, "context_for", context_for)
    monkeypatch.setattr(node_runner, "NodeExecutionRequest", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(authority, "begin", lambda *args: token)
    error = OSError("synthetic source " + str(failure) + " execution failure")

    def execute(registry, request, **kwargs):
        component = request.envelope.component
        events.append(("execute", component))
        assert request.runtime.metadata["ordinary_launch_token"] is token
        assert stored["status"] == "running"
        if failure == component:
            raise error
        return SimpleNamespace(output_artifacts={"coefficients": "synthetic-coefficients"})

    def returned(value):
        assert value is token
        events.append(("returned",))

    monkeypatch.setattr(node_worker, "NodeProcessExecutor", lambda **kwargs: SimpleNamespace(execute=execute))
    monkeypatch.setattr(authority, "returned", returned)
    if failure is None:
        _, jobs, records = helper.completed(tmp_path, supervised=True)
        assert jobs == tmp_path / "jobs" and records == [{"run": stored}]
    else:
        with pytest.raises(OSError) as caught:
            helper.completed(tmp_path, supervised=True)
        assert caught.value is error
    components = ["PODReducer"] if failure == "PODReducer" else ["PODReducer", "LSTMBlackbox"]
    assert events == [("status", "running")] + [("execute", c) for c in components] + [
        ("returned",), ("status", "failed")]
    assert stored["status"] == "failed" and not list((tmp_path / "jobs/source").rglob("*.pt"))


@pytest.mark.parametrize("unresolved", [False, True])
def test_real_source_return_does_not_fabricate_network_stop_proof(tmp_path, monkeypatch, unresolved):
    original = node_worker.NodeProcessExecutor.execute
    error = OSError("synthetic owner failure before network execution")
    called = []

    def execute(executor, registry, request, **kwargs):
        called.append(request.envelope.component)
        if request.envelope.component == "LSTMBlackbox":
            if unresolved:
                token = request.runtime.metadata["ordinary_launch_token"]
                authority.prepare(token, "node", json.dumps(request.to_dict()))
            raise error
        return original(executor, registry, request, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(node_worker.NodeProcessExecutor, "execute", execute)
        with pytest.raises(OSError) as caught:
            helper.completed(tmp_path, supervised=True)
    assert caught.value is error and called == ["PODReducer", "LSTMBlackbox"]
    jobs = tmp_path / "jobs"
    repository = order_repository.ProductionOrderRepository(jobs)
    record = repository.get_run_with_order("source")
    run, order = record["run"], record["order"]
    assert run["status"] == "failed" and run[authority.FIELD]["returned"] is True
    entries = list(run[authority.FIELD]["processes"].values())
    assert len(entries) == (2 if unresolved else 1)
    assert next(e for e in entries if e["node_id"] == "pod")["state"] == "stopped"
    before = helper.snapshot(jobs / "source")
    assert not list((jobs / "source").rglob("*-resume.json"))
    if unresolved:
        assert next(e for e in entries if e["node_id"] == "network")["state"] == "intent"
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, "source", order)
    else:
        guard = authority.prepare_recovery(repository, "source", order)
        assert guard["ordinary_recovery"]["temporal_pod_ready"]["recovery_authorized"] is False
        guard["recheck"]()
    assert helper.snapshot(jobs / "source") == before
