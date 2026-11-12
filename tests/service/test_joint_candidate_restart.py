"""Explicit no-progress restart, minimal authorized CPU and fail-closed cases."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_joint_candidate_admission import register
from tests.service.test_joint_candidate_assessment import real_parent
from tests.service.test_joint_candidate_execution import setup
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401


@pytest.fixture(scope="module")
def failed_case(tmp_path_factory, joint_case):  # noqa: F811
    root = tmp_path_factory.mktemp("joint-restart")
    app = create_app(jobs_dir=root / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        parent, recipe, ref = setup(manager.jobs_dir, joint_case[2])
        real_parent(parent, recipe, joint_case[1])
        order = json.loads(manager.order_path("parent").read_text(encoding="utf-8"))
        order["order_id"] = "parent-order"
        register(manager, "parent", order, "succeeded")
        with pytest.MonkeyPatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("controlled dispatch failure before epoch")
            patch.setattr(manager._pool, "submit", fail)
            response = client.post("/jobs/parent/candidates", json=dict(artifact=ref.to_dict(),
                reason="candidate before dispatch", epochs=2, batch_size=7, device="cpu", idempotency_key="first"))
        assert response.status_code == 409, response.text
        failed = next(run for run in manager._orders.list_runs() if run["job_id"] != "parent")
        assert failed["status"] == "failed"
        yield client, manager, failed["job_id"], dict(mode="from_parent", reason="显式从固定父重新开始", idempotency_key="restart-one")


def test_explicit_restart_new_order_default_spawn_and_replay(failed_case, monkeypatch):
    client, manager, source, body = failed_case
    before = file_bytes(manager._job_dir(source))
    parent_before = file_bytes(manager._job_dir("parent"))
    count = len(manager._orders.list_runs())
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", lambda *a, **k: pytest.fail("file preview loaded tensors"))
        report = client.post(f"/jobs/{source}/restart/validate", json=body)
    assert report.status_code == 200 and report.json()["eligible"], report.text
    assert len(manager._orders.list_runs()) == count
    assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
    response = client.post(f"/jobs/{source}/restart", json=body)
    assert response.status_code == 202 and not response.json()["idempotent_replay"], response.text
    created = response.json()
    done = terminal(manager, created["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    old = manager._orders.get_run_with_order(source)["order"]
    order = manager._orders.get_run_with_order(done["job_id"])["order"]
    assert old["order_id"] != order["order_id"]
    assert {**old, "order_id": order["order_id"]} == order
    assert not done["source_job_id"] and done["attempt"] == 1 and done["root_job_id"] == done["job_id"]
    assert done["summary"]["resumed_from_epoch"] == 0 and not done["summary"]["resume_source_job_id"]
    assert done["summary"]["restart"] == done["restart"] == created["restart"]
    assert client.get(f'/jobs/{done["job_id"]}').json()["restart"] == done["restart"]
    card = client.get(f'/jobs/{done["job_id"]}/card').json()
    assert card["model_contract"]["restart"] == done["restart"]
    for suffix in ("restart/validate", "restart"):
        again = client.post(f"/jobs/{source}/{suffix}", json=body)
        assert again.status_code in {200, 202} and again.json()["idempotent_replay"], again.text
        conflict = client.post(f"/jobs/{source}/{suffix}", json={**body, "reason": "other reason"})
        if suffix.endswith("validate"):
            assert not conflict.json()["eligible"] and conflict.json()["issues"][0]["code"] == "JOB_RESTART_CONFLICT"
        else:
            assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "JOB_RESTART_CONFLICT"
    assert len(manager._orders.list_runs()) == count + 1
    assert file_bytes(manager._job_dir(source)) == before and file_bytes(manager._job_dir("parent")) == parent_before
    refs = client.get(f"/jobs/{source}/references").json()
    assert any(item["json_pointer"] == "/restart/source_job_id" for item in refs["references"])


def test_restart_own_epoch_retry_preserves_origin_and_original_replay(failed_case, monkeypatch):
    client, manager, source, body = failed_case
    body = {**body, "idempotency_key": "restart-then-retry"}
    apply = manager._apply_acceptance
    with monkeypatch.context() as patch:
        def fail(*a, **k):
            raise RuntimeError("controlled restart terminal failure")
        patch.setattr(manager, "_apply_acceptance", fail)
        response = client.post(f"/jobs/{source}/restart", json=body)
        assert response.status_code == 202, response.text
        failed = terminal(manager, response.json()["job_id"])
        assert failed["status"] == "failed"
    assert manager._apply_acceptance == apply
    probe = client.post(f'/jobs/{failed["job_id"]}/restart/validate', json=body).json()
    assert not probe["eligible"] and probe["issues"][0]["code"] == "JOINT_RESTART_PROGRESS_PRESENT"
    response = client.post(f'/jobs/{failed["job_id"]}/retry', json={"idempotency_key": "deliver-only", "reason": "finish"})
    assert response.status_code == 202, response.text
    done = terminal(manager, response.json()["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    assert done["summary"]["resumed_from_epoch"] == 2
    assert done["summary"]["restart"] == done["restart"] == failed["restart"]
    assert done["source_job_id"] == failed["job_id"] and done["restart"]["source_job_id"] == source
    replay = client.post(f"/jobs/{source}/restart", json=body)
    assert replay.status_code == 202 and replay.json()["job_id"] == failed["job_id"]
    assert replay.json()["status"] == "failed" and replay.json()["idempotent_replay"]


@pytest.mark.parametrize("fault", ["pending", "succeeded", "canceled", "marker", "retry_source", "disk",
    "pointer", "orphan_pt", "completed_stage", "malformed_stage", "card", "parent", "data", "process"])
def test_restart_fail_closed_without_reservation(failed_case, monkeypatch, fault):
    client, manager, source, body = failed_case
    original = deepcopy(manager.get(source))
    parent = deepcopy(manager.get("parent"))
    directory = manager._job_dir(source)
    status_path = directory / "status.json"
    before_status = status_path.read_bytes()
    created = []
    source_order = manager._orders.get_run_with_order(source)["order"]
    from dsnnml.domain.artifacts import ArtifactRef
    data_path = ArtifactRef.from_value(next(iter(source_order["data_bindings"].values()))).local_path()
    data_bytes = data_path.read_bytes()
    count = len(manager._orders.list_runs())
    try:
        if fault in {"pending", "succeeded", "canceled", "marker", "retry_source"}:
            changed = deepcopy(original)
            if fault == "marker":
                changed.pop("internal_execution_contract")
            elif fault == "retry_source":
                changed.update(source_job_id="another", attempt=2)
            else:
                changed["status"] = fault
            manager._persist(changed)
        elif fault == "disk":
            value = json.loads(before_status)
            value["restart"] = {}
            status_path.write_text(json.dumps(value), encoding="utf-8")
        elif fault in {"pointer", "orphan_pt", "completed_stage", "malformed_stage", "card"}:
            name = {"pointer": "checkpoints/in_progress/bad-resume.json", "orphan_pt": "checkpoints/in_progress/orphan.pt",
                "completed_stage": "stages/joint.json", "malformed_stage": "stages/joint.json", "card": "card.json"}[fault]
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([] if fault == "malformed_stage" else
                {"component": "JointTemporalField", "status": "succeeded"}), encoding="utf-8")
            created.append(path)
        elif fault == "parent":
            manager._persist({**parent, "status": "failed"})
        elif fault == "data":
            data_path.write_bytes(b"changed data")
        else:
            monkeypatch.setattr(manager, "_execution_mode", "process")
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("invalid restart enqueued"))
        response = client.post(f"/jobs/{source}/restart", json={**body, "idempotency_key": "fault-" + fault})
        assert response.status_code == 409, response.text
        assert str(manager.jobs_dir) not in response.text and len(manager._orders.list_runs()) == count
    finally:
        manager._persist(original)
        manager._persist(parent)
        status_path.write_bytes(before_status)
        data_path.write_bytes(data_bytes)
        for path in created:
            path.unlink()


def test_concurrent_replay_cancel_and_dispatch_failure(failed_case, monkeypatch):
    client, manager, source, body = failed_case
    from dsnnml.service import joint_candidate_lifecycle as lifecycle
    # Isolate queueing behavior; real numerical preflight covered above.
    monkeypatch.setattr(lifecycle, "_preflight", lambda mgr, order: lifecycle._observe(mgr, order)[0])
    calls = []
    monkeypatch.setattr(manager._pool, "submit", lambda *a, **k: calls.append(a) or Future())
    body = {**body, "idempotency_key": "concurrent"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: client.post(f"/jobs/{source}/restart", json=body), range(2)))
    assert all(value.status_code == 202 for value in responses)
    assert len(calls) == 1 and len({value.json()["job_id"] for value in responses}) == 1
    job = responses[0].json()["job_id"]
    assert client.post(f"/jobs/{job}/cancel", json={}).status_code == 200
    replay = client.post(f"/jobs/{source}/restart", json=body)
    assert replay.status_code == 202 and replay.json()["status"] == "canceled"
    assert client.post(f"/jobs/{job}/restart", json=body).status_code == 409
    def fail(*a, **k):
        raise RuntimeError("controlled restart dispatch failure")
    monkeypatch.setattr(manager._pool, "submit", fail)
    body = {**body, "idempotency_key": "dispatch-failure"}
    response = client.post(f"/jobs/{source}/restart", json=body)
    assert response.status_code == 409 and response.json()["error"]["code"] == "JOINT_RESTART_REQUEST_FAILED"
    replay = client.post(f"/jobs/{source}/restart", json=body)
    assert replay.status_code == 202 and replay.json()["status"] == "failed" and replay.json()["idempotent_replay"]


@pytest.mark.parametrize("change", [{"mode": "fresh"}, {"reason": " "}, {"idempotency_key": " "},
    {"epochs": 3}, {"device": "cuda:0"}, {"internal_execution_contract": "anything"}])
def test_request_requires_explicit_mode_reason_key_and_no_parameter_changes(failed_case, change):
    client, manager, source, body = failed_case
    count = len(manager._orders.list_runs())
    for suffix in ("restart/validate", "restart"):
        assert client.post(f"/jobs/{source}/{suffix}", json={**body, **change}).status_code == 422
    assert len(manager._orders.list_runs()) == count


@pytest.mark.parametrize("missing", ["mode", "reason", "idempotency_key"])
def test_required_fields_and_openapi_chinese_contract(failed_case, missing):
    client, manager, source, body = failed_case
    body = {key: value for key, value in body.items() if key != missing}
    count = len(manager._orders.list_runs())
    assert client.post(f"/jobs/{source}/restart", json=body).status_code == 422
    assert len(manager._orders.list_runs()) == count
    spec = client.get("/openapi.json").json()
    fields = spec["components"]["schemas"]["JobRestartRequest"]
    assert set(fields["required"]) == {"mode", "reason", "idempotency_key"}
    assert fields["additionalProperties"] is False
    assert all(any("\u4e00" <= ch <= "\u9fff" for ch in value["description"]) for value in fields["properties"].values())


@pytest.mark.parametrize("target", ["source", "parent"])
def test_authority_change_at_reservation_is_atomic(failed_case, monkeypatch, target):
    client, manager, source, body = failed_case
    from dsnnml.service import joint_candidate_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "_preflight", lambda mgr, order: lifecycle._observe(mgr, order)[0])
    job = source if target == "source" else "parent"
    original = deepcopy(manager.get(job))
    reserve = manager._orders.reserve
    before = len(manager._orders.list_runs()), len(manager._orders.list())
    def changed(**kwargs):
        manager._persist({**original, "status": "canceled"})
        return reserve(**kwargs)
    monkeypatch.setattr(manager._orders, "reserve", changed)
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("changed authority enqueued"))
    try:
        response = client.post(f"/jobs/{source}/restart", json={**body, "idempotency_key": "race-" + target})
        assert response.status_code == 409 and response.json()["error"]["code"] == "JOINT_PARENT_AUTHORITY_INVALID"
        assert before == (len(manager._orders.list_runs()), len(manager._orders.list()))
    finally:
        manager._persist(original)


def test_progress_appearing_after_reservation_blocks_execution(failed_case, monkeypatch):
    client, manager, source, body = failed_case
    from dsnnml.service import joint_candidate_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "_preflight", lambda mgr, order: lifecycle._observe(mgr, order)[0])
    enqueue = manager._enqueue_run
    path = manager._job_dir(source) / "checkpoints/in_progress/late.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    def changed(*args, **kwargs):
        path.write_bytes(b"unexpected late checkpoint")
        return enqueue(*args, **kwargs)
    monkeypatch.setattr(manager, "_enqueue_run", changed)
    monkeypatch.setattr(manager._runner, "_run_joint_candidate_order", lambda *a, **k: pytest.fail("progress guard bypassed"))
    try:
        response = client.post(f"/jobs/{source}/restart", json={**body, "idempotency_key": "late-progress"})
        assert response.status_code == 202, response.text
        failed = terminal(manager, response.json()["job_id"])
        assert failed["status"] == "failed"
        assert client.get(f'/jobs/{failed["job_id"]}/model').status_code == 409
    finally:
        path.unlink()


def test_worker_failure_before_first_epoch_has_readonly_restart_eligibility(failed_case, monkeypatch):
    client, manager, source, _ = failed_case
    from dsnnml.service import joint_candidate_execution as execution
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    from dsnnml.service.runner import DefaultJobRunner
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execution.execute_joint_candidate))
    monkeypatch.setattr(manager, "_runner", DefaultJobRunner(node_runners=registry))
    def fail(*a, **k):
        raise RuntimeError("controlled failure before first complete epoch")
    monkeypatch.setattr(execution, "fit_joint_candidate", fail)
    order = manager._orders.get_run_with_order(source)["order"]
    body = dict(artifact=next(iter(order["data_bindings"].values())), reason="before epoch test",
        epochs=2, batch_size=7, device="cpu", idempotency_key="worker-before-epoch")
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code == 202, response.text
    failed = terminal(manager, response.json()["job_id"])
    assert failed["status"] == "failed"
    stages = list((manager._job_dir(failed["job_id"]) / "stages").glob("*.json"))
    assert len(stages) == 1 and json.loads(stages[0].read_text(encoding="utf-8"))["status"] == "failed"
    before = file_bytes(manager._job_dir(failed["job_id"]))
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("restart preview loaded tensors"))
    report = client.post(f'/jobs/{failed["job_id"]}/restart/validate',
        json=dict(mode="from_parent", reason="retry explicit start", idempotency_key="preview-only"))
    assert report.status_code == 200 and report.json()["eligible"], report.text
    assert before == file_bytes(manager._job_dir(failed["job_id"]))
