"""Run authority transactions, distinct from public retry eligibility."""

import copy
import json
import os

import pytest

from dsnnml.service import pod_launch_authority as launch
from dsnnml.service.order_repository import ProductionOrderRepository


@pytest.fixture
def authority(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    order = {"order_id": "order-one", "recipe_snapshot": {"nodes": [{"component": "PODProjection"}]}}
    run = {"job_id": "run-one", "order_id": order["order_id"], "status": "running"}
    repository.reserve(order=order, job_id=run["job_id"], request_fingerprint="test", idempotency_key="once",
                       initial_run={**run, "status": "pending"})
    from dsnnml.service.pod_dispatch_authority import enter_worker
    enter_worker(repository, run["job_id"], start=True, started_at="test")
    token = launch.begin(repository, run["job_id"], order, tmp_path, "thread")
    return repository, order, run, token


def request(token, component="PODProjection"):
    return json.dumps({"runtime": {"run_id": token["run_id"]}, "envelope": {"component": component}})


def test_stale_status_writer_cannot_erase_or_replace_authority(authority):
    repo, _, run, token = authority
    original = repo.get_run(run["job_id"])[launch.FIELD]
    repo.upsert_run({**run, launch.FIELD: {"forged": True}})
    assert repo.get_run(run["job_id"])[launch.FIELD] == original
    launch.prepare(token, "node", request_json=request(token))
    repo.upsert_run(run)
    assert repo.get_run(run["job_id"])[launch.FIELD]["processes"]["node"]["state"] == "intent"
    launch.returned(token)
    repo.upsert_run({**run, "status": "failed"})
    value = repo.get_run(run["job_id"])[launch.FIELD]
    assert value["invocation_returned"] is True
    assert value["processes"]["node"]["state"] == "intent"  # never inferred stopped/absent


def test_ordinary_writer_cannot_introduce_authority(tmp_path):
    repo = ProductionOrderRepository(tmp_path)
    repo.upsert_run({"job_id": "unowned", launch.FIELD: {"forged": True}})
    assert launch.FIELD not in repo.get_run("unowned")


def test_begin_is_not_reentrant(authority, tmp_path):
    repo, order, run, _ = authority
    with pytest.raises(ValueError, match="without prior intent"):
        launch.begin(repo, run["job_id"], order, tmp_path, "thread")


@pytest.mark.parametrize("damage", ["nonce", "order_sha256", "run_id", "caller", "order", "terminal"])
def test_wrong_authority_never_adds_intent(authority, monkeypatch, damage):
    repo, order, run, token = authority
    token = dict(token)
    if damage in {"nonce", "order_sha256", "run_id"}:
        token[damage] = "different"
    elif damage == "caller":
        original = launch.capture_pod_process(os.getpid())
        original["identity"]["created"] = "different"
        monkeypatch.setattr(launch, "capture_pod_process", lambda pid: original)
    elif damage == "order":
        with repo._connect() as conn:
            conn.execute("UPDATE production_orders SET order_json = ?", (json.dumps({**order, "changed": True}),))
    else:
        repo.upsert_run({**run, "status": "failed"})
    before = copy.deepcopy(repo.get_run(run["job_id"]))
    with pytest.raises(ValueError):
        launch.prepare(token, "node", request_json=request(token))
    assert repo.get_run(run["job_id"]) == before


@pytest.mark.parametrize("role,component", [("run", "PODProjection"), ("node", "PODIdentification"), ("other", "PODProjection")])
def test_wrong_role_or_component_cannot_launch(authority, role, component):
    repo, _, run, token = authority
    with pytest.raises(ValueError):
        launch.prepare(token, role, request_json=request(token, component))
    assert repo.get_run(run["job_id"])[launch.FIELD]["processes"] == {}


def test_node_cannot_launch_twice_or_after_return(authority):
    _, _, _, token = authority
    launch.prepare(token, "node", request_json=request(token))
    with pytest.raises(ValueError, match="repeated"):
        launch.prepare(token, "node", request_json=request(token))
    launch.returned(token)
    with pytest.raises(ValueError, match="returned"):
        launch.bind(token, "node", os.getpid())


def test_binding_requires_prior_intent(authority):
    _, _, _, token = authority
    with pytest.raises(ValueError, match="pending launch intent"):
        launch.bind(token, "node", os.getpid())


def test_missing_database_is_not_created(authority, tmp_path):
    _, _, _, token = authority
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(launch.sqlite3.OperationalError):
        launch.returned({**token, "db_path": str(missing)})
    assert not missing.exists()
