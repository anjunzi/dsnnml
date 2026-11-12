"""Minimal real CPU + HTTP recovery guards; fixture corruption is deliberate."""

from concurrent.futures import Future

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import run_delivery
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import _fingerprint
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def _fail_delivery(*args, **kwargs):
    raise RuntimeError("injected delivery failure after real POD node")


def _failed(client, tmp_path, monkeypatch, make_order=projection_order):
    with monkeypatch.context() as patch:
        patch.setattr(run_delivery, "finalize_run_delivery", _fail_delivery)
        response = client.post("/production-orders", json=make_order(tmp_path))
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
    return source


def _replace(repo, run_id, change):
    with repo._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        run = repo._run_with_order(connection, run_id)["run"]
        change(run)
        repo._upsert_run(connection, run)


@pytest.mark.parametrize("fault", ["record_missing", "record_changed", "authority_missing", "intent", "owner_alive",
                                   "node_alive", "unknown_scope", "identity_binding"])
def test_preview_and_submission_both_reject_unproven_source(tmp_path, monkeypatch, fault):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        source = _failed(client, tmp_path, monkeypatch)
        repo = client.app.state.manager._orders
        record = tmp_path / "jobs" / source / "pod-processes.json"
        if fault == "record_missing":
            record.unlink()  # only this test-created record
        elif fault == "record_changed":
            record.write_text("{}")
        elif fault == "authority_missing":
            _replace(repo, source, lambda r: r.pop("pod_launch_authority"))
        elif fault == "intent":
            _replace(repo, source, lambda r: r["pod_launch_authority"]["processes"]["node"].update(state="intent"))
        elif fault == "owner_alive":
            _replace(repo, source, lambda r: r["pod_launch_authority"].update(invocation_returned=False))
        elif fault in {"unknown_scope", "identity_binding"}:
            from dsnnml.service.pod_process_identity import _digest
            def change_identity(run):
                value = run["pod_launch_authority"]
                entry = value["owner"] if fault == "unknown_scope" else value["processes"]["node"]["process"]
                if fault == "unknown_scope":
                    entry["identity"]["scope"]["platform"] = "unknown-machine"
                else:
                    entry["identity"]["created"] += 1
                entry["sha256"] = _digest(entry["identity"])
            _replace(repo, source, change_identity)
        else:
            monkeypatch.setattr("dsnnml.service.pod_retry_admission.observe_pod_process",
                                lambda *args, **kwargs: {"status": "running"})
        before = repo.list_runs()
        preview = client.post("/jobs/" + source + "/retry/validate", json={"idempotency_key": "reject"})
        assert preview.status_code == 200, preview.text
        assert preview.json()["eligible"] is False
        assert preview.json()["issues"][0]["code"] == "POD_RECOVERY_NOT_READY"
        response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "reject"})
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "POD_RECOVERY_NOT_READY"
        assert str(tmp_path) not in response.text
        assert "Joint" not in response.json()["error"].get("suggestion", "")
        assert repo.list_runs() == before


@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
@pytest.mark.parametrize("damage_ancestor", [False, True])
def test_three_generations_verify_ancestors_and_preserve_originals(tmp_path, monkeypatch, make_order, damage_ancestor):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        source = _failed(client, tmp_path, monkeypatch, make_order)
        repo = client.app.state.manager._orders
        root_snapshot = repo.get_run_with_order(source)
        root_bytes = (jobs / source / "pod-processes.json").read_bytes()
        first_request = {"idempotency_key": "second-generation"}
        preview = client.post("/jobs/" + source + "/retry/validate", json=first_request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "pod_stopped_lineage" in preview.json()["checked"]
        assert preview.json()["checkpoint_eligibility"] == "not_evaluated"
        with monkeypatch.context() as patch:
            patch.setattr(run_delivery, "finalize_run_delivery", _fail_delivery)
            submitted = client.post("/jobs/" + source + "/retry", json=first_request)
            assert submitted.status_code == 202, submitted.text
            middle = submitted.json()["job_id"]
            assert _wait(client, middle)["status"] == "failed"
        middle_snapshot = repo.get_run_with_order(middle)
        claim = middle_snapshot["run"]["pod_retry_claim"]
        assert claim["source_record_sha256"] == _fingerprint(root_snapshot)
        if damage_ancestor:
            (jobs / source / "pod-processes.json").write_text("{}")
        request = {"idempotency_key": "third-generation"}
        preview = client.post("/jobs/" + middle + "/retry/validate", json=request)
        assert preview.status_code == 200, preview.text
        assert preview.json()["eligible"] is (not damage_ancestor)
        response = client.post("/jobs/" + middle + "/retry", json=request)
        if damage_ancestor:
            assert response.status_code == 409, response.text
            assert len(repo.list_runs()) == 2
        else:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = _wait(client, target)
            assert result["status"] == "succeeded", result
            assert client.get("/jobs/" + target + "/bundle").status_code == 200
            assert client.post("/jobs/" + middle + "/retry", json=request).json()["job_id"] == target
            assert (jobs / source / "pod-processes.json").read_bytes() == root_bytes
        assert repo.get_run_with_order(source) == root_snapshot
        assert repo.get_run_with_order(middle) == middle_snapshot
        # Returning an already registered attempt performs no new dispatch,
        # even when its original proof has subsequently become unavailable.
        assert client.post("/jobs/" + source + "/retry", json=first_request).json()["job_id"] == middle


def test_source_change_during_registration_is_transactionally_rejected(tmp_path, monkeypatch):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        source = _failed(client, tmp_path, monkeypatch)
        repo = client.app.state.manager._orders
        reserve = repo.reserve_retry
        def changed(**kwargs):
            _replace(repo, source, lambda r: r.update(error="changed after inspection"))
            return reserve(**kwargs)
        monkeypatch.setattr(repo, "reserve_retry", changed)
        response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "race"})
        assert response.status_code == 409, response.text
        assert len(repo.list_runs()) == 1


def test_changed_record_after_queueing_is_rejected_before_algorithm(tmp_path, monkeypatch):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        source = _failed(client, tmp_path, monkeypatch)
        manager = client.app.state.manager
        queued = []
        def capture(fn, *args):
            queued.append((fn, args))
            return Future()
        monkeypatch.setattr(manager._pool, "submit", capture)
        response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "queued"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        assert manager._orders.get_run(target)["status"] == "pending"
        (tmp_path / "jobs" / source / "pod-processes.json").write_text("{}")
        fn, args = queued.pop()
        fn(*args)
        result = client.get("/jobs/" + target).json()
        assert result["status"] == "failed" and "POD" in result["error"], result
        target_run = manager._orders.get_run(target)
        assert "pod_retry_claim" in target_run and "pod_launch_authority" not in target_run
        assert not (tmp_path / "jobs" / target / "pod-processes.json").exists()
        assert client.get("/jobs/" + target + "/bundle").status_code != 200


@pytest.mark.parametrize("fault", ["record", "binding", "run_binding"])
def test_verified_unreleased_abort_can_retry(tmp_path, monkeypatch, fault):
    from dsnnml.service import pod_launch_authority as launch

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, execution_mode="process" if fault == "run_binding" else "thread")) as client:
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise OSError("injected before gate release")
            if fault == "record":
                patch.setattr(launch, "record_pod_ownership", fail)
            elif fault == "run_binding":
                patch.setattr(launch, "bind", fail)
            else:
                original = launch._json_dump
                def fail_write(value):
                    if value.get(launch.FIELD, {}).get("processes", {}).get("node", {}).get("state") == "bound":
                        raise OSError("injected before gate release")
                    return original(value)
                patch.setattr(launch, "_json_dump", fail_write)
            response = client.post("/production-orders", json=projection_order(tmp_path))
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            status = _wait(client, source)
            assert status["status"] == "failed" and "injected" in status["error"], status
        repo = client.app.state.manager._orders
        before = repo.get_run_with_order(source)
        role = "run" if fault == "run_binding" else "node"
        assert before["run"][launch.FIELD]["processes"][role]["state"] == "aborted_before_release"
        request = {"idempotency_key": "after-gated-abort"}
        preview = client.post("/jobs/" + source + "/retry/validate", json=request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post("/jobs/" + source + "/retry", json=request)
        assert response.status_code == 202, response.text
        result = _wait(client, response.json()["job_id"])
        assert result["status"] == "succeeded", result
        assert repo.get_run_with_order(source) == before
