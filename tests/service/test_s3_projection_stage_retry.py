"""S3 projection strict retry: source integrity, dedicated authority and lineage."""

import hashlib
import json
import shutil
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_pod_projection import approved_projection
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def snapshot(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def changed_stage(root, fault):
    path = next((root / "stages").glob("*.json"))
    stage = json.loads(path.read_text("utf-8"))
    if fault == "missing":
        path.unlink()  # Fresh synthetic test file only.
        return
    if fault == "bundle":
        Path(stage["artifacts"]["bundle"]).write_bytes(b"synthetic corrupted bundle")
        return
    card_path, report_path = (Path(stage["artifacts"][key]) for key in ("card", "report"))
    card, report = json.loads(card_path.read_text("utf-8")), json.loads(report_path.read_text("utf-8"))
    if fault == "foreign_output":
        stage["output_artifacts"]["projection"]["artifact_id"] = "foreign-projection"
        report["projection"]["artifact_id"] = "foreign-projection"
        card["evaluation"]["report"] = report
    elif fault == "report_nan":
        report["metrics"]["state_error"]["rmse_per_coordinate"][0] = float("nan")
        card["evaluation"]["report"] = report
    elif fault == "card_empty":
        card["evaluation"] = {}
    elif fault == "source_run":
        stage["execution_runtime"]["run_id"] = "foreign-run"
    elif fault == "descriptor":
        stage["outputs"]["stage_state"]["projection_sha256"] = "0" * 64
    elif fault == "origin":
        stage["cache_origin"]["source_job_id"] = "foreign-run"
    elif fault == "manifest":
        stage["changed_after_admission"] = True
    card_path.write_text(json.dumps(card), encoding="utf-8")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    for key in ("card", "report"):
        artifact = Path(stage["artifacts"][key])
        stage["artifact_integrity"][key].update(size_bytes=artifact.stat().st_size,
            sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    path.write_text(json.dumps(stage), encoding="utf-8")


@pytest.mark.parametrize("fault", ["foreign_output", "report_nan", "card_empty", "source_run", "descriptor", "missing", "bundle"])
def test_invalid_completed_stage_is_refused_without_rebuild(tmp_path, monkeypatch, fault):
    with approved_projection(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        changed_stage(root, fault)
        before = snapshot(root)
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert preview.json()["issues"][0]["code"] == "POD_PROJECTION_RECOVERY_NOT_READY"
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "corrupt-stage"})
        assert response.status_code == 409, response.text
        assert len(api.get("/jobs").json()["jobs"]) == 1 and snapshot(root) == before


def fail_retry_delivery(api, source, monkeypatch):
    copy = shutil.copyfile

    def fail_public_card(src, dst, *args, **kwargs):
        # Import writes a random temporary filename; only public delivery fails.
        if Path(src).name == "card.json" and Path(dst).name == "card.json":
            raise OSError("synthetic second projection delivery failure")
        return copy(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", fail_public_card)
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "middle"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "failed" and "second projection delivery failure" in result["error"], result
    return target


@pytest.mark.parametrize("fault", ["none", "ancestor_stage", "ancestor_stop", "origin", "stale_writer", "middle_unreturned"])
def test_three_generations_keep_dedicated_stop_and_original_artifact(tmp_path, monkeypatch, fault):
    with approved_projection(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        middle = fail_retry_delivery(api, source, monkeypatch)
        if fault == "ancestor_stage":
            changed_stage(tmp_path / "jobs" / source, "manifest")
        elif fault == "origin":
            changed_stage(tmp_path / "jobs" / middle, "origin")
        elif fault == "ancestor_stop":
            repository = api.app.state.manager._orders
            with closing(repository._connect()) as connection, connection:
                record = repository._run_with_order(connection, source)
                record["run"].pop("pod_launch_authority")
                repository._upsert_run(connection, record["run"])
        elif fault == "middle_unreturned":
            repository = api.app.state.manager._orders
            with closing(repository._connect()) as connection, connection:
                record = repository._run_with_order(connection, middle)
                record["run"]["pod_launch_authority"]["invocation_returned"] = False
                repository._upsert_run(connection, record["run"])
        elif fault == "stale_writer":
            repository = api.app.state.manager._orders
            stale = repository.get_run(middle)
            stale.pop("s3_projection_stage_claim")
            repository.upsert_run(stale)
        before = {key: snapshot(tmp_path / "jobs" / key) for key in (source, middle)}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "third"})
        if fault not in {"none", "stale_writer"}:
            assert response.status_code == 409, response.text
            assert len(api.get("/jobs").json()["jobs"]) == 2
        else:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            stage = api.get(f"/jobs/{target}/stages").json()[0]
            assert stage["cache_origin"]["source_job_id"] == middle
            assert stage["output_artifacts"]["projection"]["artifact_id"] == source + "-projection"
            assert not (tmp_path / "jobs" / target / "pod_projection").exists()
            assert api.get(f"/jobs/{target}/card").json()["job_id"] == target
            assert api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "third"}).json()["job_id"] == target
        assert before == {key: snapshot(tmp_path / "jobs" / key) for key in (source, middle)}


@pytest.mark.parametrize("fault", ["none", "manifest", "permission"])
def test_queued_projection_rechecks_claim_and_permissions(tmp_path, monkeypatch, record_property, fault):
    with approved_projection(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        pending = []

        def hold(fn, *args, **kwargs):
            pending.append((fn, args, kwargs))
            return Future()

        with monkeypatch.context() as patch:
            patch.setattr(api.app.state.manager._pool, "submit", hold)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            assert api.get(f"/jobs/{target}").json()["status"] == "pending"
            if fault == "manifest":
                changed_stage(tmp_path / "jobs" / source, fault)
            elif fault == "permission":
                fixture.deny_prefix = "data/basis.npz"
        root = tmp_path / "jobs" / source
        before = snapshot(root)
        assert len(pending) == 1
        fn, args, kwargs = pending[0]
        fn(*args, **kwargs)
        result = terminal(api, target)
        record_property("queued_terminal_error", result.get("error", ""))
        if fault == "none":
            assert result["status"] == "succeeded", result
            stages = api.get(f"/jobs/{target}/stages").json()
            assert len(stages) == 1 and stages[0]["cache_origin"]["source_job_id"] == source
            assert api.get(f"/jobs/{target}/bundle").status_code == 200
        else:
            assert result["status"] == "failed", result
            if fault == "permission":
                assert result["error"] == "S3InputError: S3生产单来源绑定复验失败；保留原订单与副本，不授恢复许可。"
            else:
                assert "阶段声明发生变化" in result["error"], result
            assert api.get(f"/jobs/{target}/stages").json() == []
            assert api.get(f"/jobs/{target}/bundle").status_code == 409
        assert not (tmp_path / "jobs" / target / "pod_projection").exists()
        assert len(api.get("/jobs").json()["jobs"]) == 2
    assert snapshot(root) == before


def test_partial_import_failure_never_rebuilds_or_borrows_grandparent(tmp_path, monkeypatch):
    with approved_projection(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        original = shutil.copyfile

        def fail_import(src, dst, *args, **kwargs):
            if Path(dst).name.startswith(".card.json."):
                raise OSError("synthetic projection import failure")
            return original(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", fail_import)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "import-fails"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "failed" and "projection import failure" in result["error"], result
        assert not (tmp_path / "jobs" / target / "pod_projection").exists()
        # A partial direct source is not silently replaced by the complete root.
        assert api.post(f"/jobs/{target}/retry", json={"idempotency_key": "not-completed"}).status_code == 409
        assert before == snapshot(tmp_path / "jobs" / source)
        assert api.get(f"/jobs/{target}/bundle").status_code == 409
