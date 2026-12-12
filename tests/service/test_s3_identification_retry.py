"""Dedicated POD authority plus completed identification stages via retry HTTP."""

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
from tests.service.test_s3_identification_stage import snapshot
from tests.service.test_s3_pod_identification import approved_identification
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def test_strict_identification_retry_imports_without_refitting(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as worker

    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        before = snapshot(root)
        original_run = worker.subprocess.run

        def guarded(command, **kwargs):
            patched = list(command)
            patched[2] = (
                "import onnx\nimport numpy as np\n"
                "def forbidden(*a, **k):\n    raise AssertionError('retry must not refit')\n"
                "np.linalg.lstsq = forbidden\nnp.linalg.solve = forbidden\n"
                "from dsnnml.service.pod_projection_worker import main\nmain()\n")
            return original_run(patched, **kwargs)

        monkeypatch.setattr(worker.subprocess, "run", guarded)
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "strict-identification"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded", result
        stage = api.get(f"/jobs/{target}/stages").json()[0]
        assert stage["cache_origin"]["source_job_id"] == source
        assert stage["output_artifacts"]["identification"]["artifact_id"] == source + "-identification"
        assert not (tmp_path / "jobs" / target / "pod_identification").exists()
        assert api.get(f"/jobs/{target}/card").json()["job_id"] == target
        assert api.get(f"/jobs/{target}/bundle").status_code == 200
        assert api.post(f"/jobs/{source}/retry", json={"idempotency_key": "strict-identification"}).json()["job_id"] == target
        assert snapshot(root) == before


def alter_stage(root, fault):
    path = next((root / "stages").glob("*.json"))
    stage = json.loads(path.read_text("utf-8"))
    if fault == "missing_stage":
        path.unlink()  # Fresh synthetic task only.
        return
    if fault == "foreign_output":
        stage["output_artifacts"]["identification"]["artifact_id"] = "foreign-identification"
    elif fault == "card":
        card_path = Path(stage["artifacts"]["card"])
        card = json.loads(card_path.read_text("utf-8"))
        card["evaluation"] = {}
        card_path.write_text(json.dumps(card), encoding="utf-8")
        stage["artifact_integrity"]["card"].update(size_bytes=card_path.stat().st_size,
            sha256=hashlib.sha256(card_path.read_bytes()).hexdigest())
    elif fault == "origin":
        stage["cache_origin"]["source_job_id"] = "foreign-run"
    else:
        stage["changed_after_admission"] = True
    path.write_text(json.dumps(stage), encoding="utf-8")


def change_stop(api, source, *, unknown=False):
    repository = api.app.state.manager._orders
    with closing(repository._connect()) as connection, connection:
        record = repository._run_with_order(connection, source)
        if unknown:
            record["run"]["pod_launch_authority"]["owner"]["sha256"] = "0" * 64
        else:
            record["run"].pop("pod_launch_authority")
        repository._upsert_run(connection, record["run"])


@pytest.mark.parametrize("fault", ["missing_stage", "foreign_output", "card", "missing_stop", "unknown_stop"])
def test_invalid_identification_source_refused_without_new_run(tmp_path, monkeypatch, fault):
    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        if fault in {"missing_stop", "unknown_stop"}:
            change_stop(api, source, unknown=fault == "unknown_stop")
        else:
            alter_stage(root, fault)
        before = snapshot(root)
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"] is False
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "invalid-source"})
        assert response.status_code == 409, response.text
        expected = "POD_RECOVERY_NOT_READY" if fault.endswith("stop") else "POD_IDENTIFICATION_RECOVERY_NOT_READY"
        assert response.json()["error"]["code"] == expected
        assert len(api.get("/jobs").json()["jobs"]) == 1 and snapshot(root) == before


def failed_retry_delivery(api, source, monkeypatch):
    copy = shutil.copyfile

    def fail_card(src, dst, *args, **kwargs):
        if Path(src).name == "card.json" and Path(dst).name == "card.json":
            raise OSError("synthetic repeat identification delivery failure")
        return copy(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", fail_card)
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "middle"})
        assert response.status_code == 202, response.text
        middle = response.json()["job_id"]
        result = terminal(api, middle)
        assert result["status"] == "failed" and "synthetic repeat identification" in result["error"], result
    return middle


@pytest.mark.parametrize("fault", ["none", "ancestor_stage", "ancestor_stop", "origin", "stale_writer"])
def test_three_generations_preserve_original_model_and_every_ancestor(tmp_path, monkeypatch, fault):
    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        middle = failed_retry_delivery(api, source, monkeypatch)
        if fault == "ancestor_stage":
            alter_stage(tmp_path / "jobs" / source, "manifest")
        elif fault == "ancestor_stop":
            change_stop(api, source)
        elif fault == "origin":
            alter_stage(tmp_path / "jobs" / middle, "origin")
        elif fault == "stale_writer":
            repository = api.app.state.manager._orders
            stale = repository.get_run(middle)
            stale.pop("s3_identification_stage_claim")
            repository.upsert_run(stale)
        before = {key: snapshot(tmp_path / "jobs" / key) for key in (source, middle)}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "third"})
        if fault in {"ancestor_stage", "ancestor_stop", "origin"}:
            assert response.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 2, response.text
        else:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            stage = api.get(f"/jobs/{target}/stages").json()[0]
            assert stage["cache_origin"]["source_job_id"] == middle
            assert stage["output_artifacts"]["identification"]["artifact_id"] == source + "-identification"
            assert not (tmp_path / "jobs" / target / "pod_identification").exists()
            assert api.get(f"/jobs/{target}/bundle").status_code == 200
            assert api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "third"}).json()["job_id"] == target
        assert before == {key: snapshot(tmp_path / "jobs" / key) for key in (source, middle)}


@pytest.mark.parametrize("fault", ["none", "stage", "permission"])
def test_queued_identification_rechecks_stage_and_s3_access(tmp_path, monkeypatch, record_property, fault):
    with approved_identification(tmp_path) as (request, _, inputs, fixture), TestClient(create_app(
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
            if fault == "stage":
                alter_stage(tmp_path / "jobs" / source, "manifest")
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
        assert not (tmp_path / "jobs" / target / "pod_identification").exists()
        assert len(api.get("/jobs").json()["jobs"]) == 2
    assert snapshot(root) == before


def test_same_observation_recheck_reads_original_input_bytes(tmp_path, monkeypatch):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.job_manager import PODIdentificationRecoveryNotReadyError
    from dsnnml.service.pod_retry_admission import prepare

    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        repository = api.app.state.manager._orders
        frozen = repository.get_run_with_order(source)["order"]
        observation = prepare(repository, tmp_path / "jobs", source, frozen)
        # Deliberately damage only this fixture's materialized input, after the
        # numerical result was observed; a digest-keyed result is not enough.
        ref = ArtifactRef.from_value(frozen["data_bindings"]["identify.training_0"])
        input_path = ref.local_path()
        input_path.write_bytes(b"changed after observation")
        root = tmp_path / "jobs" / source
        before = snapshot(root)
        with pytest.raises(PODIdentificationRecoveryNotReadyError):
            observation["recheck"]()
        assert len(api.get("/jobs").json()["jobs"]) == 1
    assert snapshot(root) == before
    assert input_path.read_bytes() == b"changed after observation"


def test_partial_import_failure_cannot_borrow_grandparent(tmp_path, monkeypatch):
    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        copy = shutil.copyfile

        def fail_card(src, dst, *args, **kwargs):
            if Path(dst).name.startswith(".card.json."):
                raise OSError("synthetic identification import failure")
            return copy(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", fail_card)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "partial"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            result = terminal(api, middle)
            assert result["status"] == "failed" and "synthetic identification import failure" in result["error"]
        assert list((tmp_path / "jobs" / middle / "restored").rglob("bundle.zip"))
        preview = api.post(f"/jobs/{middle}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"] is False
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "cannot-borrow"})
        assert response.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 2
        assert not (tmp_path / "jobs" / middle / "pod_identification").exists()
        assert snapshot(tmp_path / "jobs" / source) == before
