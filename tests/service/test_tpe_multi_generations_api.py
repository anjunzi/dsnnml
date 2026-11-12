"""Public multiobjective recovery across actual owned CPU generations."""

import os
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_public_admission import body_fixture
from tests.service.test_tpe_multi_recovery_api import _app, _retry_url
from tests.service.test_tpe_multi_registered_recovery_cpu import _completed_resume
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker


def _post_retry(client, source, key):
    response = client.post(_retry_url(source), json={"idempotency_key": key, "reason": "continue frozen search"})
    assert response.status_code == 202, response.text
    result = response.json()
    assert not result["idempotent_replay"] and result["source_job_id"] == source
    return result


def _assert_completed_reads_recheck_ancestors(client, jobs_root, run_id, ancestor_ids):
    """Fresh HTTP reads never trust a previous success after evidence changes."""
    url = "/jobs/" + run_id
    expected_card = client.get(url + "/card")
    expected_model = client.get(url + "/model")
    assert expected_card.status_code == expected_model.status_code == 200
    paths = [jobs_root / name / "order.json" for name in ancestor_ids]
    paths.append(jobs_root / run_id / "onnx/blackbox_step.onnx")
    for path in paths:
        access = io_path(path)
        original = access.read_bytes()
        try:
            access.write_bytes(b"changed after successful HTTP observation")
            for endpoint in ("card", "model"):
                response = client.get(url + "/" + endpoint)
                assert response.status_code == 409, response.text
                assert response.json()["error"]["code"] == "JOB_ARTIFACTS_INVALID"
            # A read failure does not rewrite the committed lifecycle.
            assert client.get(url).json()["status"] == "succeeded"
        finally:
            access.write_bytes(original)
        restored = client.get(url + "/card")
        assert restored.status_code == 200 and restored.json() == expected_card.json()
    restored_model = client.get(url + "/model")
    assert restored_model.status_code == 200 and restored_model.content == expected_model.content


@pytest.mark.skipif(os.name != "nt", reason="Actual public Windows CPU training recovery across generations")
@pytest.mark.parametrize("second_failure", ["interrupted", "verification", "preparation"])
def test_public_training_recovers_across_interruption_and_preparation_failures(tmp_path, monkeypatch, second_failure):
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_search_worker", partial(_stop, completed=False))
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        originals = {root: (source, _files(tmp_path / root))}
        with monkeypatch.context() as patch:
            worker = (partial(_incomplete, mode="interrupted") if second_failure == "interrupted" else
                      partial(_fault_worker, stage=second_failure, mode="failed"))
            patch.setattr(training_dispatch,
                          "_training_worker" if second_failure == "interrupted" else "_" + second_failure + "_worker",
                          worker)
            second = _post_retry(client, root, "second")
            assert second["attempt"] == 2 and second["root_job_id"] == root
            _wait(manager, second["job_id"])
        parent = _assert_http(client, manager, manager._orders, tmp_path / second["job_id"], "failed")
        bill = parent["tpe_supervised_settlement" if second_failure == "interrupted" else "tpe_retry_preparation_settlement"]
        assert bill["phase"] == ("interrupted" if second_failure == "interrupted" else "failed")
        assert bill["reserved_epochs"] == (2 if second_failure == "verification" else 3)
        if second_failure == "preparation":
            assert any(name.endswith(".pt") for name in _files(tmp_path / second["job_id"]))
        originals[second["job_id"]] = (parent, _files(tmp_path / second["job_id"]))

    with TestClient(_app(tmp_path, submission=False)) as client:
        manager = client.app.state.manager
        assert not manager._futures
        resume = _completed_resume if second_failure == "interrupted" else training_helpers._resume
        for stage, worker in (("verification", training_helpers._verify), ("preparation", training_helpers._prepare),
                              ("training", resume), ("export", training_helpers._export),
                              ("publication", training_helpers._publish)):
            monkeypatch.setattr(training_dispatch, "_" + stage + "_worker", worker)
        third = _post_retry(client, second["job_id"], "third")
        assert third["attempt"] == 3 and third["root_job_id"] == root
        _wait(manager, third["job_id"])
        final = _assert_http(client, manager, manager._orders, tmp_path / third["job_id"], "succeeded")
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == (4 if second_failure == "preparation" else 3)
        assert cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(120)
        replay = client.post(_retry_url(second["job_id"]),
                             json={"idempotency_key": "third", "reason": "continue frozen search"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == third["job_id"]
        if second_failure == "interrupted":
            _assert_completed_reads_recheck_ancestors(client, tmp_path, third["job_id"],
                                                     (root, second["job_id"]))
        for name, (record, files) in originals.items():
            assert manager.get(name) == record and _files(tmp_path / name) == files
        assert len(client.get("/jobs").json()["jobs"]) == 3
        assert not manager._futures and not manager._cancel_tokens
