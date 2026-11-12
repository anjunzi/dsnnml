"""Public fourth-generation delivery uses the latest finalized failure bill."""

import os
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from tests.service import test_tpe_multi_delivery_dispatch as helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_delivery_dispatch_failures import _stage_fault
from tests.service.test_tpe_multi_generations_api import _post_retry
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_public_admission import body_fixture
from tests.service.test_tpe_multi_recovery_api import _app, _retry_url
from tests.service.test_tpe_multi_root_dispatch_failures import _export_failure


class FailAfterFinalProof(CancellationToken):
    def raise_if_requested(self, safe_point=""):
        super().raise_if_requested(safe_point)
        if safe_point == "tpe_completion_evidence_checked":
            raise OSError("test finalization failed after actual complete proof")


@pytest.mark.skipif(os.name != "nt", reason="Actual public fourth-generation owned CPU delivery")
def test_public_finalization_failure_recovers_fourth_generation_without_training(tmp_path, monkeypatch):
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_export_worker", _export_failure)
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        originals = {root: (source, _files(tmp_path / root))}
        with monkeypatch.context() as patch:
            patch.setattr(recovery_dispatch, "_preparation_worker", partial(_stage_fault, stage="preparation"))
            second = _post_retry(client, root, "second")
            _wait(manager, second["job_id"])
        second_run = _assert_http(client, manager, manager._orders, tmp_path / second["job_id"], "failed")
        assert second_run["tpe_preparation_settlement"]["phase"] == "interrupted"
        originals[second["job_id"]] = (second_run, _files(tmp_path / second["job_id"]))

    with TestClient(_app(tmp_path, submission=False)) as client:
        manager = client.app.state.manager
        for stage, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                              ("export", helpers._export), ("publication", helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
        with monkeypatch.context() as patch:
            patch.setattr("dsnnml.service.tpe_manager.CancellationToken", FailAfterFinalProof)
            third = _post_retry(client, second["job_id"], "third")
            _wait(manager, third["job_id"])
        third_run = _assert_http(client, manager, manager._orders, tmp_path / third["job_id"], "failed")
        latest = third_run["tpe_finalization"]
        assert latest["phase"] == "failed" and latest["partial_files"]
        assert third_run["tpe_publication_settlement"]["phase"] == "published"
        assert latest["charged_seconds"] > third_run["tpe_publication_settlement"]["charged_seconds"]
        assert latest["remaining_seconds"] > 0 and latest["reserved_epochs"] == 2
        originals[third["job_id"]] = (third_run, _files(tmp_path / third["job_id"]))
        fourth = _post_retry(client, third["job_id"], "fourth")
        assert fourth["attempt"] == 4 and fourth["root_job_id"] == root
        _wait(manager, fourth["job_id"])
        final = _assert_http(client, manager, manager._orders, tmp_path / fourth["job_id"], "succeeded")
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] > latest["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < latest["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(120)
        evidence = final["tpe_delivery_recovery"]["evidence"]
        assert evidence["bill_kind"] == "finalization"
        assert evidence["search_run_id"] == root
        assert evidence["checkpoint_run_id"] == third["job_id"]
        replay = client.post(_retry_url(third["job_id"]),
                             json={"idempotency_key": "fourth", "reason": "continue frozen search"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == fourth["job_id"]
        for name, (record, files) in originals.items():
            assert manager.get(name) == record and _files(tmp_path / name) == files
        assert len(client.get("/jobs").json()["jobs"]) == 4
        assert not manager._futures and not manager._cancel_tokens
