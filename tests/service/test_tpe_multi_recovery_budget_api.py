"""Actual CPU stops plus injected elapsed upper bound; not a timing/SLA test."""

import os
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_public_admission import body_fixture
from tests.service.test_tpe_multi_recovery_api import _app, _reject, _retry_url
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_root_dispatch_failures import _publication_failure


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU stop and immutable cumulative charge")
@pytest.mark.parametrize("stage", ["training", "publication"])
def test_public_exhausted_source_never_registers_or_refunds_budget(tmp_path, monkeypatch, stage):
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    worker = partial(_stop, completed=False) if stage == "training" else _publication_failure
    execute = root_dispatch._execute
    observed = []

    def exhaust(request, target, owner, seconds, token):
        if target is worker:
            record = owner.record

            def elapsed_upper_bound(stopped):
                # Real process exit/tree ownership is retained. Only the clock
                # observation is conservative, before its first immutable write.
                assert stopped["tree"]["exitcode"] == 0
                observed.append(stopped["elapsed_seconds"])
                return record({**stopped, "elapsed_seconds": stopped["elapsed_seconds"] + 120.})
            owner.record = elapsed_upper_bound
        return execute(request, target, owner, seconds, token)

    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_search_worker" if stage == "training" else "_publication_worker", worker)
            patch.setattr(root_dispatch, "_execute", exhaust)
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        assert len(observed) == 1
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        if stage == "publication":
            bill = source["tpe_publication_settlement"]
            assert bill["remaining_seconds"] == 0 and bill["charged_seconds"] >= 120
            assert bill["charged_seconds"] == pytest.approx(
                source["tpe_export_settlement"]["charged_seconds"] + bill["elapsed_seconds_upper_bound"])
            assert bill["reserved_epochs"] == 2
        original = _files(tmp_path / root)
        for _ in range(2):
            _reject(client.post(_retry_url(root), json={"idempotency_key": "no-refund"}),
                    422, "TPE_SUBMISSION_INVALID")
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert manager.get(root) == source and _files(tmp_path / root) == original
        assert not manager._futures and not manager._cancel_tokens and not list(tmp_path.glob("retry-*"))
