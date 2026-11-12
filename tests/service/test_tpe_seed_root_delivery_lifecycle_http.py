"""Root owner closure and HTTP refusal with real stops and boundary faults."""

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_lifecycle import execute_seeded_root_lifecycle
from tests.service import test_tpe_seed_root_execution as fixtures
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_export_supervision import _failed_export
from tests.service.test_tpe_seed_root_publication_supervision import _failed


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root lifecycle")
@pytest.mark.parametrize("scenario", ["budget", "missing_stop", "export", "publication"])
def test_root_delivery_lifecycle_preserves_budget_and_requires_stop(tmp_path, monkeypatch, scenario):
    original_order = fixtures.order_fixture

    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 3600
        return value

    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = fixtures.registered_root(tmp_path)
    if scenario == "publication":
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_publication_supervision._root_publication_worker", _failed)
    else:
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_export_supervision._root_export_worker", _failed_export)

    # Faults only at filesystem/clock boundaries. The worker, numerical proof,
    # actual owned process stop and all settlement validators remain real.
    with monkeypatch.context() as fault:
        link, clock = os.link, time.monotonic
        offset = [0.]
        if scenario == "budget":
            fault.setattr(time, "monotonic", lambda: clock() + offset[0])

        def publish(source, target, *args, **kwargs):
            name = Path(target).name
            if scenario == "missing_stop" and name == "seeded-tpe-root-export-duration.json":
                raise OSError("injected missing root stop duration")
            result = link(source, target, *args, **kwargs)
            if scenario == "budget" and name == "seeded-tpe-export-exit.json":
                # Real process stop is persisted before the owner measures its
                # total elapsed upper bound. Never edit a receipt or ledger.
                offset[0] = 3601.
            return result

        fault.setattr(os, "link", publish)
        with pytest.raises(NodeExecutionError) as caught:
            execute_seeded_root_lifecycle(repository, tmp_path, "run")

    current = repository.get_run_with_order("run")
    root = tmp_path / "run"
    if scenario == "missing_stop":
        assert current["run"]["status"] == "running"
        assert hasattr(caught.value, "seeded_root_close_error")
        assert not hasattr(caught.value, "seeded_root_closed_run")
        assert not (root / "seeded-tpe-root-delivery-failure-completion").exists()
    else:
        assert current["run"]["status"] == "failed"
        assert caught.value.seeded_root_closed_run == current["run"]
        assert not hasattr(caught.value, "seeded_root_close_error")
        field = ("tpe_seed_root_publication_settlement" if scenario == "publication"
                 else "tpe_seed_root_export_settlement")
        bill = current["run"][field]
        assert bill["phase"] == "failed" and bill["reserved_epochs"] == 8
        if scenario == "budget":
            assert bill["charged_seconds"] >= 3600 and bill["remaining_seconds"] == 0
    files = _files(root)
    if scenario in {"budget", "missing_stop"}:
        app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
        with TestClient(app) as client:
            directories = {path.name for path in tmp_path.iterdir() if path.is_dir()}
            for _ in range(2):
                response = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "no-credit"})
                assert response.status_code == (422 if scenario == "budget" else 409), response.text
            assert {path.name for path in tmp_path.iterdir() if path.is_dir()} == directories
            assert not app.state.manager._futures
    assert repository.get_run_with_order("run") == current
    assert _files(root) == files
