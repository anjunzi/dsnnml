"""Real vector lifecycle transactions with explicitly mocked stage numerics."""

import copy
import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_failure as failure
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from dsnnml.service.tpe_queue import transition_queued_multi_root
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_queue import pending
from tests.service.test_tpe_queue import _StopAt


def _fixture(tmp_path, monkeypatch, stage, canceled):
    repository, root = pending(tmp_path)
    transition_queued_multi_root(repository, tmp_path, "run", start=True)
    report = dict(phase="canceled" if canceled else "failed", charged_seconds=20.,
                  remaining_seconds=100., reserved_epochs=2, settlement_performed=False)
    field = "tpe_publication_settlement" if stage == "publication" else "tpe_export_settlement"
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run("run"),
            field: {**report, "settlement_performed": True}})
    inspector = "inspect_multi_publication_settlement" if stage == "publication" else "inspect_multi_export_settlement"
    monkeypatch.setattr(failure, inspector, lambda *a, **k: copy.deepcopy(report))
    return repository, root, field


@pytest.mark.parametrize("stage", ["export", "publication"])
@pytest.mark.parametrize("canceled", [False, True])
@pytest.mark.parametrize("point", ["tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_vector_close_replays_interrupted_transaction(tmp_path, monkeypatch, stage, canceled, point):
    repository, root, field = _fixture(tmp_path, monkeypatch, stage, canceled)
    bill = copy.deepcopy(repository.get_run("run")[field])
    with pytest.raises(CancellationRequested):
        close_multi_delivery_failure(repository, tmp_path, "run", error="owned stopped delivery",
                                     canceled=canceled, cancellation_token=_StopAt(point))
    terminal = "canceled" if canceled else "failed"
    assert repository.get_run("run")["status"] == ("running" if point.endswith("before_commit") else terminal)
    assert json.loads((root / "status.json").read_text())["status"] == "running"
    final, reused = close_multi_delivery_failure(repository, tmp_path, "run", error="owned stopped delivery",
                                                canceled=canceled)
    assert reused and final["status"] == terminal and final[field] == bill
    assert json.loads((root / "status.json").read_text()) == final
    before = _files(root)
    assert close_multi_delivery_failure(repository, tmp_path, "run", error="owned stopped delivery",
                                       canceled=canceled) == (final, True)
    assert _files(root) == before


@pytest.mark.parametrize("fault", ["bill", "replica", "intent", "error"])
@pytest.mark.parametrize("canceled", [False, True])
def test_vector_close_replay_refuses_changed_evidence(tmp_path, monkeypatch, fault, canceled):
    repository, root, field = _fixture(tmp_path, monkeypatch, "export", canceled)
    close_multi_delivery_failure(repository, tmp_path, "run", error="owned stopped delivery", canceled=canceled)
    if fault == "bill":
        changed = repository.get_run("run")
        changed[field]["charged_seconds"] += 1
        with repository._connect() as connection:
            repository._upsert_run(connection, changed)
    elif fault == "replica":
        (root / "status.json").write_text("{}")
    elif fault == "intent":
        directory = "tpe-delivery-cancellation-completion" if canceled else "tpe-delivery-failure-completion"
        (root / directory / "entry.json").write_text("{}")
    before, files = repository.get_run("run"), _files(root)
    with pytest.raises(ValueError):
        close_multi_delivery_failure(repository, tmp_path, "run",
            error="different" if fault == "error" else "owned stopped delivery", canceled=canceled)
    assert repository.get_run("run") == before and _files(root) == files
