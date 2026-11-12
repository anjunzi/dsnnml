"""Vector root controller: contract guards and owned minimal CPU acceptance."""

import os
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_queue import transition_queued_multi_root
from dsnnml.service.tpe_root_dispatch import _root
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_queue import pending
from tests.service.test_tpe_root_dispatch import _setup as scalar_setup


def setup(tmp_path, *, max_reserved_epochs=256):
    repo, root = pending(tmp_path, max_reserved_epochs=max_reserved_epochs)
    transition_queued_multi_root(repo, tmp_path, "run", start=True)
    return repo, root


@pytest.mark.parametrize("multi", [False, True])
def test_root_contract_cannot_cross_scalar_vector_boundary(tmp_path, multi):
    repo, root = setup(tmp_path) if multi else scalar_setup(tmp_path)
    before = _files(root), repo.get_run("run")
    with pytest.raises(ValueError, match="root authority"):
        _root(repo, tmp_path, "run", _multi=not multi)
    assert (_files(root), repo.get_run("run")) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("owner_failure", [False, True])
def test_controller_uses_vector_workers_and_settled_remaining_budget(tmp_path, monkeypatch, owner_failure):
    repo, _ = setup(tmp_path)
    calls = []

    def execute(request, worker, owner, seconds, token):
        calls.append((worker, seconds))
        owner.recorded = True

    def owner(*args):
        if owner_failure:
            raise ValueError("publication owner failed")
        return SimpleNamespace(recorded=False)

    monkeypatch.setattr(dispatch, "_execute", execute)
    monkeypatch.setattr(dispatch, "inspect_multi_tpe_stopped", lambda *a, **k: {"elapsed_seconds_upper_bound": 20.})
    monkeypatch.setattr(dispatch, "reserve_multi_tpe_delivery", lambda *a, **k: {"remaining_seconds": 80.})
    monkeypatch.setattr(dispatch, "MultiTPEExportStopRecorder", lambda *a: SimpleNamespace(recorded=False))
    monkeypatch.setattr(dispatch, "MultiTPEPublicationStopRecorder", owner)
    monkeypatch.setattr(dispatch, "settle_multi_export_supervision", lambda *a: ({"remaining_seconds": 60.}, False))
    monkeypatch.setattr(dispatch, "settle_multi_publication_supervision", lambda *a: ({}, False))
    monkeypatch.setattr(dispatch, "load_published_multi_tpe_delivery", lambda *a, **k: "observed")
    monkeypatch.setattr(dispatch, "_settle_failure", lambda *a: pytest.fail("previous owner stop reused"))
    if owner_failure:
        with pytest.raises(ValueError, match="publication owner failed"):
            dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    else:
        assert dispatch.execute_multi_root_delivery(repo, tmp_path, "run") == "observed"
    assert calls[0][0] is dispatch._search_worker
    assert calls[1:] == [(dispatch._export_worker, 80.)] + ([] if owner_failure else [(dispatch._publication_worker, 60.)])
    assert repo.get_run("run")["status"] == "running"


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_actual_multi_root_dispatch_then_finalization(tmp_path):
    repo, root = setup(tmp_path)
    result = dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    assert result.outputs["summary"]["hpo"]["selection_values"]
    run = repo.get_run("run")
    assert run["status"] == "running" and "tpe_completion" not in run
    assert run["tpe_publication_settlement"]["settlement_performed"]
    before = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    assert _files(root) == before
    final, reused = complete_multi_tpe_run(repo, tmp_path, "run")
    assert final["status"] == "succeeded" and not reused
    assert final["tpe_finalization"]["reserved_epochs"] == 2
    assert final["tpe_finalization"]["remaining_seconds"] > 0
    assert load_completed_multi_tpe_run(repo, tmp_path, "run")["run"] == final
