"""Actual vector delivery recovery; optimizer updates forbidden in every worker."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_multi_root_dispatch_failures import _export_failure
from tests.service.test_tpe_retry_registration import child
from tests.service.tpe_delivery_worker_guards import _export, _guard, _prepare, _publish, _verify  # noqa: F401


def source_and_retry(tmp_path, monkeypatch):
    repo, source_root = setup(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(root_dispatch, "_export_worker", _export_failure)
        with pytest.raises(NodeExecutionError):
            root_dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_delivery_failure(repo, tmp_path, "run", error="owned root export failed")
    source = repo.get_run_with_order("run")
    proposal = child(source, "vector-dispatch")
    repo.reserve_retry(source=source, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    _status(repo, root, proposal, "running")  # Test owns admission, dispatcher never registers.
    return repo, source_root, root, source


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("cancel", [False, True])
def test_actual_vector_delivery_dispatch_preserves_source_and_budget(tmp_path, monkeypatch, cancel):
    repo, source_root, root, source = source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source_root)
    token = CancellationToken()
    for name, worker in (("verification", _verify), ("preparation", _prepare), ("export", _export), ("publication", _publish)):
        monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
    if cancel:
        original = dispatch.seal_multi_delivery_preparation_success

        def stop(*args, **kwargs):
            result = original(*args, **kwargs)
            token.request("stop before import")
            return result

        monkeypatch.setattr(dispatch, "seal_multi_delivery_preparation_success", stop)
        with pytest.raises(CancellationRequested):
            dispatch.execute_multi_delivery_retry(repo, tmp_path, root.name, cancellation_token=token)
        assert set(repo.get_run(root.name)["tpe_preparation_success"]) == {"verification"}
        assert not (root / "tpe-delivery-preparation-start.json").exists()
        assert not (root / "tpe-delivery-recovery").exists()
    else:
        result = dispatch.execute_multi_delivery_retry(repo, tmp_path, root.name)
        assert result.outputs["summary"]["hpo"]["selection_values"]
        bill = repo.get_run(root.name)["tpe_publication_settlement"]
        assert bill["charged_seconds"] >= source["run"]["tpe_export_settlement"]["charged_seconds"]
        assert bill["reserved_epochs"] == 2
    assert repo.get_run(root.name)["status"] == "running"
    before = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_multi_delivery_retry(repo, tmp_path, root.name)
    assert _files(root) == before
    if not cancel:
        final, reused = complete_multi_tpe_run(repo, tmp_path, root.name)
        assert final["status"] == "succeeded" and not reused
        assert final["tpe_finalization"]["remaining_seconds"] > 0
        assert load_completed_multi_tpe_run(repo, tmp_path, root.name)["run"] == final
    assert repo.get_run_with_order("run") == source and _files(source_root) == source_files
