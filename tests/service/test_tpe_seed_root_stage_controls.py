"""Real preclaim cancellation/timeout and failed stop persistence at two stages."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_seed_export_supervision as export_hooks
from dsnnml.service import tpe_seed_root_export_supervision as export
from dsnnml.service import tpe_seed_root_publication_supervision as publication
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD, reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_settlement import ROOT_EXPORT_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_settlement import ROOT_PUBLICATION_SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof, _paused_proof
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_execution import registered_root


def _pause_export_after_reservation(context):
    from dsnnml.service import tpe_seed_root_delivery as delivery

    delivery._export_selected_seed = lambda *args: _paused_proof(context)
    return export._root_export_worker(context)


def _pause_publication_after_model(context):
    from dsnnml._paths import plain_path

    link = os.link

    def paused_link(source, target, *args, **kwargs):
        result = link(source, target, *args, **kwargs)
        if plain_path(target) == context.runtime.local_workspace() / "onnx/blackbox_step.onnx":
            _paused_proof(context)
        return result

    os.link = paused_link
    return publication._root_publication_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows postclaim process controls")
@pytest.mark.parametrize("stage", ["export", "publication"])
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_root_stage_postclaim_controls_preserve_partial_work(tmp_path, monkeypatch, stage, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    if stage == "publication":
        export.execute_owned_root_export(repository, tmp_path, "run")
    root = tmp_path / "run"
    original, files = repository.get_run("run"), _files(root)
    module = export if stage == "export" else publication
    dispatch = module.execute_owned_root_export if stage == "export" else module.execute_owned_root_publication
    worker = "_root_export_worker" if stage == "export" else "_root_publication_worker"
    bill = original[ROOT_DELIVERY_FIELD if stage == "export" else ROOT_EXPORT_SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(module, worker, _pause_export_after_reservation if stage == "export"
                        else _pause_publication_after_model)
    if mode == "timeout":
        monkeypatch.setattr(module, "NodeProcessExecutor",
                            lambda **kwargs: NodeProcessExecutor(**{**kwargs, "timeout_seconds": 30}))
    marker = root / "test-completion-proof-paused"
    token = _CancelAtProof(marker) if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        dispatch(repository, tmp_path, "run", cancellation_token=token)
    assert marker.exists()
    report = getattr(failure.value, "seeded_root_" + stage + "_settlement")
    stop = getattr(failure.value, "seeded_root_" + stage + "_stopped")
    assert report["phase"] == ("canceled" if mode == "cancel" else stage + "_interrupted")
    assert stop["tree_exit_status"] == "observed_empty_owned_job"
    assert stop["timed_out"] == (mode == "timeout")
    assert stop["elapsed_seconds_upper_bound"] >= stop["process_elapsed_seconds_upper_bound"] > 0
    assert report["charged_seconds"] == bill["charged_seconds"] + stop["elapsed_seconds_upper_bound"]
    assert report["remaining_seconds"] == max(0., bill["remaining_seconds"] - stop["elapsed_seconds_upper_bound"])
    assert not report["artifacts"]
    current = repository.get_run("run")
    assert current["status"] == "running"
    if stage == "export":
        assert (root / "seeded-tpe-delivery/reservation.json").exists()
        assert (root / "seeded-tpe-delivery/terminal.json").exists() == (mode == "cancel")
        assert current[ROOT_DELIVERY_FIELD]["phase"] == ("canceled" if mode == "cancel" else "executing")
    else:
        assert (root / "onnx/blackbox_step.onnx").exists()
        assert not (root / "seeded-tpe-root-publication.json").exists()
        assert current[ROOT_PUBLICATION_FIELD]["phase"] == ("canceled" if mode == "cancel" else "publishing")
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises((ValueError, NodeExecutionError)):
        dispatch(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows stage process controls")
@pytest.mark.parametrize("stage", ["export", "publication"])
@pytest.mark.parametrize("mode", ["cancel", "timeout", "stop_write_failure"])
def test_root_stage_preclaim_controls_preserve_evidence(tmp_path, monkeypatch, stage, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    if stage == "publication":
        export.execute_owned_root_export(repository, tmp_path, "run")
    root = tmp_path / "run"
    original, files = repository.get_run("run"), _files(root)
    module = export if stage == "export" else publication
    dispatch = module.execute_owned_root_export if stage == "export" else module.execute_owned_root_publication
    worker = "_root_export_worker" if stage == "export" else "_root_publication_worker"
    hooks = export_hooks if stage == "export" else publication
    receipt_name = "seeded-tpe-export-exit.json" if stage == "export" else "seeded-tpe-root-publication-exit.json"
    field = ROOT_EXPORT_SETTLEMENT_FIELD if stage == "export" else ROOT_PUBLICATION_SETTLEMENT_FIELD
    bill = original[ROOT_DELIVERY_FIELD if stage == "export" else ROOT_EXPORT_SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(module, worker, _crash if mode == "stop_write_failure" else _paused_proof)
    if mode == "timeout":
        monkeypatch.setattr(module, "NodeProcessExecutor",
                            lambda **kwargs: NodeProcessExecutor(**{**kwargs, "timeout_seconds": 15}))
    attempts = []
    if mode == "stop_write_failure":
        publish = hooks._publish

        def fail_stop(path, value):
            if path.name == receipt_name:
                attempts.append(path)
                raise OSError("injected stage stop receipt failure")
            return publish(path, value)
        monkeypatch.setattr(hooks, "_publish", fail_stop)
    token = _CancelAtProof(root / "test-completion-proof-paused") if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        dispatch(repository, tmp_path, "run", cancellation_token=token)
    current = repository.get_run("run")
    assert current["status"] == "running"
    settlement_attr = "seeded_root_" + stage + "_settlement"
    if mode == "stop_write_failure":
        assert len(attempts) == 1
        assert "exitcode=85" in str(failure.value)
        assert "injected stage stop receipt failure" in str(failure.value.__cause__.exit_evidence_error)
        assert not hasattr(failure.value, settlement_attr)
        assert not (root / receipt_name).exists() and current == original
    else:
        report = getattr(failure.value, settlement_attr)
        assert report["phase"] == "preclaim_stopped"
        stop = getattr(failure.value, "seeded_root_" + stage + "_stopped")
        assert stop["tree_exit_status"] == "observed_empty_owned_job" and stop["timed_out"] == (mode == "timeout")
        assert stop["elapsed_seconds_upper_bound"] >= stop["process_elapsed_seconds_upper_bound"] > 0
        assert report["charged_seconds"] == bill["charged_seconds"] + stop["elapsed_seconds_upper_bound"]
        assert report["remaining_seconds"] == max(0., bill["remaining_seconds"] - stop["elapsed_seconds_upper_bound"])
        assert not report["artifacts"] and report["terminal_sha256"] is None
        assert current == {**original, field: report}
        assert (root / "test-completion-proof-paused").exists()
    if stage == "export":
        assert current[ROOT_DELIVERY_FIELD] == original[ROOT_DELIVERY_FIELD]
        assert not (root / "seeded-tpe-delivery").exists()
    else:
        assert ROOT_PUBLICATION_FIELD not in current
        assert not (root / "seeded-tpe-root-publication.json").exists()
        assert not (root / "onnx/blackbox_step.onnx").exists()
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises((ValueError, NodeExecutionError)):
        dispatch(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after


@pytest.mark.skipif(os.name != "nt", reason="Actual partial export stop persistence")
def test_export_exit_without_total_duration_never_settles(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    root = tmp_path / "run"
    original, files = repository.get_run("run"), _files(root)
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(export, "_root_export_worker", _crash)
    publish, attempts = export._publish, []

    def fail_duration(path, value):
        if path.name == "seeded-tpe-root-export-duration.json":
            attempts.append(path)
            raise OSError("injected total duration write failure")
        return publish(path, value)
    monkeypatch.setattr(export, "_publish", fail_duration)
    with pytest.raises(NodeExecutionError) as failure:
        export.execute_owned_root_export(repository, tmp_path, "run")
    assert len(attempts) == 1 and "exitcode=85" in str(failure.value)
    assert "injected total duration write failure" in str(failure.value.__cause__.exit_evidence_error)
    assert failure.value.seeded_root_export_stop_error
    assert not hasattr(failure.value, "seeded_root_export_settlement")
    assert (root / "seeded-tpe-export-exit.json").exists()
    assert not (root / "seeded-tpe-root-export-duration.json").exists()
    assert repository.get_run("run") == original
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises((ValueError, NodeExecutionError)):
        export.execute_owned_root_export(repository, tmp_path, "run")
    assert repository.get_run("run") == original and _files(root) == after
