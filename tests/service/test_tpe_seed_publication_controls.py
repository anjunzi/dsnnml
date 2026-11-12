"""Real parent cancellation and owner timeout after first published file."""

import os
import time

import pytest

from dsnnml._paths import plain_path
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_publication_inspection import load_published_seeded_delivery
from dsnnml.service.tpe_seed_publication_settlement import settle_seeded_publication
from dsnnml.service.tpe_seed_publication_supervision import inspect_seeded_publication_stopped
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import (
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_publication_dispatch import _no_training_publication_worker
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def _pause_after_first_file(context):
    root = context.runtime.local_workspace()
    link = os.link
    def pause(source, target, *args, **kwargs):
        result = link(source, target, *args, **kwargs)
        if plain_path(target) == root / "onnx/blackbox_step.onnx":
            (root / "test-publication-paused").touch(exist_ok=False)
            until = time.monotonic() + 45
            while time.monotonic() < until:
                context.cancellation_token.raise_if_requested("test_publication_pause")
                time.sleep(.02)
            raise RuntimeError("test owner did not stop publication")
        return result
    os.link = pause
    return _no_training_publication_worker(context)


class _CancelPublicationAtMarker(CancellationToken):
    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    @property
    def is_requested(self):
        if self.marker.exists():
            self.request("test parent cancellation after first published file")
        return super().is_requested


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned publication controls")
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_parent_stops_publication_and_preserves_accounting(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserve_seeded_delivery(repository, tmp_path, "child")
    execute_owned_seeded_export(repository, tmp_path, "child")
    record = repository.get_run_with_order("child")
    bill = record["run"][EXPORT_SETTLEMENT_FIELD]
    root = tmp_path / "child"
    protected = [root / "tpe", root / "seeded-tpe-delivery", tmp_path / "run"]
    before = [_files(path) for path in protected]
    context = prepare_seeded_tpe_order(record["order"], root, "child")["context"]
    request = NodeExecutionRequest(f"child:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    marker = root / "test-publication-paused"
    monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker", _pause_after_first_file)
    if mode == "timeout":
        def shorter(**kwargs):
            return NodeProcessExecutor(**{**kwargs, "timeout_seconds": 20})
        monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch.NodeProcessExecutor", shorter)
    token = _CancelPublicationAtMarker(marker) if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        execute_owned_seeded_publication(repository, tmp_path, "child", cancellation_token=token)
    assert marker.exists(), "must stop after publishing, not during Python startup or source verification"
    current = repository.get_run("child")
    report = current[PUBLICATION_SETTLEMENT_FIELD]
    phase = "canceled" if mode == "cancel" else "interrupted"
    assert report == failure.value.seeded_publication_settlement and report["phase"] == phase
    assert settle_seeded_publication(repository, request, record["order"], bill, mode=phase) == report
    stopped = inspect_seeded_publication_stopped(request, record["order"], bill)
    assert stopped["tree_exit_status"] == "observed_empty_owned_job"
    assert stopped["timed_out"] == (mode == "timeout")
    assert (stopped["exitcode"] == 0) == (mode == "cancel")
    assert current[PUBLICATION_FIELD]["phase"] == ("canceled" if mode == "cancel" else "publishing")
    assert report["charged_seconds"] == bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert report["remaining_seconds"] == max(0., bill["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
    assert report["reserved_epochs"] == 9 and not report["run_success_authorized"]
    assert report["artifacts"] == {} and report["observed_targets"] == ["onnx/blackbox_step.onnx"]
    assert (report["publication_seconds_observed"] is None) == (mode == "timeout")
    assert current["status"] == "running" and not (root / "seeded-tpe-publication.json").exists()
    assert (root / "onnx/blackbox_step.onnx").is_file() and not (root / "cnn/cnn_field.pt").exists()
    with pytest.raises(ValueError):
        load_published_seeded_delivery(repository, tmp_path, "child")
    with pytest.raises((ValueError, NodeExecutionError)):
        execute_owned_seeded_publication(repository, tmp_path, "child")
    assert [_files(path) for path in protected] == before
