"""Internal vector roots: transactional queue and durable cancellation only."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_cancellation import DurableTPECancellation, request_tpe_cancellation
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from dsnnml.service.tpe_queue import transition_queued_multi_root, transition_queued_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_supervision import prepared
from tests.training.test_tpe_multi_objective_replay import specification


def pending(tmp_path, *, max_reserved_epochs=256):
    order, _, root = prepared(tmp_path, max_reserved_epochs=max_reserved_epochs)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    repository = ProductionOrderRepository(tmp_path)
    run = dict(job_id="run", order_id=order["order_id"], status="pending", device="cpu",
               root_job_id="run", source_job_id="", attempt=1, delivery_options={},
               internal_execution_contract=MULTI_CONTRACT)
    repository.reserve(order=order, job_id="run",
        request_fingerprint=repository.request_fingerprint(order, device="cpu", delivery_options={}),
        idempotency_key=None, initial_run=run)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(run))
    return repository, root


@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_vector_queue_replay_never_redispatches(tmp_path, start, point):
    repository, root = pending(tmp_path)
    reason = "" if start else "cancel pending vector"
    with pytest.raises(ValueError):
        transition_queued_tpe_run(repository, tmp_path, "run", start=start, reason=reason)
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_multi_root(repository, tmp_path, "run", start=start, reason=reason,
                                         cancellation_token=_StopAt(point))
        assert repository.get_run("run")["status"] == (
            "pending" if point == "tpe_queue_before_commit" else "running" if start else "canceled")
    result = transition_queued_multi_root(repository, tmp_path, "run", start=start, reason=reason)
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert result["run"]["status"] == ("running" if start else "canceled")
    assert (root / "status.json").read_bytes() == _bytes(result["run"])
    before = _files(root)
    replay = transition_queued_multi_root(repository, tmp_path, "run", start=start, reason=reason)
    assert replay["reused"] and not replay["dispatch_authorized"]
    with pytest.raises(ValueError):
        transition_queued_multi_root(repository, tmp_path, "run", start=not start)
    assert _files(root) == before and not (root / "tpe").exists()


def test_vector_durable_cancel_keeps_first_reason_and_run_authority(tmp_path):
    repository, root = pending(tmp_path)
    transition_queued_multi_root(repository, tmp_path, "run", start=True)
    before = repository.get_run("run")
    token = DurableTPECancellation(repository, tmp_path, "run")
    assert not token.is_requested
    requested = request_tpe_cancellation(repository, tmp_path, "run", reason="operator stop")
    assert not requested["reused"]
    second = request_tpe_cancellation(repository, tmp_path, "run", reason="different")
    assert second["reused"] and second["request"] == requested["request"]
    assert token.is_requested and token.reason == "operator stop"
    with pytest.raises(CancellationRequested):
        token.raise_if_requested("test")
    assert repository.get_run("run") == before
    assert (root / "status.json").read_bytes() == _bytes(before)
    receipt = requested["request"]
    receipt["binding"]["run"]["internal_execution_contract"] = "cnn-tpe-order-v1"
    (root / "cancel-request.json").write_bytes(_bytes(receipt))
    with pytest.raises(ValueError, match="owner binding"):
        DurableTPECancellation(repository, tmp_path, "run").raise_if_requested("test")
