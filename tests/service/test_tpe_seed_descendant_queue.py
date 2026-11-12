"""Synthetic stage records test queue/cancel bindings, not numerical recovery."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_cancellation import DurableTPECancellation, request_tpe_cancellation
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import prepare_queued_seeded_retry, transition_queued_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_seed_queue import pending_child


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("stage", ["training", "preparation", "delivery_import"])
def test_descendant_queue_replay_and_full_ancestry_cancel_binding(tmp_path, start, stage):
    repository, parent = pending_child(tmp_path)
    prior = {**repository.get_run(parent.name), "status": "failed",
             "tpe_seed_recovery_reservation": {},
             "tpe_seed_supervised_settlement": {"phase": "execution_failed"}}
    if stage == "preparation":
        prior.pop("tpe_seed_supervised_settlement")
        prior["tpe_seed_recovery_reservation"] = {"phase": "preparation_failed"}
    if stage == "delivery_import":
        prior.pop("tpe_seed_supervised_settlement")
        prior.pop("tpe_seed_recovery_reservation")
        prior["tpe_seed_delivery_recovery"] = {"phase": "import_failed"}
    with repository._connect() as connection:
        repository._upsert_run(connection, prior)
    (parent / "status.json").write_bytes(_bytes(prior))
    source = repository.get_run_with_order(parent.name)
    proposal = child(source, "descendant")
    repository.reserve_retry(source=source, initial_run=proposal)
    run_id = proposal["job_id"]
    root = tmp_path / run_id
    assert proposal["attempt"] == 3
    prepare_queued_seeded_retry(repository, tmp_path, run_id)
    assert prepare_queued_seeded_retry(repository, tmp_path, run_id)["reused"]
    reason = "" if start else "cancel before start"
    first = transition_queued_seeded_retry(repository, tmp_path, run_id, start=start, reason=reason)
    assert first["dispatch_authorized"] is start
    assert not transition_queued_seeded_retry(repository, tmp_path, run_id, start=start,
                                              reason=reason)["dispatch_authorized"]
    if start:
        saved = request_tpe_cancellation(repository, tmp_path, run_id, reason="descendant stop")
        assert "ancestry_sha256" in saved["request"]["binding"]
        assert request_tpe_cancellation(repository, tmp_path, run_id, reason="ignored")["reused"]
        with pytest.raises(CancellationRequested, match="descendant stop"):
            DurableTPECancellation(repository, tmp_path, run_id).raise_if_requested()
        repository.upsert_run({**repository.get_run("run"), "note": "distant ancestor changed"})
        before = _files(root)
        with pytest.raises(ValueError, match="binding"):
            request_tpe_cancellation(repository, tmp_path, run_id)
        with pytest.raises(ValueError, match="binding"):
            DurableTPECancellation(repository, tmp_path, run_id).raise_if_requested()
        assert _files(root) == before
    assert repository.get_run_with_order(parent.name) == source
