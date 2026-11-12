"""Joint proof ordering and race rejection; leaf evidence is synthetic."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from tests.service.test_tpe_seed_root_pending_settlement import Reader


@pytest.mark.parametrize("mode", ["valid", "unowned", "wrong_owner", "record_race", "stop_race", "late_record_race", "cancel"])
def test_joined_stop_requires_stable_claim_and_proof(tmp_path, monkeypatch, mode):
    repository = Reader()
    claim = repository.record["run"][ROOT_FINALIZATION_SETTLEMENT_FIELD]
    if mode != "unowned":
        claim["supervision_sha256"] = "wrong" if mode == "wrong_owner" else "owner"
    before = copy.deepcopy(repository.record)
    events = []
    token = CancellationToken()
    monkeypatch.setattr(supervision, "_owner_fields", lambda *args: {"supervision_sha256": "owner"})
    monkeypatch.setattr(supervision, "prepare_seeded_tpe_order", lambda *args: {
        "context": SimpleNamespace(stage_id="s", node_id="n", envelope=None, runtime=None)})

    def stopped(*args):
        events.append("stop")
        if mode == "late_record_race" and events.count("stop") == 2:
            repository.record["run"]["maintenance_note"] = "changed"
        return dict(elapsed_seconds_upper_bound=3. if mode == "stop_race" and events.count("stop") == 2 else 2.,
                    time_scope="through_owned_settlement_process_stop")

    def pending(reader, jobs_root, run_id, *, cancellation_token):
        events.append("proof")
        reader.get_run_with_order(run_id)
        if mode == "record_race":
            repository.record["run"]["maintenance_note"] = "changed"
        if mode == "cancel":
            token.request("cancel joint proof")
        return {"owner_liveness": "unproven"}

    monkeypatch.setattr(supervision, "inspect_root_settlement_stopped", stopped)
    monkeypatch.setattr(supervision, "inspect_pending_root_finalization_settlement", pending)
    if mode == "valid":
        result = supervision.inspect_stopped_pending_root_settlement(repository, tmp_path, "run", cancellation_token=token)
        assert result["owner_liveness"] == "observed_empty_owned_job"
        assert result["settlement_elapsed_seconds_upper_bound"] == 2.
        assert not result["settlement_performed"] and not result["recovery_authorized"]
        assert not result["run_success_authorized"]
        assert events == ["stop", "proof", "stop"]
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else ValueError):
            supervision.inspect_stopped_pending_root_settlement(repository, tmp_path, "run", cancellation_token=token)
    if mode in {"record_race", "late_record_race"}:
        before["run"]["maintenance_note"] = "changed"
    assert repository.record == before
    assert not list(tmp_path.iterdir())
    if mode in {"unowned", "wrong_owner"}:
        assert events == []
