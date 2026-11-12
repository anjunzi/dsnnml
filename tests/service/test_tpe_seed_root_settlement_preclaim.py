"""Preclaim stop inspection: absence alone is never proof or permission."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from tests.service.test_tpe_seed_root_pending_settlement import Reader


@pytest.mark.parametrize("mode", ["valid", "consumed", "missing_stop", "wrong_source", "record_race", "stop_race", "completed"])
def test_preclaim_inspection_requires_real_stable_source(tmp_path, monkeypatch, mode):
    repository = Reader()
    if mode != "consumed":
        repository.record["run"].pop(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    before = copy.deepcopy(repository.record)
    events = []

    def owner(*args):
        if mode == "wrong_source":
            raise ValueError("source differs")
        return {"supervision_sha256": "owner"}

    def stop(*args):
        events.append("stop")
        if mode == "missing_stop":
            raise FileNotFoundError("missing exit")
        return dict(elapsed_seconds_upper_bound=2. if mode == "stop_race" and events.count("stop") == 2 else 1.,
                    time_scope="through_owned_settlement_process_stop")

    def proof(reader, jobs_root, run_id, *, cancellation_token):
        events.append("proof")
        reader.get_run_with_order(run_id)
        if mode == "record_race":
            repository.record["run"]["maintenance_note"] = "concurrent"
        return dict(phase="completed" if mode == "completed" else "preclaim_stopped",
                    completion_committed=mode == "completed")

    monkeypatch.setattr(supervision, "_owner_fields", owner)
    monkeypatch.setattr(supervision, "inspect_root_settlement_stopped", stop)
    monkeypatch.setattr(supervision, "inspect_root_finalization", proof)
    monkeypatch.setattr(supervision, "prepare_seeded_tpe_order", lambda *args: {
        "context": SimpleNamespace(stage_id="s", node_id="n", envelope=None, runtime=None)})
    if mode == "valid":
        result = supervision.inspect_preclaim_root_settlement_stopped(repository, tmp_path, "run")
        assert result["phase"] == "preclaim_stopped" and result["owner_liveness"] == "observed_empty_owned_job"
        assert not result["recovery_authorized"] and not result["settlement_performed"]
        assert result["settlement_elapsed_seconds_upper_bound"] == 1.
        assert events == ["stop", "proof", "stop"]
    else:
        with pytest.raises(FileNotFoundError if mode == "missing_stop" else ValueError):
            supervision.inspect_preclaim_root_settlement_stopped(repository, tmp_path, "run")
    if mode == "record_race":
        before["run"]["maintenance_note"] = "concurrent"
    assert repository.record == before and not list(tmp_path.iterdir())
    if mode in {"consumed", "wrong_source"}:
        assert not events
