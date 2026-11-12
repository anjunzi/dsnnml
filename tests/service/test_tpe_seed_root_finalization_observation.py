"""Completed readonly observation must not spend the exhausted execution tail."""

import time
from types import SimpleNamespace

from dsnnml.service import tpe_seed_root_finalization as finalization
from dsnnml.service.tpe_journal import _bytes


def test_completed_read_uses_verified_observation_ceiling(tmp_path, monkeypatch):
    bill = dict(phase="verified", charged_seconds=1., remaining_seconds=1., reserved_epochs=8)
    previous = dict(job_id="run", status="running", **{finalization.ROOT_VERIFICATION_FIELD: bill})
    evidence = dict(version="seeded-tpe-root-completion-evidence-v1", run_id="run",
                    summary={}, acceptance={"status": "failed"}, final_card={}, run_success_authorized=False)
    cost = finalization._finalization_report("run", bill, "completed", .9999)
    entry = dict(version="seeded-tpe-root-completion-v1", run_id="run", before_run=previous,
                 evidence=evidence, finished_at="2026-10-15T12:00:00+08:00",
                 final_card_sha256=finalization._digest(evidence["final_card"]), finalization=cost)
    final = finalization._final_run(entry)
    record = dict(order={}, run=final)
    repository = SimpleNamespace(get_run_with_order=lambda run_id: record)
    directory = tmp_path / "run/seeded-tpe-root-completion"
    directory.mkdir(parents=True)
    for name, value in (("entry", entry), ("run", final), ("card", evidence["final_card"])):
        (directory / (name + ".json")).write_bytes(_bytes(value))

    def verify(reader, jobs_root, run_id, *, cancellation_token):
        # Isolate time plumbing, not numerical evidence (covered by CPU suite).
        time.sleep(.02)
        cancellation_token.raise_if_requested("test_completed_observation")
        assert reader.get_run_with_order(run_id)["run"] == previous
        return dict(evidence=evidence, settlement=bill)
    monkeypatch.setattr(finalization, "inspect_root_completion_verification", verify)
    assert finalization.load_completed_root_run(repository, tmp_path, "run")["run"] == final
    assert repository.get_run_with_order("run") == record
