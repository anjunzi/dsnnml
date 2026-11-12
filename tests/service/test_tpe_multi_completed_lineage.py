"""Completed multi lineage routing; completion proof mocked, no numeric claim."""

import pytest

from dsnnml.service import tpe_completion
from dsnnml.service.tpe_delivery_preparation_supervision import _frozen_closed_status
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from dsnnml.service.tpe_retry_authority import _inspect_retry_lineage
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("fault", [None, "proof", "replica"])
def test_completed_vector_lineage_requires_its_binding_and_replica(tmp_path, monkeypatch, fault):
    repo, _, source = _source(tmp_path)
    proposal = child(source, "completed")
    repo.reserve_retry(source=source, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    record = _status(repo, root, proposal, "succeeded")
    directory = root / "tpe-completion"
    directory.mkdir()
    replica = dict(record["run"])
    if fault == "replica":
        replica["source_job_id"] = "elsewhere"
    (directory / "run.json").write_bytes(_bytes(replica))
    calls = []

    def binding(*args, **kwargs):
        calls.append(args)
        if fault == "proof":
            raise ValueError("invalid multi completion proof")
        return {"verified_fixture": True}

    def forbidden(*args, **kwargs):
        raise AssertionError("scalar completion reader")
    monkeypatch.setattr(tpe_completion, "inspect_multi_completion_binding", binding)
    monkeypatch.setattr(tpe_completion, "inspect_completion_binding", forbidden)
    with pytest.raises(ValueError):
        _inspect_retry_lineage(repo, tmp_path, "run", root.name, _contract=MULTI_CONTRACT)
    if fault:
        with pytest.raises(ValueError):
            _inspect_retry_lineage(repo, tmp_path, "run", root.name, _historical=True, _contract=MULTI_CONTRACT)
    else:
        assert _inspect_retry_lineage(repo, tmp_path, "run", root.name,
            _historical=True, _contract=MULTI_CONTRACT) == [source, record]
        assert _frozen_closed_status(repo, root, record, _multi=True) == _bytes({"verified_fixture": True})
    assert calls


@pytest.mark.parametrize("entry", ["source", "prepared"])
def test_vector_readers_use_finalization_readonly_repository(tmp_path, monkeypatch, entry):
    from dsnnml.service import tpe_delivery_recovery as recovery

    repo, _, record = _source(tmp_path)
    record = _status(repo, tmp_path / "run", record["run"], "running")
    with repo._connect() as connection:
        repo._upsert_run(connection, {**record["run"], recovery.FIELD: {"phase": "exported"}})
    record = repo.get_run_with_order("run")
    reader = tpe_completion._FinalizationReader(repo, (record,), (record,), None)
    expected = {"full_proof_fixture": True}
    name = "inspect_multi_delivery_recovery" if entry == "source" else "load_multi_delivery_execution_prepared"
    dependency = "_inspect_delivery_recovery" if entry == "source" else "_load_prepared_delivery"
    monkeypatch.setattr(recovery, dependency, lambda *a, **k: expected)
    # Bypass only the audit decorators; exercise the real reader boundary.
    assert getattr(recovery, name).__wrapped__(
        reader, tmp_path, "parent", "run") == expected
