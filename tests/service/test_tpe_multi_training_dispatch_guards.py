"""Vector controller preflight and stop classification; no numerical approval."""

from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_multi_training_dispatch as dispatch
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_training_dispatch import _retry, _verification_seconds
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("fault", ["scalar", "status", "order", "source", "device", "contract", "delivery"])
def test_vector_training_preflight_rejects_without_writes(tmp_path, fault):
    repo, _, source = _source(tmp_path)
    proposal = child(source, "preflight")
    repo.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repo, target, proposal, "running")
    if fault == "order":
        (target / "order.json").write_text("{}")
    elif fault == "delivery":
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run("run"), "tpe_delivery_reservation": {}})
    elif fault != "scalar":
        key, value = {"status": ("status", "failed"), "source": ("source_job_id", ""),
                      "device": ("device", "cuda"), "contract": ("internal_execution_contract", "foreign")}[fault]
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(target.name), key: value})
    before = _files(target), repo.get_run(target.name)
    with pytest.raises(ValueError):
        _retry(repo, tmp_path, target.name, _multi=fault != "scalar")
    assert (_files(target), repo.get_run(target.name)) == before


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["unclaimed", "interrupted", "failed", "committed_unconfirmed"])
def test_vector_preparation_failure_classification_defers_to_proof(tmp_path, monkeypatch, stage, mode):
    initial = {} if stage == "verification" else {FIELD: {"phase": "reserved"}}
    current = dict(initial)
    if mode != "unclaimed":
        phase = ({"verification": "reserved", "preparation": "prepared"}[stage] if mode == "committed_unconfirmed"
                 else stage + "_failed" if mode == "failed" else "verifying" if stage == "verification" else "preparing")
        current[FIELD] = {"phase": phase}
    owner = SimpleNamespace(baseline={"authorities": [{"run": initial}]})
    repo = SimpleNamespace(get_run=lambda _: current)
    calls = []
    def inspect(*args, **kwargs):
        calls.append(kwargs)
        return "inspector_result"
    monkeypatch.setattr(dispatch, "settle_multi_retry_preparation_failure", inspect)
    assert dispatch._settle_failure(repo, None, None, tmp_path, owner, stage) == "inspector_result"
    assert calls == [{"stage": stage, "mode": mode}]


@pytest.mark.parametrize("phase,terminal,flags", [
    ("prepared", False, (True, False, False)),
    ("executing", False, (False, True, False)),
    ("executing", True, (False, False, True)),
    ("failed", True, (False, False, False)),
])
def test_vector_training_failure_classifies_without_claiming_proof(tmp_path, monkeypatch, phase, terminal, flags):
    if terminal:
        (tmp_path / "tpe").mkdir()
        (tmp_path / "tpe/retry-terminal.json").write_text("{}")
    repo = SimpleNamespace(get_run=lambda _: {FIELD: {"phase": phase}})
    owner = SimpleNamespace(prepared={"fixture": True})
    calls = []
    monkeypatch.setattr(dispatch, "settle_multi_retry_supervision", lambda *a, **k: calls.append(k))
    dispatch._settle_failure(repo, None, None, tmp_path, owner, "training")
    assert calls == [dict(zip(("preclaim", "interrupted", "uncommitted"), flags))]


@pytest.mark.parametrize("field", ["tpe_supervised_settlement", "tpe_retry_preparation_settlement"])
def test_dispatch_worker_budget_uses_latest_bound_bill_not_root_allowance(field):
    run = {"job_id": "child", "attempt": 3, field: {"child_run_id": "child", "settlement_performed": True,
           "recovery_authorized": False, "charged_seconds": 101., "remaining_seconds": 19.}}
    source = {"run": run}
    assert _verification_seconds(source, None, 120., _multi=True) == 19.
    other = "tpe_supervised_settlement" if field != "tpe_supervised_settlement" else "tpe_retry_preparation_settlement"
    run[other] = dict(run[field])
    with pytest.raises(ValueError):
        _verification_seconds(source, None, 120., _multi=True)
