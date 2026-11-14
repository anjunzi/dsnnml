"""Control-flow checks only; synthetic seals are not numerical acceptance."""

from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_training_dispatch as dispatch
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("fault", [None, "missing", "two_bills", "wrong_child", "unsettled", "authorized", "nan", "over_limit"])
def test_verification_worker_budget_requires_pinned_protected_bill(tmp_path, fault):
    bill = {"child_run_id": "parent", "settlement_performed": True, "recovery_authorized": False,
            "charged_seconds": 20., "remaining_seconds": 100.}
    run = {"job_id": "parent", "attempt": 2, "tpe_supervised_settlement": bill}
    if fault == "missing":
        del run["tpe_supervised_settlement"]
    elif fault == "two_bills":
        run["tpe_retry_preparation_settlement"] = dict(bill)
    elif fault:
        key, value = {"wrong_child": ("child_run_id", "another"), "unsettled": ("settlement_performed", False),
                      "authorized": ("recovery_authorized", True), "nan": ("charged_seconds", float("nan")),
                      "over_limit": ("remaining_seconds", 121.)}[fault]
        bill[key] = value
    if fault:
        with pytest.raises(ValueError):
            dispatch._verification_seconds({"run": run}, tmp_path, 120.)
    else:
        assert dispatch._verification_seconds({"run": run}, tmp_path, 120.) == 100.


@pytest.mark.parametrize("fault", [None, "preparation_owner", "training_owner", "unobserved_stop", "bad_success"])
def test_stage_switch_never_settles_previous_owner(tmp_path, monkeypatch, fault):
    # Simulated orchestration only: _execute below never launches a process.
    monkeypatch.setattr(dispatch, "os", SimpleNamespace(name="nt"))
    repo, root = _setup(tmp_path)
    record = repo.get_run_with_order(root.name)
    compiled = prepare_tpe_order(record["order"], root, root.name)
    calls, settled = [], []
    monkeypatch.setattr(dispatch, "_retry", lambda *a: (record, {}, root, compiled))
    monkeypatch.setattr(dispatch, "_verification_seconds", lambda *a: 100.)

    def owner(*args, **kwargs):
        stage = kwargs.get("stage", "training")
        if fault == stage + "_owner":
            raise RuntimeError("owner creation failed")
        return SimpleNamespace(stage=stage, recorded=False, prepared={}, baseline={"authorities": [{}, record]})

    def execute(request, worker, recorder, seconds, token):
        calls.append((recorder.stage, seconds))
        if fault == "unobserved_stop":
            raise RuntimeError("no observed stop")
        recorder.recorded = True

    monkeypatch.setattr(dispatch, "TPERetryPreparationStopRecorder", owner)
    monkeypatch.setattr(dispatch, "TPERetryStopRecorder", owner)
    monkeypatch.setattr(dispatch, "_execute", execute)
    monkeypatch.setattr(dispatch, "seal_retry_verification_success", lambda *a: ({"report": {"remaining_seconds": 90.}}, False))
    monkeypatch.setattr(dispatch, "seal_retry_import_success", lambda *a: ({"report": {"remaining_seconds": 80.}, "result": {}}, False))
    monkeypatch.setattr(dispatch, "settle_retry_supervision", lambda *a: ({"phase": "failed" if fault == "bad_success" else "trials_completed"}, False))
    monkeypatch.setattr(dispatch, "_settle_failure", lambda *a: settled.append(a[-1]))
    if fault:
        with pytest.raises(ValueError if fault == "bad_success" else RuntimeError):
            dispatch.execute_training_retry(repo, tmp_path, root.name)
        assert settled == (["training"] if fault == "bad_success" else [])
        if fault == "preparation_owner":
            assert calls == [("verification", 100.)]
        elif fault == "training_owner":
            assert calls == [("verification", 100.), ("preparation", 90.)]
    else:
        output = dispatch.execute_training_retry(repo, tmp_path, root.name)
        assert calls == [("verification", 100.), ("preparation", 90.), ("training", 80.)]
        assert not output["delivery_performed"] and not output["run_closed"]
        assert settled == []


def test_unsupported_platform_rejects_before_reading_source(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(dispatch, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(dispatch, "_retry", lambda *a: pytest.fail("unsupported runtime read source"))
    monkeypatch.setattr(dispatch, "_execute", lambda *a: pytest.fail("unsupported runtime dispatched"))
    with pytest.raises(ValueError, match="requires owned Windows or Linux supervision"):
        dispatch.execute_training_retry(None, tmp_path, "unread-source")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", [None, "publication_owner", "unobserved_stop", "settlement_failure"])
def test_delivery_switch_does_not_reuse_export_owner(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)
    record = repo.get_run_with_order(root.name)
    compiled = prepare_tpe_order(record["order"], root, root.name)
    calls, settled = [], []
    monkeypatch.setattr(dispatch, "execute_training_retry", lambda *a, **k: calls.append("training"))
    monkeypatch.setattr(dispatch, "_retry", lambda *a: (record, {}, root, compiled))
    monkeypatch.setattr(dispatch, "reserve_tpe_delivery", lambda *a, **k: {"remaining_seconds": 60.})
    monkeypatch.setattr(dispatch, "TPEExportStopRecorder", lambda *a: SimpleNamespace(recorded=False))

    def publication_owner(*args):
        if fault == "publication_owner":
            raise RuntimeError("new owner failure")
        return SimpleNamespace(recorded=False)

    def execute(request, worker, owner, seconds, token):
        calls.append(seconds)
        if fault == "unobserved_stop":
            raise RuntimeError("unknown stop")
        owner.recorded = True
        if fault == "settlement_failure":
            raise RuntimeError("known stop")

    def failure(*args):
        settled.append(args[-1])
        raise OSError("settlement evidence unavailable")

    monkeypatch.setattr(dispatch, "TPEPublicationStopRecorder", publication_owner)
    monkeypatch.setattr(dispatch, "_execute", execute)
    monkeypatch.setattr(dispatch, "settle_export_supervision", lambda *a: ({"remaining_seconds": 50.}, False))
    monkeypatch.setattr(dispatch, "settle_publication_supervision", lambda *a: calls.append("sealed"))
    monkeypatch.setattr(dispatch, "load_published_tpe_delivery", lambda *a, **k: "verified delivery")
    monkeypatch.setattr(dispatch, "_settle_delivery_failure", failure)
    if fault:
        with pytest.raises(RuntimeError) as raised:
            dispatch.execute_training_retry_delivery(repo, tmp_path, root.name)
        assert calls == ["training", 60.]
        if fault == "settlement_failure":
            assert settled == ["export"]
            assert isinstance(raised.value.tpe_settlement_error, OSError)
        else:
            assert settled == [] and not hasattr(raised.value, "tpe_settlement_error")
    else:
        assert dispatch.execute_training_retry_delivery(repo, tmp_path, root.name) == "verified delivery"
        assert calls == ["training", 60., 50., "sealed"] and settled == []
