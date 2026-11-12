"""Real import/export claims; mocked numerical proof within an exact read guard."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_delivery_preparation_supervision as supervision
from dsnnml.service import tpe_delivery_recovery as recovery
from dsnnml.service import tpe_delivery_recovery_execution as execution
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_tpe_multi_export_polling import _export_fixture
from tests.service.test_tpe_multi_recovery_reservation import _prepared


@pytest.mark.parametrize("stage", ["import", "export"])
@pytest.mark.parametrize("fault", [None, "cancel", "ancestor", "fallback"])
def test_stage_guard_avoids_duplicate_queries_but_retains_exit_check(tmp_path, monkeypatch, stage, fault):
    if stage == "import":
        repo, child = _prepared(tmp_path, monkeypatch)
        recovery.reserve_multi_delivery_recovery(repo, tmp_path, "run", child)
        monkeypatch.setattr(supervision, "_require_verification_seal", lambda *a: None)
        module, run = recovery, recovery.prepare_multi_delivery_recovery
    else:
        repo, child, _ = _export_fixture(tmp_path, monkeypatch)
        module, run = execution, execution.execute_multi_delivery_recovery
    token, checks = CancellationToken(), []
    original = module.check_delivery_authorities

    def check(*args, **kwargs):
        checks.append(True)
        return original(*args, **kwargs)

    class Finished(Exception):
        pass

    @audit.audit_scope
    def budget(*args, **kwargs):
        guard = args[4] if stage == "import" else kwargs["cancellation_token"]

        def snapshot():
            return (capture_delivery_authorities(repo, repo.get_run_with_order(child), _contract=MULTI_CONTRACT), (), "identity")

        def read():
            for index in range(100):
                if index == 50 and fault == "cancel":
                    token.request("stop read")
                guard.raise_if_requested("cnn_read")
            if fault == "ancestor":
                with repo._connect() as connection:
                    repo._upsert_run(connection, {**repo.get_run("run"), "error": "changed"})

        if fault == "fallback":
            audit._CURRENT.get()[2]["reuse"] = False
        audit._reuse_observation(repo, "stage-proof", read, snapshot, coverage_root=tmp_path)
        guard.raise_if_requested("before_write")
        raise Finished

    monkeypatch.setattr(module, "check_delivery_authorities", check)
    if stage == "import":
        monkeypatch.setattr(recovery, "_effective_import_budget", budget)
    else:
        monkeypatch.setattr(supervision, "load_multi_delivery_preparation_budget", budget)
    expected = {"cancel": CancellationRequested, "ancestor": ValueError}.get(fault, Finished)
    with pytest.raises(expected):
        run(repo, tmp_path, "run", child, cancellation_token=token)
    assert len(checks) == (101 if fault == "fallback" else 1 if fault is None else 0)
    assert audit._CURRENT.get() is None
