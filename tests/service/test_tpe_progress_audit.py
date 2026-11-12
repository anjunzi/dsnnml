"""Repeated real CNN progress inspections in one fenced delivery observation."""

from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import cnn_execution, tpe_delivery_audit as audit
from dsnnml.service.tpe_cnn_evidence import cnn_progress
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_cnn_completion import prepared


def _covered(root, operation):
    """Use the real operation-local guard; no repository/HTTP qualification."""
    @audit.audit_scope
    def run():
        return audit._reuse_observation(object(), object(), operation,
            lambda: (({"run": {"job_id": "run"}},), (), "identity"), coverage_root=root)
    return run()


def test_repeated_progress_decodes_once_per_live_observation(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    event = journal.read()["state"]["history"][-1]
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    original, calls, saved = cnn_execution.execute_cnn_field, [], []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cnn_execution, "execute_cnn_field", counted)

    def inspect():
        return cnn_progress(journal.identity, event, context, tmp_path)

    def operation():
        first = inspect()
        first["progress"]["caller_edit"] = True
        assert "caller_edit" not in inspect()["progress"]
        assert len(calls) == 1, "same guarded checkpoint was numerically decoded again"
        saved.append(copy_context())
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(copy_context().run, inspect).result()
        assert len(calls) == 2, "another thread borrowed the observation"

    _covered(tmp_path, operation)
    saved[0].run(inspect)
    assert len(calls) == 3, "closed context retained a numerical proof"
    inspect()
    assert len(calls) == 4, "ordinary inspection acquired a persistent cache"
    assert _files(tmp_path) == before


@pytest.mark.parametrize("fault", ["checkpoint", "dataset", "parameters", "input", "runtime", "cancel"])
def test_repeated_progress_rejects_changed_inputs(tmp_path, monkeypatch, fault):
    journal, context = prepared(tmp_path)
    event = journal.read()["state"]["history"][-1]
    _forbid_writes(monkeypatch)

    def operation():
        cnn_progress(journal.identity, event, context, tmp_path)
        if fault == "checkpoint":
            next(context.runtime.local_workspace().rglob("*.pt")).write_bytes(b"corrupt")
        elif fault == "dataset":
            with (tmp_path / "data.npz").open("ab") as stream:
                stream.write(b"changed")
        elif fault == "parameters":
            context.payload["parameters"]["epochs"] = 2
        elif fault == "input":
            context.inputs["training_data"].metadata["contract_id"] = "unsupported"
        elif fault == "runtime":
            context.runtime.metadata["execution_shape"] = "cnn_temporal_v1"
        else:
            context.cancellation_token = CancellationToken()
            context.cancellation_token.request("stop repeated inspection")
        with pytest.raises((ValueError, CancellationRequested)):
            cnn_progress(journal.identity, event, context, tmp_path)

    _covered(tmp_path, operation)
    assert audit._CURRENT.get() is None


@pytest.mark.parametrize("mode", ["uncovered", "disabled", "exit_change", "numeric_change"])
def test_numerical_reuse_retains_fallback_and_outer_exit_guards(tmp_path, mode):
    calls, probes = [], []

    def complete():
        calls.append(1)
        return {"proof": [1]}

    def snapshot():
        probes.append(1)
        return "changed" if mode == "numeric_change" and len(probes) == 4 else "same"

    def numerical():
        return audit.reuse_numerical_observation("candidate", complete, snapshot)

    @audit.audit_scope
    def operation():
        if mode == "disabled":
            audit._CURRENT.get()[2]["reuse"] = False
        if mode in {"disabled", "uncovered"}:
            numerical()
            numerical()
            assert len(calls) == 2 and not probes
            return
        checks = []

        def outer_snapshot():
            checks.append(1)
            identity = "changed" if mode == "exit_change" and len(checks) == 2 else "same"
            return (({"run": {"job_id": "run"}},), (), identity)

        def inner():
            numerical()["proof"].append("caller edit")
            assert numerical() == {"proof": [1]}

        with pytest.raises(ValueError, match="evidence changed"):
            audit._reuse_observation(object(), object(), inner, outer_snapshot, coverage_root=tmp_path)
        assert len(calls) == 1

    operation()
    assert audit._CURRENT.get() is None
