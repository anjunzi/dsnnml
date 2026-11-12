"""Admission control seam with real snapshot fences, stubbed numerical proof."""

import time

import pytest

from dsnnml.service.tpe_retry_admission import register_seeded_retry
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence

pytest_plugins = ["tests.service.test_tpe_seed_retry_admission"]


@pytest.fixture
def guarded(configured, monkeypatch):
    manager, observations = configured
    proofs = []

    @reuse_seeded_evidence
    def closure(repository, root, run_id, *, cancellation_token=None):
        proofs.append(run_id)
        cancellation_token.raise_if_requested("stubbed_numerical_proof")
        return {"stubbed_closure": True}

    monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source", closure)
    return manager, observations, proofs


@pytest.mark.parametrize("fault", ["bytes", "authority", "data", "deadline", "cancel"])
def test_change_during_data_observation_cannot_register(guarded, tmp_path, monkeypatch, fault):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.service import tpe_data_preview
    from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order

    manager, observations, proofs = guarded
    original = tpe_data_preview.inspect_isolated
    clock = time.monotonic
    offset = [0.]
    monkeypatch.setattr(time, "monotonic", lambda: clock() + offset[0])

    def changed(*args, **kwargs):
        value = original(*args, **kwargs)
        if fault == "bytes":
            path = tmp_path / "run/status.json"
            path.write_bytes(path.read_bytes() + b" ")
        elif fault == "authority":
            manager._orders.upsert_run({**manager._orders.get_run("run"), "note": "changed during observation"})
        elif fault == "data":
            order = manager._orders.get_run_with_order("run")["order"]
            compiled = prepare_seeded_tpe_order(order, tmp_path / "run", "run")
            path = compiled["context"].inputs["training_data"].local_path(verify_checksum=False)
            path.write_bytes(path.read_bytes() + b" ")
        elif fault == "deadline":
            offset[0] = 46.
        else:
            token = CancellationToken()
            token.request("stop admission observation")
            token.raise_if_requested("data_observation")
        return value

    monkeypatch.setattr(tpe_data_preview, "inspect_isolated", changed)
    expected = TimeoutError if fault == "deadline" else CancellationRequested if fault == "cancel" else ValueError
    with pytest.raises(expected):
        register_seeded_retry(manager, "run", idempotency_key="guarded", allowed_roots=[tmp_path])
    assert len(proofs) == len(observations) == 1
    assert len(manager._orders.list_runs()) == 1 and not manager._futures


def test_failed_request_discards_observation_before_next_request(guarded, tmp_path, monkeypatch):
    from dsnnml.service import tpe_data_preview

    manager, observations, proofs = guarded
    original = tpe_data_preview.inspect_isolated

    def interrupted(*args, **kwargs):
        raise OSError("data observation interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(tpe_data_preview, "inspect_isolated", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            register_seeded_retry(manager, "run", idempotency_key="same-key", allowed_roots=[tmp_path])
    assert len(proofs) == 1 and len(manager._orders.list_runs()) == 1
    assert tpe_data_preview.inspect_isolated is original
    child, replay = register_seeded_retry(manager, "run", idempotency_key="same-key", allowed_roots=[tmp_path])
    assert not replay and child["status"] == "pending"
    assert len(proofs) == 2 and len(observations) == 1
    assert len(manager._orders.list_runs()) == 2 and not manager._futures
