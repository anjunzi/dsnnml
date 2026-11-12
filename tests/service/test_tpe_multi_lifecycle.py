"""Vector lifecycle entry and routing; mocked routes are not numerical proof."""

import pytest

from dsnnml.service import tpe_multi_lifecycle as lifecycle
from dsnnml.service.tpe_cancellation import DurableTPECancellation, request_tpe_cancellation
from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved, _entry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_multi_unstarted import unused
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
def test_vector_dispatch_entry_and_durable_prestart_cancel(tmp_path, kind):
    repo, root, owner = unused(tmp_path, kind)
    expected = {"root": "execute_multi_root_delivery", "training": "execute_multi_training_retry_delivery",
                "recovery": "execute_multi_delivery_retry"}[kind]
    assert _entry(repo, tmp_path, root.name, _multi=True).__name__ == expected
    with pytest.raises(ValueError):
        _entry(repo, tmp_path, root.name)
    requested = request_tpe_cancellation(repo, tmp_path, root.name, reason="do not start")
    if kind != "root":
        assert "ancestry_sha256" in requested["request"]["binding"]
    final = lifecycle.execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "canceled" and final == repo.get_run(root.name)
    files = _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    with pytest.raises(ValueError):
        lifecycle.execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert not owner.armed and _files(root) == files
    assert not any(path.name.startswith("tpe") for path in root.iterdir())


@pytest.mark.parametrize("ancestor", ["run", "training"])
def test_vector_durable_cancel_binds_all_ancestors(tmp_path, ancestor):
    repo, root, _ = unused(tmp_path, "training")
    source = _status(repo, root, repo.get_run(root.name), "failed")
    proposal = child(source, "third")
    repo.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repo, target, proposal, "running")
    request_tpe_cancellation(repo, tmp_path, target.name, reason="third stop")
    assert DurableTPECancellation(repo, tmp_path, target.name).is_requested
    key = "run" if ancestor == "run" else root.name
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(key), "changed_ancestor": True})
    with pytest.raises(ValueError):
        assert DurableTPECancellation(repo, tmp_path, target.name).is_requested
    with pytest.raises(ValueError):
        request_tpe_cancellation(repo, tmp_path, target.name, reason="must not rebind")


@pytest.mark.parametrize("fault", ["pending", "device", "contract", "used", "status", "order"])
def test_vector_invalid_entry_never_dispatches_or_changes_state(tmp_path, fault):
    repo, root = setup(tmp_path)
    run = repo.get_run(root.name)
    if fault in {"pending", "device", "contract"}:
        key, value = {"pending": ("status", "pending"), "device": ("device", "cuda"),
                      "contract": ("internal_execution_contract", "wrong")}[fault]
        with repo._connect() as connection:
            repo._upsert_run(connection, {**run, key: value})
    else:
        (root / {"used": "tpe-intent.json", "status": "status.json", "order": "order.json"}[fault]).write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        lifecycle.execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("field,phase,stage", [
    ("tpe_publication_settlement", "published", "postpublication"),
    ("tpe_export_settlement", "exported", "prepublication"),
    ("tpe_recovery_export_settlement", "exported", "prepublication"),
    ("tpe_delivery_recovery", "prepared", "recovery-preexport"),
    ("tpe_recovery_reservation", "prepared", "pretraining"),
    ("tpe_delivery_recovery", "reserved", "preimport"),
    ("tpe_recovery_reservation", "reserved", "preimport"),
    ("tpe_supervised_settlement", "trials_completed", "preexport"),
    ("tpe_delivery_reservation", "reserved", "preexport"),
])
def test_vector_gap_routing_requires_numerical_inspector(tmp_path, monkeypatch, field, phase, stage):
    repo, root = setup(tmp_path)
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), field: {"phase": phase}})
    before, files = repo.get_run(root.name), _files(root)
    calls = []

    def reject(*args, **kwargs):
        calls.append(kwargs["stage"])
        raise ValueError("synthetic state is not proof")

    monkeypatch.setattr(lifecycle, "close_multi_stage_cancellation", reject)
    with pytest.raises(ValueError, match="not proof"):
        lifecycle._close_stopped(repo, tmp_path, root.name, RuntimeError("stop"), True)
    assert calls == [stage] and repo.get_run(root.name) == before and _files(root) == files


def test_vector_unknown_worker_retains_both_errors_and_partial_evidence(tmp_path, monkeypatch):
    from dsnnml.service import tpe_multi_root_dispatch

    repo, root = setup(tmp_path)
    error = RuntimeError("owner has no trusted stop")

    def unknown(*args, **kwargs):
        (root / "tpe-partial.bin").write_bytes(b"retain")
        raise error

    monkeypatch.setattr(tpe_multi_root_dispatch, "execute_multi_root_delivery", unknown)
    with pytest.raises(TPELifecycleUnresolved) as raised:
        lifecycle.execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert raised.value.execution_error is error and raised.value.closure_error is not None
    assert repo.get_run(root.name)["status"] == "running" and (root / "tpe-partial.bin").read_bytes() == b"retain"
    assert not list(root.glob("*completion*"))


@pytest.mark.parametrize("field", ["tpe_retry_preparation_success", "tpe_preparation_success"])
def test_exhausted_gap_without_worker_is_not_mislabeled_canceled(tmp_path, field):
    repo, root, _ = unused(tmp_path, "training" if field.startswith("tpe_retry") else "recovery")
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), field: {"report": {"remaining_seconds": 0.}}})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        lifecycle._close_stopped(repo, tmp_path, root.name, TimeoutError("exhausted"), False)
    assert repo.get_run(root.name) == before and _files(root) == files
