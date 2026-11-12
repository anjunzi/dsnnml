"""Vector cancellation stage selectors and actual SQLite/owner serialization."""

import hashlib
import json

import pytest

from dsnnml.service import tpe_publication as publication
from dsnnml.service import tpe_stage_cancellation as gaps
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_root_dispatch import setup


@pytest.mark.parametrize("stage", ["", "unknown", None, "training"])
def test_vector_stage_selector_rejects_unknown_without_repository_access(stage):
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_cancellation(None, None, None, stage=stage)
    with pytest.raises(ValueError):
        gaps.close_multi_stage_cancellation(None, None, None, stage=stage, reason="cancel")


@pytest.mark.parametrize("stage", ["preimport", "pretraining", "preexport", "recovery-preexport", "prepublication", "postpublication"])
def test_vector_stage_selector_rejects_nonboolean_lifecycle(stage):
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_cancellation(None, None, None, stage=stage, closed=1)


@pytest.mark.parametrize("fault", ["claim", "intent", "receipt", "target", "late_intent", "already_armed", None])
def test_vector_prepublication_close_serializes_with_real_owner_intent(tmp_path, monkeypatch, fault):
    repo, root = setup(tmp_path)
    bill = {"version": "tpe-export-settlement-evidence-v1", "phase": "exported", "run_id": root.name,
            "charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2, "settlement_performed": True}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_export_settlement": bill})
    # Numerical export evidence is intentionally mocked, not its owner or SQLite.
    monkeypatch.setattr(publication, "_verify_source_bill", lambda *a, **k: None)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_multi_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = publication.MultiTPEPublicationStopRecorder(repo, request, order, bill)
    if fault == "claim":
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_publication": {"phase": "publishing"}})
    elif fault == "already_armed":
        owner.arm()
    elif fault == "late_intent":
        original = repo._assert_authority
        def race(connection, observations):
            original(connection, observations)
            (root / "tpe-publication-supervision-start.json").write_text("{}")
        monkeypatch.setattr(repo, "_assert_authority", race)
    elif fault is not None:
        (root / {"intent": "tpe-publication-supervision-start.json", "receipt": "tpe-publication.json",
                 "target": "card.json"}[fault]).write_text("{}")
    before = repo.get_run(root.name)
    if fault is not None:
        with pytest.raises(ValueError, match="unstarted"):
            gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage="prepublication", reason="stop")
        assert repo.get_run(root.name) == before
    else:
        final, reused = gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage="prepublication", reason="stop")
        assert not reused and final["status"] == "canceled" and final["tpe_export_settlement"] == bill
        files = _files(root)
        with pytest.raises(ValueError):
            owner.arm()
        assert _files(root) == files
        assert gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage="prepublication", reason="stop") == (final, True)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("fault", ["receipt", "original_proof", "original_run", "extra_entry", "missing_entry", "final_snapshot"])
def test_closed_preexport_rejects_changed_stopped_bytes_without_reservation(tmp_path, monkeypatch, multi, fault):
    from tests.service.test_tpe_root_dispatch import _setup

    repo, root = (setup if multi else _setup)(tmp_path)
    receipt = root / "tpe-supervised-exit.json"
    receipt.write_bytes(b'{"simulated":true}')
    def bill(*args, **kwargs):
        return {"phase": "trials_completed", "charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2,
                "stopped_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    # Isolate the same direct-root/no-reservation seam seen in real CPU testing.
    # Receipt semantics are mocked, but raw digest, SQLite and close files are real.
    monkeypatch.setattr(gaps, "_preexport_bill", bill)
    def close():
        if multi:
            return gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage="preexport", reason="stop")
        return gaps.close_preexport_cancellation(repo, tmp_path, root.name, reason="stop")
    def inspect():
        if multi:
            return gaps.inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage="preexport", closed=True)
        return gaps.inspect_closed_preexport_cancellation(repo, tmp_path, root.name)
    final, _ = close()
    proof = inspect()
    entry_path = root / "tpe-preexport-cancellation-completion/entry.json"
    if fault == "receipt":
        old_digest = bill()["stopped_receipt_sha256"]
        receipt.write_bytes(receipt.read_bytes() + b" ")
        assert bill()["stopped_receipt_sha256"] != old_digest
    elif fault == "final_snapshot":
        snapshot = entry_path.with_name("run.json")
        snapshot.write_bytes(snapshot.read_bytes() + b" ")
    elif fault == "missing_entry":
        entry_path.unlink()
    else:
        entry = json.loads(entry_path.read_text())
        if fault == "original_proof":
            entry["evidence"]["charged_seconds"] = 0.
        elif fault == "original_run":
            entry["before_run"]["changed_after_close"] = True
        else:
            entry["unknown"] = True
        entry_path.write_bytes(_bytes(entry))
    before = _files(root)
    with pytest.raises((ValueError, OSError)):
        inspect()
    assert repo.get_run(root.name) == final and _files(root) == before
    assert proof["charged_seconds"] == 10.
