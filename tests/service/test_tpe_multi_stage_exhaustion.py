"""Exhaustion closure transactions; numerical bill mocked explicitly."""

import hashlib
import json

import pytest

from dsnnml.service import tpe_stage_cancellation as gaps
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_journal import _bytes
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_root_dispatch import setup


@pytest.mark.parametrize("stage", [None, "", "training", "unknown"])
def test_exhaustion_stage_must_be_explicit(stage):
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_exhaustion(None, None, None, stage=stage)
    with pytest.raises(ValueError):
        gaps.close_multi_stage_exhaustion(None, None, None, stage=stage, reason="exhausted")


@pytest.mark.parametrize("closed", [None, 0, 1, "false"])
def test_exhaustion_lifecycle_must_be_boolean(closed):
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_exhaustion(None, None, None, stage="preexport", closed=closed)


def prepared(tmp_path, monkeypatch, *, charged=120., remaining=0.):
    repo, root = setup(tmp_path)
    receipt = root / "tpe-supervised-exit.json"
    receipt.write_bytes(b'{"test_only":true}')

    def bill(*args, **kwargs):
        return {"phase": "trials_completed", "charged_seconds": charged, "remaining_seconds": remaining,
                "reserved_epochs": 2, "stopped_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}

    monkeypatch.setattr(gaps, "_preexport_bill", bill)
    return repo, root


@pytest.mark.parametrize("charged,remaining", [(119., 0.), (120., 1.), (120., False), (True, 0.),
    (float("nan"), 0.), (float("inf"), 0.), (120., -1.), (120., float("nan"))])
def test_exhaustion_rejects_invalid_or_nonexhausted_bill_without_writing(tmp_path, monkeypatch, charged, remaining):
    repo, root = prepared(tmp_path, monkeypatch, charged=charged, remaining=remaining)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="exhausted cumulative"):
        gaps.close_multi_stage_exhaustion(repo, tmp_path, root.name, stage="preexport", reason="empty")
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", [None, "receipt", "evidence", "original", "final", "missing", "late_intent"])
def test_exhaustion_closes_failed_and_revalidates_original_decision(tmp_path, monkeypatch, fault):
    repo, root = prepared(tmp_path, monkeypatch)
    before = repo.get_run(root.name)
    if fault == "late_intent":
        original = repo._assert_authority

        def race(connection, records):
            original(connection, records)
            (root / "tpe-export-supervision-start.json").write_text("{}")

        monkeypatch.setattr(repo, "_assert_authority", race)
        with pytest.raises(ValueError):
            gaps.close_multi_stage_exhaustion(repo, tmp_path, root.name, stage="preexport", reason="empty")
        assert repo.get_run(root.name) == before
        return
    final, reused = gaps.close_multi_stage_exhaustion(repo, tmp_path, root.name, stage="preexport", reason="empty")
    assert not reused and final["status"] == "failed"
    assert not any(key.startswith("tpe_") for key in final)
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = gaps.inspect_multi_stage_exhaustion(reader, tmp_path, root.name, stage="preexport", closed=True)
    assert proof["budget_exhausted"] and proof["remaining_seconds"] == 0. and proof["charged_seconds"] == 120.
    assert not proof["next_stage_started"] and not proof["recovery_authorized"]
    assert gaps.close_multi_stage_exhaustion(repo, tmp_path, root.name, stage="preexport", reason="empty") == (final, True)
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_cancellation(reader, tmp_path, root.name, stage="preexport", closed=True)
    entry = root / "tpe-preexport-exhaustion-completion/entry.json"
    if fault == "receipt":
        path = root / "tpe-supervised-exit.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "missing":
        entry.unlink()
    elif fault == "final":
        entry.with_name("run.json").write_bytes(b"{}")
    elif fault:
        value = json.loads(entry.read_text())
        if fault == "evidence":
            value["evidence"]["charged_seconds"] += 1.
        else:
            value["before_run"]["changed"] = True
        entry.write_bytes(_bytes(value))
    if fault:
        files = _files(root)
        with pytest.raises((ValueError, OSError)):
            gaps.inspect_multi_stage_exhaustion(reader, tmp_path, root.name, stage="preexport", closed=True)
        assert _files(root) == files and repo.get_run(root.name) == final
