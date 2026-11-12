"""Actual vector root/training/recovery gaps retain completed-stage evidence."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service import tpe_stage_cancellation as gaps
from dsnnml.service.tpe_completion import complete_multi_tpe_run
from dsnnml.service.tpe_delivery_reservation import reserve_multi_tpe_delivery
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child

CASES = [(kind, stage, False) for kind in ("root", "training", "recovery")
         for stage in ("prepublication", "postpublication")]
CASES += [(kind, "preexport", reserved) for kind in ("root", "training") for reserved in (False, True)]
CASES += [("recovery", stage, False) for stage in ("preimport", "recovery-preexport")]


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("kind,stage,reserved", CASES)
def test_actual_vector_delivery_gap_cancels_without_refunding_or_starting_next(tmp_path, monkeypatch, kind, stage, reserved):
    if kind == "root":
        repo, root = setup(tmp_path)
        source_root = source = None
        dispatch, execute = root_dispatch, root_dispatch.execute_multi_root_delivery
    else:
        helpers = training_helpers if kind == "training" else recovery_helpers
        repo, source_root, root, source = helpers.source_and_retry(tmp_path, monkeypatch)
        dispatch = training_dispatch if kind == "training" else recovery_dispatch
        execute = dispatch.execute_multi_training_retry_delivery if kind == "training" else dispatch.execute_multi_delivery_retry
        for name, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                             ("export", helpers._export), ("publication", helpers._publish)):
            monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
        if kind == "training":
            monkeypatch.setattr(dispatch, "_training_worker", helpers._resume)
    source_files = _files(source_root) if source_root else None
    _forbid_writes(monkeypatch)
    token = CancellationToken()
    name = ("reserve_multi_tpe_delivery" if stage == "preexport" else
            "seal_multi_delivery_preparation_success" if stage in {"preimport", "recovery-preexport"} else
            "settle_multi_publication_supervision" if stage == "postpublication" else
            "settle_multi_recovery_export_supervision" if kind == "recovery" else "settle_multi_export_supervision")
    original = getattr(dispatch, name)

    def stop(*args, **kwargs):
        if stage == "preexport" and not reserved:
            token.request("stop before delivery reservation")
            token.raise_if_requested("test_before_delivery_reservation")
        result = original(*args, **kwargs)
        if stage not in {"preimport", "recovery-preexport"} or kwargs["stage"] == (
            "verification" if stage == "preimport" else "preparation"
        ):
            token.request("stop at completed stage gap")
        return result

    monkeypatch.setattr(dispatch, name, stop)
    with pytest.raises(CancellationRequested) as raised:
        execute(repo, tmp_path, root.name, cancellation_token=token)
    assert not hasattr(raised.value, "tpe_settlement_error")
    before = repo.get_run(root.name)
    unexpected = root / {"preexport": "tpe-export-supervision-start.json", "prepublication": "tpe-publication-supervision-start.json",
        "postpublication": "tpe-completion", "preimport": "tpe-delivery-preparation-start.json",
        "recovery-preexport": "tpe-recovery-export-start.json"}[stage]
    assert not unexpected.exists()
    if stage == "postpublication":
        unexpected.mkdir()
    else:
        unexpected.write_text("{}")
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage)
    unexpected.rmdir() if stage == "postpublication" else unexpected.unlink()
    proof = gaps.inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage)
    assert proof["reserved_epochs"] == (3 if kind == "training" else 2)
    assert proof["charged_seconds"] > 0 and not proof["next_stage_started"] and not proof["recovery_authorized"]
    final, reused = gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage, reason=token.reason)
    assert not reused and final["status"] == "canceled"
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {k: v for k, v in before.items() if k.startswith("tpe_")}
    closed = gaps.inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage, closed=True)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert gaps.close_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage, reason=token.reason) == (final, True)
    with pytest.raises(ValueError):
        complete_multi_tpe_run(repo, tmp_path, root.name)
    with pytest.raises(ValueError):
        reserve_multi_tpe_delivery(repo, tmp_path, root.name)
    record = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=record, initial_run=child(record, "forbidden"))
    assert repo.get_run(root.name) == final and _files(root) == files
    if source_root:
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
    stop_receipt = (source_root or root) / "tpe-supervised-exit.json"
    stop_receipt.write_bytes(stop_receipt.read_bytes() + b" ")
    with pytest.raises(ValueError):
        gaps.inspect_multi_stage_cancellation(repo, tmp_path, root.name, stage=stage, closed=True)
    assert repo.get_run(root.name) == final
