"""Real CPU numerics/owned stops with injected conservative elapsed upper bound.

These are deterministic exhaustion fault tests, not actual 120-second timing
measurements. Inject before the owner writes its first immutable stop receipt.
"""

import os

import pytest

from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_multi_tpe_run
from dsnnml.service.tpe_multi_lifecycle import execute_multi_tpe_lifecycle
from dsnnml.service.tpe_stage_cancellation import (
    close_multi_stage_exhaustion,
    inspect_multi_stage_cancellation,
    inspect_multi_stage_exhaustion,
)
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service import test_tpe_multi_training_dispatch_cpu as training_helpers
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_root_dispatch import setup

CASES = [("root", "preexport"), ("training", "preimport"), ("training", "pretraining"),
         ("training", "preexport"), ("recovery", "preimport"), ("recovery", "recovery-preexport")]
CASES += [(kind, stage) for kind in ("root", "training", "recovery") for stage in ("prepublication", "postpublication")]


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("kind,stage", CASES)
def test_actual_vector_stage_exhaustion_closes_without_next_worker_or_refund(tmp_path, monkeypatch, kind, stage):
    source_root = source = source_files = None
    if kind == "root":
        repo, root = setup(tmp_path)
        dispatch = root_dispatch
    else:
        helpers = training_helpers if kind == "training" else recovery_helpers
        repo, source_root, root, source = helpers.source_and_retry(tmp_path, monkeypatch)
        source_files = _files(source_root)
        dispatch = training_dispatch if kind == "training" else recovery_dispatch
        for name, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                             ("export", helpers._export), ("publication", helpers._publish)):
            monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
        if kind == "training":
            monkeypatch.setattr(dispatch, "_training_worker", helpers._resume)
    worker_name = {"preimport": "verification", "pretraining": "preparation", "recovery-preexport": "preparation",
                   "preexport": "search" if kind == "root" else "training",
                   "prepublication": "export", "postpublication": "publication"}[stage]
    target_worker = getattr(dispatch, "_" + worker_name + "_worker")
    execute = dispatch._execute
    observed = []

    def exhaust(request, worker, owner, seconds, token):
        if worker is target_worker:
            original = owner.record

            def record(stopped):
                assert stopped["tree"]["exitcode"] == 0 and not stopped["timed_out"]
                observed.append(stopped["elapsed_seconds"])
                # Simulate cleanup overhead after successful worker completion;
                # preserve the genuine owned tree observation and exit status.
                return original({**stopped, "elapsed_seconds": stopped["elapsed_seconds"] + 120.})

            owner.record = record
        return execute(request, worker, owner, seconds, token)

    monkeypatch.setattr(dispatch, "_execute", exhaust)
    _forbid_writes(monkeypatch)
    final = execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert len(observed) == 1 and observed[0] > 0
    assert final == repo.get_run(root.name) and final["status"] == "failed"
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = inspect_multi_stage_exhaustion(reader, tmp_path, root.name, stage=stage, closed=True)
    assert proof["budget_exhausted"] and proof["remaining_seconds"] == 0. and proof["charged_seconds"] >= 120.
    assert proof["reserved_epochs"] == (3 if kind == "training" else 2)
    assert not proof["next_stage_started"] and not proof["recovery_authorized"]
    files = _files(root)
    assert close_multi_stage_exhaustion(repo, tmp_path, root.name, stage=stage, reason=final["error"]) == (final, True)
    with pytest.raises(ValueError):
        inspect_multi_stage_cancellation(reader, tmp_path, root.name, stage=stage, closed=True)
    with pytest.raises(ValueError):
        complete_multi_tpe_run(repo, tmp_path, root.name)
    with pytest.raises(ValueError):
        execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert _files(root) == files and repo.get_run(root.name) == final
    if source_root:
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
    if stage == "preexport":
        assert "tpe_delivery_reservation" not in final
    # A changed old receipt cannot remain valid merely because its budget is zero.
    path = (source_root or root) / "tpe-supervised-exit.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        inspect_multi_stage_exhaustion(reader, tmp_path, root.name, stage=stage, closed=True)
