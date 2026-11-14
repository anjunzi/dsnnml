"""Linux owned evidence is stage-bound; JSON alone never grants recovery."""
import copy
import json
import sys

import pytest

from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder, inspect_tpe_stopped, _validate_stop
from tests.service.test_tpe_root_dispatch import _setup
from tests.service.test_tpe_supervision import _success

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux stage binding")


def _owned(tmp_path):
    repo, root = _setup(tmp_path)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest("%s:%s:%s" % (root.name, context.stage_id, context.node_id),
                                   context.envelope, context.runtime)
    owner = TPERegisteredRootStopRecorder(repo, request, order)
    return repo, root, order, request, owner


@pytest.mark.parametrize("fault", ["binding", "elapsed", "tree", "raw", "missing", "unbound"])
def test_tampered_or_unbound_stop_cannot_enter_settlement(tmp_path, fault):
    _, root, order, request, owner = _owned(tmp_path)
    dispatch._execute(request, _success, owner, 30, None)
    assert owner.recorded
    info = inspect_tpe_stopped(request, order)
    assert info["recovery_authorized"] is False
    value = json.loads((root / "tpe-supervised-exit.json").read_text())["stopped"]
    directory = root / ".linux-tpe-stages" / value["linux"]["binding_sha256"]
    if fault == "binding":
        value["linux"]["binding_sha256"] = "0" * 64
    elif fault == "elapsed":
        value["elapsed_seconds"] = 0
    elif fault == "tree":
        value["tree"]["active_processes"] = 1
    elif fault == "raw":
        data = json.loads((directory / "launch.json").read_text())
        data["deadline_ns"] += 1
        (directory / "launch.json").write_text(json.dumps(data))
    elif fault == "missing":
        (directory / "stopped.json").unlink()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        if fault == "unbound":
            _validate_stop(value)
        else:
            _validate_stop(value, binding=owner.binding, root=root)


def _lose_authority(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run(root.name)
    repository.upsert_run({**before, "status": "failed", "error": "owned test authority change"})
    return NodeExecutionResult()


def test_late_terminal_authority_refuses_receipt_without_removing_raw_proof(tmp_path):
    repo, root, _, request, owner = _owned(tmp_path)
    from dsnnml.service.node_worker import NodeWorkerError
    with pytest.raises(NodeWorkerError, match="guardian failed"):
        dispatch._execute(request, _lose_authority, owner, 30, None)
    assert repo.get_run(root.name)["status"] == "failed"
    assert not owner.recorded and not (root / "tpe-supervised-exit.json").exists()
    assert list((root / ".linux-tpe-stages").glob("*/stopped.json"))


def test_changed_ancestor_refuses_record_transaction(tmp_path):
    # The same transactional capture used by delivery verifies every ancestor;
    # an invalid root authority must fail before any node is released.
    repo, root, _, request, owner = _owned(tmp_path)
    before = copy.deepcopy(repo.get_run(root.name))
    repo.upsert_run({**before, "attempt": 2, "source_job_id": "missing"})
    with pytest.raises(ValueError):
        dispatch._execute(request, _success, owner, 30, None)
    assert not owner.armed and not owner.recorded
    assert not list((root / ".linux-tpe-stages").glob("*/binding.json"))


@pytest.mark.parametrize("field", ["boot_id", "pid_namespace"])
def test_proof_from_different_boot_or_namespace_is_refused(tmp_path, monkeypatch, field):
    from dsnnml.service import pod_process_identity as identity
    _, root, order, request, owner = _owned(tmp_path)
    dispatch._execute(request, _success, owner, 30, None)
    scope = identity._local_scope()
    changed = {**scope, field: "00000000-0000-0000-0000-000000000000" if field == "boot_id"
               else scope[field] + 1}
    monkeypatch.setattr(identity, "_local_scope", lambda: changed)
    with pytest.raises(ValueError, match="scope"):
        inspect_tpe_stopped(request, order)
