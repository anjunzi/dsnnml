"""Final files cannot authorize success after actual precommit hard exit."""

import json
import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization import (
    ROOT_COMPLETION_FIELD,
    ROOT_FINALIZATION_FIELD,
    load_completed_root_run,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root


def _exit_after(context, name):
    import torch

    from dsnnml.service import tpe_seed_root_finalization as finalization
    from dsnnml.service.order_repository import ProductionOrderRepository

    def forbidden(*args, **kwargs):
        raise AssertionError("finalization trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    publish = finalization._publish

    def crash(path, value):
        publish(path, value)
        if path.name == name:
            os._exit(85)
    finalization._publish = crash
    root = context.runtime.local_workspace().absolute()
    finalization.finalize_verified_root_run(ProductionOrderRepository(root.parent), root.parent, root.name,
                                           cancellation_token=context.cancellation_token)
    raise AssertionError("hard exit hook did not run")


def _card(context):
    return _exit_after(context, "card.json")


def _entry(context):
    return _exit_after(context, "entry.json")


def _run(context):
    return _exit_after(context, "run.json")


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows finalization hard exit")
@pytest.mark.parametrize("point", ["card", "entry", "run"])
def test_partial_finalization_files_never_promote_run(tmp_path, monkeypatch, point):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    _forbid_writes(monkeypatch)
    root = tmp_path / "run"
    before = repository.get_run_with_order("run")
    files = _files(root)
    context = prepare_seeded_tpe_order(before["order"], root, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", {"card": _card, "entry": _entry, "run": _run}[point]))
    observed = []
    with pytest.raises(NodeExecutionError) as failure:
        NodeProcessExecutor(timeout_seconds=300, require_parent_death_containment=True).execute(
            registry, request, on_process_stopped=observed.append)
    assert "exitcode=85" in str(failure.value)
    assert len(observed) == 1 and observed[0]["tree"]["exitcode"] == 85 and not observed[0]["timed_out"]
    current = repository.get_run("run")
    assert current["status"] == "running" and ROOT_COMPLETION_FIELD not in current
    claim = current[ROOT_FINALIZATION_FIELD]
    assert claim["phase"] == "finalizing" and not claim["run_success_authorized"]
    assert current == {**before["run"], ROOT_FINALIZATION_FIELD: claim}
    directory = root / "seeded-tpe-root-completion"
    expected = {"card.json"} | ({"entry.json"} if point != "card" else set()) | ({"run.json"} if point == "run" else set())
    assert set(_files(directory)) == expected
    if point == "run":
        assert json.loads((directory / "run.json").read_bytes())["status"] == "succeeded"
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises(ValueError, match="consumed"):
        complete_seeded_root_run(repository, tmp_path, "run")
    with pytest.raises(ValueError, match="committed binding"):
        load_completed_root_run(ReadOnlyRunRepository(repository.db_path), tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
