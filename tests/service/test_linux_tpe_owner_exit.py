"""An abandoned owner is not silently reconstructed from loose stage files."""
import json
import multiprocessing
from pathlib import Path
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owner exit")


def _wait(context):
    (context.runtime.local_workspace() / "worker-ready").write_text("ready", encoding="utf-8")
    while True:
        time.sleep(.02)


def _owner(directory):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from tests.service.test_tpe_root_dispatch import _setup
    root = Path(directory)
    repo, run = _setup(root)
    dispatch._search_worker = _wait
    execute_tpe_lifecycle(repo, root, run.name)


def _await(predicate, limit=20):
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("owned test did not reach expected observation")
        time.sleep(.03)


def test_owner_exit_retains_raw_stop_but_refuses_unproven_lifecycle_closure(tmp_path):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_failure_completion import close_root_training_interruption
    from tests.service.test_cnn_progress_inspection import _files
    owner = multiprocessing.get_context("spawn").Process(target=_owner, args=(str(tmp_path),))
    owner.start()
    try:
        root = tmp_path / "run"
        _await(lambda: (root / "worker-ready").exists())
        owner.kill()
        owner.join(5)
        _await(lambda: bool(list((root / ".linux-tpe-stages").glob("*/stopped.json"))))
        stops = list((root / ".linux-tpe-stages").glob("*/stopped.json"))
        assert len(stops) == 1
        stopped = json.loads(stops[0].read_text())
        assert stopped["reason"] == "owner_lost"
        assert stopped["tree"]["active_processes"] == 0
        assert stopped["recovery_authorized"] is False
        assert not (root / "tpe-supervised-exit.json").exists()
        repo = ProductionOrderRepository(tmp_path)
        before, files = repo.get_run(root.name), _files(root)
        assert before["status"] == "running"
        with pytest.raises((ValueError, OSError)):
            close_root_training_interruption(repo, tmp_path, root.name, error="owner lost")
        assert repo.get_run(root.name) == before and _files(root) == files
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()
