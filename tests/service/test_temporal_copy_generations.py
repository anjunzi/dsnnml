"""Two actual partial-copy failures retain both owners before first training."""

import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_copy_guards import failed_copy  # noqa: F401
from tests.service.test_temporal_import_generations import run_unstarted_retry


def test_consecutive_copy_failures_keep_every_partial_and_use_only_verified_root(failed_copy):  # noqa: F811
    repository, first, order = failed_copy
    second = first.parent / "second-partial-copy"
    original, failures = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == second / "restored":
            assert not failures
            with Path(source).open("rb") as stream:
                prefix = stream.read(32)
            temporary.write_bytes(prefix)
            failures.append(temporary)
            raise OSError("synthetic second partial-copy failure")
        return original(source, destination, *args, **kwargs)

    before = {name: snapshot(first.parent / name) for name in (first.name, "pod-completed-before-network")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic second partial-copy failure"):
            run_unstarted_retry(failed_copy, second.name)
    assert len(failures) == 1 and failures[0].stat().st_size == 32
    assert repository.get_run(second.name)["status"] == "failed"
    assert repository.get_run(second.name)[authority.FIELD]["processes"] == {}
    assert not list((second / "checkpoints/in_progress").glob("*"))
    assert all(snapshot(first.parent / name) == files for name, files in before.items())
    guard = authority.prepare_recovery(repository, second.name, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        second.name, first.name, "pod-completed-before-network"]
    phase = guard["ordinary_recovery"]["temporal_import_failure"]
    assert phase["failure_snapshot"]["copy"]["size_bytes"] == 32
    assert phase["admitted_source"]["failure_snapshot"]["copy"]["size_bytes"] == 64
    assert phase["admitted_source"]["admitted_source"]["source_job_id"] == "pod-completed-before-network"
    _, delivered, _ = run_unstarted_retry((repository, second, order), "two-partial-copies-first-training")
    run = repository.get_run(delivered.name)
    assert run["status"] == "succeeded" and run["attempt"] == 4 and run["source_job_id"] == second.name
    assert run["s3_temporal_pretraining_claim"] == phase
