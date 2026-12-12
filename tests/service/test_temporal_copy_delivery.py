"""Copy-failure ancestors survive training and repeated delivery without retraining."""

import json
import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_copy_guards import failed_copy  # noqa: F401
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_ready_trained_ancestry import deliver_trained_ready


def test_two_copy_and_two_delivery_failures_keep_all_sources_without_retraining(failed_copy):  # noqa: F811
    repository, first, order = failed_copy
    jobs = first.parent
    second = jobs / "copy-two-failed"
    before = {name: snapshot(jobs / name) for name in (first.name, "pod-completed-before-network")}
    original_copy, copy_failures = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == second / "restored":
            assert not copy_failures
            with Path(source).open("rb") as stream:
                prefix = stream.read(32)
            temporary.write_bytes(prefix)
            copy_failures.append(temporary)
            raise OSError("synthetic mixed-chain partial-copy failure")
        return original_copy(source, destination, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic mixed-chain partial-copy failure"):
            run_unstarted_retry(failed_copy, second.name)
    assert len(copy_failures) == 1 and copy_failures[0].stat().st_size == 32
    assert all(snapshot(jobs / name) == files for name, files in before.items())
    trained = jobs / "copy-trained-failed"
    original_write, card_failures = Path.write_text, []

    def written(path, body, *args, **kwargs):
        if path == trained / "card.json":
            card_failures.append(path)
            raise OSError("synthetic card failure after partial-copy recovery")
        return original_write(path, body, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(OSError, match="synthetic card failure after partial-copy recovery"):
            run_unstarted_retry((repository, second, order), trained.name)
    assert card_failures == [trained / "card.json"] and (trained / "onnx/blackbox_step.onnx").is_file()
    assert repository.get_run(trained.name)["status"] == "failed"
    guard = authority.prepare_recovery(repository, trained.name, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        trained.name, second.name, first.name, "pod-completed-before-network"]
    assert [item["completed_epoch"] for item in guard["ordinary_recovery"]["temporal_training"]] == [2]
    phase = guard["ordinary_recovery"]["temporal_pretraining_ancestor"]
    assert phase["failure_snapshot"]["copy"]["size_bytes"] == 32
    assert phase["admitted_source"]["failure_snapshot"]["copy"]["size_bytes"] == 64
    failed = deliver_trained_ready((order, jobs, repository, trained.name), "copy-delivery-failed", fail_card=True)
    fifth = failed[-1]
    guard = authority.prepare_recovery(repository, fifth, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        fifth, trained.name, second.name, first.name, "pod-completed-before-network"]
    assert [item["completed_epoch"] for item in guard["ordinary_recovery"]["temporal_training"]] == [2, 2]
    _, _, _, final = deliver_trained_ready(failed, "copy-delivery-final")
    states = [torch.load(next((jobs / name / "checkpoints/in_progress").glob("*.pt")),
                         map_location="cpu", weights_only=True)["ordinary_state"]
              for name in (trained.name, fifth, final)]
    for state in states[1:]:
        assert set(state) == set(states[0])
        for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
            torch.testing.assert_close(state[key], states[0][key], rtol=0, atol=0)
        for key in ("schema", "context", "completed_epoch", "history", "best_epoch", "cuda_rng_state"):
            assert state[key] == states[0][key]
    assert states[0]["completed_epoch"] == 2
    card = json.loads((jobs / final / "card.json").read_text("utf-8"))
    assert card["training"]["resumed_from_epoch"] == 2 and card["training"]["resume_source_job_id"] == fifth
    assert "pretraining_source_job_id" not in card["training"]
    assert repository.get_run(final)["attempt"] == 6 and repository.get_run(final)["status"] == "succeeded"
    assert all(snapshot(jobs / name) == files for name, files in before.items())
