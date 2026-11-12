"""Read-only recovery planning, with synthetic checkpoints and one real failure."""

import hashlib
import json
import shutil

import numpy as np
import pytest
import torch

from dsnnml.service import anomaly_search_execution as execution
from dsnnml.service.anomaly_search_evidence import search_identity, trial_fingerprint
from dsnnml.service.anomaly_search_plan import anomaly_parameter_count, plan_anomaly_search
from dsnnml.service.anomaly_search_recovery_plan import read_recovery_plan
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


def prepared(tmp_path):
    source = context(tmp_path)
    candidates = plan_anomaly_search(source)
    sha = hashlib.sha256(source.inputs["training_data"].local_path().read_bytes()).hexdigest()
    identity = search_identity(source, sha, candidates)
    root = tmp_path / "evidence"
    store = RunCheckpointStore(root / "trial-001/checkpoints/in_progress", component=source.component,
        node_id=source.node_id, execution_fingerprint=trial_fingerprint(source.execution_fingerprint, sha, 1, candidates[0]))
    store.save({"synthetic": torch.ones(1)}, completed_epoch=1)
    shutil.copyfile(source.inputs["training_data"].local_path(), root / "dataset.npz")
    state = dict(schema_version="1.1", run_id=source.runtime.run_id, node_id=source.node_id, phase="failed",
        trials=[dict(trial=1, parameters=candidates[0], completed_epoch=1, validation_standardized_mse=.5,
            validation_samples=3, trainable_parameter_count=anomaly_parameter_count(candidates[0]),
            checkpoint=checkpoint_snapshot(root, 1, source.component, source.node_id, 1))],
        reserved_epochs=2, selected_trial=None, resume_supported=False, timeout_seconds=30,
        elapsed_seconds=1., dataset_sha256=sha, search_identity=identity, active_trial=2,
        interrupted_phase="training_candidate", error_type="RuntimeError")
    return root / "progress.json", source, identity, state


def write_and_read(path, source, identity, state, **options):
    path.write_text(json.dumps(state), encoding="utf-8")
    return read_recovery_plan(path, identity, source_run_id=source.runtime.run_id,
                              **dict(dict(source_status="failed", charged_elapsed_seconds=2.), **options))


def test_completed_active_and_pending_are_not_blindly_reused(tmp_path):
    path, source, identity, state = prepared(tmp_path)
    result = write_and_read(path, source, identity, state)
    assert result["actions"] == [{"trial": 1, "action": "verify_completed"}, {"trial": 2, "action": "inspect_active"}]
    assert 0 < result["remaining_seconds"] <= 28 and result["prior_reserved_epochs"] == 2
    assert result["remaining_seconds"] + result["verification_seconds"] == pytest.approx(28)
    assert result["dataset_revalidated"] is True and result["validation_samples"] == 3
    state.update(active_trial=1, reserved_epochs=1, interrupted_phase="candidate_completed")
    assert write_and_read(path, source, identity, state)["actions"][1]["action"] == "start"


@pytest.mark.parametrize("key,value", [("reserved_epochs", 1), ("active_trial", True),
    ("selected_trial", 1), ("interrupted_phase", "publishing"), ("phase", "running"),
    ("phase", "canceled"), ("run_id", "other"), ("elapsed_seconds", float("nan")),
    ("timeout_seconds", 3600), ("resume_supported", True)])
def test_inconsistent_source_rejected(tmp_path, key, value):
    path, source, identity, state = prepared(tmp_path)
    state[key] = value
    with pytest.raises(ValueError):
        write_and_read(path, source, identity, state)


@pytest.mark.parametrize("charged", [.5, True, -1, float("inf"), 10 ** 1000])
def test_budget_cannot_be_reset_or_invalid(tmp_path, charged):
    args = prepared(tmp_path)
    with pytest.raises(ValueError):
        write_and_read(*args, charged_elapsed_seconds=charged)


def test_exhausted_budget_and_nonfailed_source_rejected(tmp_path):
    args = prepared(tmp_path)
    with pytest.raises(TimeoutError):
        write_and_read(*args, charged_elapsed_seconds=30.)
    with pytest.raises(ValueError, match="failed source"):
        write_and_read(*args, source_status="canceled")


def test_duplicate_json_fields_rejected(tmp_path):
    path, source, identity, state = prepared(tmp_path)
    path.write_text('{"phase":"failed",' + json.dumps(state)[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_recovery_plan(path, identity, source_run_id=source.runtime.run_id,
                           source_status="failed", charged_elapsed_seconds=2.)


def test_actual_one_epoch_publish_failure_can_be_planned_without_training_retry(tmp_path, monkeypatch):
    source = context(tmp_path)
    source.payload["parameters"]["hpo"].update(max_trials=1, search_space={"d_model": [8]})
    def failed_publish(*args, **kwargs):
        raise OSError("simulated publication failure before any root file is moved")
    monkeypatch.setattr(execution, "_publish", failed_publish)
    with pytest.raises(OSError):
        execution.execute_anomaly_search(source)
    path = source.runtime.local_workspace() / "anomaly-search/progress.json"
    before = path.read_bytes()
    state = json.loads(before)
    sha = hashlib.sha256(source.inputs["training_data"].local_path().read_bytes()).hexdigest()
    identity = search_identity(source, sha, plan_anomaly_search(source))
    plan = read_recovery_plan(path, identity, source_run_id=source.runtime.run_id,
        source_status="failed", charged_elapsed_seconds=state["elapsed_seconds"] + .1)
    assert state["interrupted_phase"] == "publishing"
    assert plan["actions"] == [{"trial": 1, "action": "verify_completed"}]
    assert path.read_bytes() == before and not (source.runtime.local_workspace() / "card.json").exists()


@pytest.mark.parametrize("change", ["missing", "bytes", "sample_count"])
def test_pinned_dataset_and_record_must_agree(tmp_path, change):
    path, source, identity, state = prepared(tmp_path)
    data = path.parent / "dataset.npz"
    if change == "missing":
        data.unlink()
    elif change == "bytes":
        with data.open("ab") as stream:
            stream.write(b"changed")
    else:
        state["trials"][0]["validation_samples"] = 2
    with pytest.raises((ValueError, FileNotFoundError)):
        write_and_read(path, source, identity, state)


@pytest.mark.parametrize("change", ["missing_validation", "nan", "window", "sensors"])
def test_matching_digest_does_not_replace_dataset_contract(tmp_path, change):
    path, source, identity, state = prepared(tmp_path)
    data = path.parent / "dataset.npz"
    with np.load(data, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    if change == "missing_validation":
        del values["validation_windows"]
    elif change == "nan":
        values["validation_windows"][0, 0, 0] = np.nan
    else:
        for name in values:
            if name.endswith("windows"):
                values[name] = values[name][:, :2, :] if change == "window" else values[name][:, :, :1]
    np.savez(data, **values)
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    identity = search_identity(source, sha, plan_anomaly_search(source))
    state.update(trials=[], active_trial=0, reserved_epochs=0, interrupted_phase="preparing",
                 dataset_sha256=sha, search_identity=identity)
    with pytest.raises(ValueError):
        write_and_read(path, source, identity, state)


def test_change_during_mapping_rejected(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_search_recovery_plan as recovery
    path, source, identity, state = prepared(tmp_path)
    original = recovery._check_model_binding
    def change_after_read(*args):
        original(*args)
        with (path.parent / "dataset.npz").open("ab") as stream:
            stream.write(b"changed after validation")
    monkeypatch.setattr(recovery, "_check_model_binding", change_after_read)
    with pytest.raises(ValueError, match="changed during"):
        write_and_read(path, source, identity, state)
