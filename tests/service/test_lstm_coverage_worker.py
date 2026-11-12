import copy
import hashlib
import io
import subprocess

import pytest
import torch

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.blackbox_execution import (
    blackbox_constraints,
    blackbox_preprocessing,
    build_graph_native_blackbox_config,
)
from dsnnml.service.lstm_coverage_worker import inspect_isolated
from dsnnml.service.lstm_snapshot import save_lstm_snapshot, window_dataset_fingerprint
from dsnnml.training.builder import build_model, build_parquet_config
from dsnnml.training.parquet_data import make_parquet_loaders
from tests.service.test_lstm_snapshot_api import _request


def fixture(tmp_path):
    # Real snapshot/Parquet formats with initialized weights; no fit or Run.
    order = _request(tmp_path)
    data = (tmp_path / "windows.parquet").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    order["data_bindings"]["network.training_data"]["checksum"] = "sha256:" + digest
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    cfg = build_graph_native_blackbox_config(profile, ArtifactBindingSet.from_raw(graph, order["data_bindings"]),
                                             job_id="fixture", job_dir=tmp_path)
    config = build_parquet_config(cfg)
    preprocessing = blackbox_preprocessing(cfg, config, blackbox_constraints(cfg, config.input_variables, config.output_variables))
    model = build_model(cfg)
    path = tmp_path / "snapshot.pt"
    save_lstm_snapshot(path, model, preprocessing, window_dataset_fingerprint(make_parquet_loaders(config)))
    snapshot = path.read_bytes()
    body = dict(order=order, snapshot_sha256=hashlib.sha256(snapshot).hexdigest(), dataset_sha256=digest,
                columns=[0], split="train", parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
    return snapshot, data, body


def test_real_child_verifies_window_fingerprint_without_training(tmp_path):
    from dsnnml.service.lstm_coverage_worker import verify_report
    from dsnnml.service.sensitivity_source import _digest

    snapshot, data, body = fixture(tmp_path)
    original = copy.deepcopy(body)
    report = inspect_isolated(snapshot, data, body)
    assert body == original
    assert report["window_fingerprint"] == torch.load(io.BytesIO(snapshot), weights_only=True)["dataset_fingerprint"]
    assert report["result"]["selection"]["window_count"] == report["split_window_counts"][0]
    assert report["input_variables"] == ["speed"]
    assert not report["run_authority_verified"] and not report["result"]["training_performed"]
    assert report["result"]["selection"]["sample_unit"] == "unique_physical_row_in_windows"
    changed = copy.deepcopy(report)
    changed["result"]["coverage"]["report"]["boundary_coverage"] = 2
    changed["report_sha256"] = _digest({k: v for k, v in changed.items() if k != "report_sha256"})
    with pytest.raises(ValueError, match="metric"):
        verify_report(body, changed)
    changed = copy.deepcopy(body)
    changed["split"] = "test"
    with pytest.raises(ValueError, match="identity"):
        verify_report(changed, report)


@pytest.mark.parametrize("change", ["fingerprint", "preprocessing", "weights"])
def test_snapshot_mismatch_rejected_in_child(tmp_path, change):
    snapshot, data, body = fixture(tmp_path)
    payload = torch.load(io.BytesIO(snapshot), weights_only=True)
    if change == "fingerprint":
        payload["dataset_fingerprint"]["sha256"] = "0" * 64
    elif change == "preprocessing":
        payload["preprocessing"]["stride"] += 1
    else:
        name = next(iter(payload["state_dict"]))
        payload["state_dict"][name] = torch.full_like(payload["state_dict"][name], float("nan"))
    stream = io.BytesIO()
    torch.save(payload, stream)
    snapshot = stream.getvalue()
    body["snapshot_sha256"] = hashlib.sha256(snapshot).hexdigest()
    with pytest.raises(ValueError, match="numerical"):
        inspect_isolated(snapshot, data, body)


def test_bad_digest_never_spawns_and_timeout_releases_slot(tmp_path, monkeypatch):
    from dsnnml.service import lstm_coverage_worker as worker

    snapshot, data, body = fixture(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        inspect_isolated(snapshot + b"x", data, body)
    monkeypatch.setattr(worker, "TIMEOUT_SECONDS", 0)
    children = []
    original = worker.subprocess.Popen
    def recording(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(worker.subprocess, "Popen", recording)
    with pytest.raises(subprocess.TimeoutExpired):
        inspect_isolated(snapshot, data, body)
    assert children and all(child.poll() is not None for child in children)
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


@pytest.mark.parametrize("phase", ["before", "running", "completed"])
def test_cancel_reaps_child_and_releases_slot(tmp_path, monkeypatch, phase):
    from pathlib import Path

    from dsnnml.service import lstm_coverage_worker as worker

    snapshot, data, body = fixture(tmp_path)
    children, roots = [], []
    original = worker.subprocess.Popen

    class Canceled(Exception):
        pass

    def recording(*args, **kwargs):
        roots.append(Path(args[0][-1]))
        child = original(*args, **kwargs)
        children.append(child)
        return child

    def check():
        if (phase == "before" or phase == "running" and children
                or phase == "completed" and children and children[0].poll() is not None):
            raise Canceled("test cancellation")

    monkeypatch.setattr(worker.subprocess, "Popen", recording)
    with pytest.raises(Canceled):
        inspect_isolated(snapshot, data, body, check_cancelled=check)
    assert bool(children) == (phase != "before")
    assert all(child.poll() is not None for child in children)
    assert all(not root.exists() for root in roots)
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
