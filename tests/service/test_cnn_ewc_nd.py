"""One-epoch custom ND EWC selected-convolution recovery, CPU only."""

import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from scripts.generate_cnn_nd_samples import arrays, parameters
from tests.service.test_cnn_api import _request, _wait
from tests.service.test_cnn_ewc_lifecycle import submit
from tests.service.test_cnn_resume_api import _inline_runner


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("statistics", ["freeze", "update_selected"])
def test_custom_nd_selected_block_ewc_resume(tmp_path, monkeypatch, dimension, statistics):
    old_path, new_path = tmp_path / "old.npz", tmp_path / "new.npz"
    values = arrays(dimension)
    np.savez_compressed(old_path, **values)
    values["train_grids"] += .5
    values["train_targets"] += .2
    np.savez_compressed(new_path, **values)
    params = parameters(dimension)
    params.update(epochs=1, checkpoint_interval_batches=1)
    request = _request(old_path)
    request["recipe_snapshot"]["nodes"][0]["parameters"] = params
    def ref(path):
        return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": "1",
            "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    request["data_bindings"]["cnn.training_data"] = ref(old_path)
    body = {"artifact": ref(new_path), "reason": "ND EWC controlled acceptance", "epochs": 1,
            "batch_size": 3, "device": "cpu", "assessment": {
                "retention_data": ref(old_path), "adaptation_data": ref(new_path)},
            "cnn_update_policy": {"mode": "selected_modules", "modules": ["blocks.0"],
                                  "batch_norm_statistics": statistics},
            "cnn_ewc": {"old_training_data": ref(old_path), "lambda_ewc": 2., "sample_count": 3, "batch_size": 2}}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = submit(client, "/production-orders", request)
        status = _wait(client, parent)
        assert status["status"] == "succeeded", status
        parent_bytes = client.get(f"/jobs/{parent}/model").content
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        plan = preview.json()["cnn_update_plan"]
        assert plan["selected_modules"] == ["blocks.0"]
        save = RunCheckpointStore.save
        calls = []
        def interrupt(store, payload, **kwargs):
            path = save(store, payload, **kwargs)
            if "ewc_state" in payload and not calls:
                calls.append(kwargs)
                raise OSError("injected ND EWC first-batch failure")
            return path
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            source = submit(client, f"/jobs/{parent}/candidates", body)
            status = _wait(client, source)
            assert status["status"] == "failed", status
        assert calls == [{"completed_epoch": 0, "completed_batches": 1}]
        directory = jobs / source / "checkpoints/in_progress"
        manifest = json.loads(next(directory.glob("*-resume.json")).read_text(encoding="utf-8"))
        saved = torch.load(directory / manifest["checkpoint_file"], map_location="cpu", weights_only=True)
        assert set(saved["ewc_state"]["anchor"]) == set(plan["trainable_parameter_names"])
        assert saved["ewc_evidence"]["batches_seen"] == 2
        snapshots = {path: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        target = submit(client, f"/jobs/{source}/retry", {"idempotency_key": "nd-ewc-retry"})
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 0
        assert status["summary"]["resumed_from_batch"] == 1
        control = submit(client, f"/jobs/{parent}/candidates", body)
        assert _wait(client, control)["status"] == "succeeded"
        actual = client.get(f"/jobs/{target}/card").json()
        expected = client.get(f"/jobs/{control}/card").json()
        assert actual["training"]["history"] == expected["training"]["history"]
        assert actual["extra"]["component_definition"] == params["component_definition"]
        assert client.get(f"/jobs/{target}/model").content == client.get(f"/jobs/{control}/model").content
        assert client.get(f"/jobs/{parent}/model").content == parent_bytes
        assert all(path.read_bytes() == raw for path, raw in snapshots.items())
        before = torch.load(jobs / parent / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)["state_dict"]
        after = torch.load(jobs / target / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)["state_dict"]
        frozen = plan["frozen_parameter_names"] + plan["frozen_buffer_names"]
        assert all(torch.equal(before[name], after[name]) for name in frozen)
        assert any(not torch.equal(before[name], after[name]) for name in plan["trainable_parameter_names"])
        if statistics == "update_selected":
            assert any(not torch.equal(before[name], after[name]) for name in plan["updated_buffer_names"])
