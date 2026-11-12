"""Preset parent evidence from real CPU runs, at most two four-step episodes."""

import hashlib
import json

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.sac_execution import execute_sac
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.service.sac_parent_numerical import inspect_sac_parent_numerical
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_preset_retraining import preset
from tests.service.test_sac_simulation import environment, wait


@pytest.mark.parametrize("initialization", ["runtime_policy", "fresh"])
@pytest.mark.parametrize("batch_size", [2, 6])
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_preset_parent_evidence_and_tamper_rejection(tmp_path, initialization, batch_size, family):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        builder = preset if family == "preset" else custom_request
        body = builder(environment(tmp_path / "environment.npz"))
        body["initialization_policy"] = initialization
        body["requested_delivery_format"] = "onnx"
        body["recipe_snapshot"]["nodes"][0]["parameters"]["batch_size"] = batch_size
        semantics = declaration()
        semantics["state_variables"] = semantics["state_variables"][:1]
        body["data_bindings"]["agent.environment"]["metadata"]["control_semantics"] = semantics
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        done = wait(client, job)
        assert done["status"] == "succeeded"
        if batch_size == 6:
            assert [row["episode"] for row in done["summary"]["history"]] == [2]
            assert done["summary"]["best_episode"] == 2
        manager = app.state.manager
        root = manager._job_dir(job)
        order = manager.require_order_snapshot(job)
        before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        observation = inspect_sac_parent_files(manager._orders, manager.jobs_dir, job)
        rng = torch.get_rng_state().clone()
        result = inspect_sac_parent_numerical(root, order, observation)
        assert result["numerical_status"] == "verified"
        assert result["submission_status"] == "not_available"
        assert torch.equal(rng, torch.get_rng_state())
        assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        # Re-sign the test-owned file manifest to isolate numerical validation
        # from byte-integrity checks. This does not grant candidate admission.
        weights_path = root / "sac/selected_weights.pt"
        weights = torch.load(weights_path, weights_only=True)
        weights["context"]["parameters"]["hidden"] = 5
        torch.save(weights, weights_path)
        with pytest.raises(CandidateParentError):
            inspect_sac_parent_files(manager._orders, manager.jobs_dir, job)
        for path in (root / "stages").glob("*.json"):
            stage = json.loads(path.read_text(encoding="utf-8"))
            if "selected_weights" in stage.get("artifact_integrity", {}):
                stage["artifact_integrity"]["selected_weights"].update(
                    sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                    size_bytes=weights_path.stat().st_size)
                path.write_text(json.dumps(stage), encoding="utf-8")
        changed = inspect_sac_parent_files(manager._orders, manager.jobs_dir, job)
        with pytest.raises(ValueError):
            inspect_sac_parent_numerical(root, order, changed)
        assert len(client.get("/jobs").json()["jobs"]) == 1
