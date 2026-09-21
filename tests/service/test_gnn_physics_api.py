"""A readable parent file is not evidence of compatible physical training."""

import hashlib
import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_gnn_candidate_api import body, hashes, parent_job
from tests.service.test_gnn_snapshot_api import inline_runner


@pytest.mark.parametrize("problem", ["missing", "changed_operator"])
def test_readonly_preflight_rejects_parent_without_valid_physics_evidence(tmp_path, problem):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path, pinn=True)
        native = jobs / parent / "gnn/gnn_field.pt"
        payload = torch.load(native, map_location="cpu", weights_only=True)
        if problem == "missing":
            payload.pop("physics_contract")
        else:
            payload["physics_contract"]["operators"]["adjacency_sha256"] = "0" * 64
        torch.save(payload, native)
        # Re-sign the local test artifact so the semantic check, not byte hash,
        # is what refuses the unsupported parent. This is not a migration path.
        for path in (jobs / parent / "stages").glob("*.json"):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("component") == "GNNTopologyModel":
                record = manifest["artifact_integrity"]["native_snapshot"]
                record.update(sha256=hashlib.sha256(native.read_bytes()).hexdigest(), size_bytes=native.stat().st_size)
                path.write_text(json.dumps(manifest), encoding="utf-8")
        request = body(tmp_path)
        before = hashes(jobs)
        prerequisite = client.get(f"/jobs/{parent}/candidate-parent-validation").json()
        assert prerequisite["eligible"]  # This endpoint intentionally does not unpickle weights.
        assert "frozen_parent_physics_contract" in prerequisite["pending_checks"]
        response = client.post(f"/jobs/{parent}/candidates/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert not report["eligible"] and report["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID", report
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert hashes(jobs) == before
