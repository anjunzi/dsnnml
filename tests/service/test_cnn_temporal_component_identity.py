"""Valid-looking saved definitions cannot replace a failed Run's frozen identity."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_recovery import saved_parameters
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


@pytest.mark.parametrize("change", ["identity", "version", "structure", "runtime"])
def test_changed_definition_rejected_even_when_file_digest_is_consistent(trained_source, request_body, monkeypatch, change):
    saved_parameters(request_body)
    replace = os.replace

    def stop_after_manifest(src, dst):
        result = replace(src, dst)
        if Path(dst).parent.name == "cnn_temporal_training" and Path(dst).name.endswith("-resume.json"):
            raise OSError("test stopped after actual progress manifest")
        return result

    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", stop_after_manifest)
            response = client.post("/production-orders", json=request_body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert _wait(client, source)["status"] == "failed"
        root = trained_source.parent / source
        before = files(root)
        if change == "runtime":
            target_path = root / "cnn_temporal_runtime.json"
            snapshot = json.loads(target_path.read_text(encoding="utf-8"))
            parameters = snapshot["recipe_snapshot"]["nodes"][1]["parameters"]
            manifest_path = None
        else:
            manifest_path = next((root / "cnn_temporal_training").glob("*-resume.json"))
            manifest_raw = manifest_path.read_bytes()
            manifest = json.loads(manifest_raw)
            target_path = manifest_path.parent / manifest["checkpoint_file"]
            snapshot = torch.load(target_path, map_location="cpu", weights_only=True)
            parameters = snapshot["training"]["context"]["budget"]
        original = target_path.read_bytes()
        definition = parameters["component_definition"]
        definition.pop("definition_sha256")
        if change == "identity":
            definition["component_id"] = "custom:another-lstm"
        elif change == "structure":
            definition["architecture"]["dropout"] = .3  # Same tensor sizes; different training semantics.
        else:
            definition["component_version"] = "another-version"
        parameters["component_definition"] = validate_lstm_definition(definition, require_digest=False)
        try:
            if manifest_path is None:
                target_path.write_text(json.dumps(snapshot), encoding="utf-8")
            else:
                torch.save(snapshot, target_path)
                # Exercise semantic identity, not only the first byte-digest check.
                changed = target_path.read_bytes()
                manifest.update(size_bytes=len(changed), sha256=hashlib.sha256(changed).hexdigest())
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            mutated = files(root)
            with monkeypatch.context() as patch:
                def forbidden_update(*args, **kwargs):
                    pytest.fail("mismatched component definition reached optimizer update")
                patch.setattr(torch.optim.Adam, "step", forbidden_update)
                response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "reject-definition-change"})
                assert response.status_code == 202, response.text
                child = response.json()["job_id"]
                result = _wait(client, child)
                assert result["status"] == "failed", result
            expected = "immutable runtime contract" if change == "runtime" else "identity/configuration mismatch"
            assert expected in result["error"], result
            assert client.get("/jobs/" + child + "/model").status_code == 409
            assert not [e for e in client.get("/jobs/" + child + "/events").json() if e["event"] == "epoch"]
            assert files(root) == mutated
        finally:
            target_path.write_bytes(original)
            if manifest_path is not None:
                manifest_path.write_bytes(manifest_raw)
        assert files(root) == before
