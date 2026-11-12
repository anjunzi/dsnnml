"""Approved read-only HTTP seam; tiny real sources, never fabricated success."""

import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.semantic_process_boundary import after_exit, worker_command
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture
def validation(tmp_path):
    return body(tmp_path)


def test_successful_run_semantics_are_scoped_and_do_not_change_files_or_public_state(trained_source, validation, tmp_path, monkeypatch):
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        graph = recipe(trained_source.name, preview.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={
            "name": "semantic inspection fixture", "device": "cpu", "recipe_snapshot": graph,
            "requested_delivery_format": "onnx", "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        })
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        root = trained_source.parent / job
        data_path = ArtifactRef.from_value(validation["artifact"]).local_path(verify_checksum=False)
        def observed_files():
            return files(root), files(trained_source), files(tmp_path), files(data_path.parent)
        before = observed_files()
        paths = ["/jobs", "/production-orders", f"/jobs/{job}/events", f"/jobs/{job}/card"]
        public = {path: client.get(path).json() for path in paths}
        original = client.post(f"/jobs/{job}/cnn-temporal-artifacts/validate").json()
        assert original["status"] == "files_verified", original
        policy = client.get("/capabilities/cnn-temporal").json()["retention_policy"]
        assert policy["semantic_validation_endpoint"] == "POST /jobs/{job_id}/cnn-temporal-semantics/validate"
        assert policy["semantic_validation_scope"] == "feature_source_model_and_optimizer"

        response = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["status"] == "semantics_verified", result
        assert result["check_scope"] == "feature_source_model_and_optimizer"
        assert result["feature_shape"][0] == 18
        assert set(result["checks"]) == {"registered_files", "dataset_binding", "source_identity", "feature_structure", "feature_descriptor", "model_and_optimizer_payload", "selected_model_binding"}
        assert not result["feature_values_recomputed"] and not result["training_performed"]
        assert not result["cleanup_allowed"] and not result["references_checked"]
        assert {"onnx_prediction_parity", "actual_recovery", "feature_values_recomputed", "reverse_references"} <= set(result["pending_checks"])
        assert "model_and_optimizer_payload" not in result["pending_checks"]
        assert str(root) not in response.text and str(tmp_path) not in response.text
        assert client.post(f"/jobs/{job}/cnn-temporal-artifacts/validate").json() == original
        assert {path: client.get(path).json() for path in paths} == public
        assert observed_files() == before

        # A process returning a syntactically valid but incomplete success must
        # not turn missing source evidence into a public green result.
        original_run = subprocess.run
        original_popen = subprocess.Popen
        def fault_child(args, kwargs, code):
            command, spec_path = worker_command(args)
            changed = [command[0], "-B", "-c", "import pathlib,sys; sys.stdin.buffer.read(64); " + code]
            if spec_path is None:
                args = changed
            else:
                spec = json.loads(spec_path.read_text())
                spec["command"] = changed
                spec_path.write_text(json.dumps(spec))
            return original_popen(args, **kwargs)
        for field, value in [("source_identity", None), ("model_identity", None), ("feature_shape", [-1, 2]),
                             ("source_identity", "0" * 64)]:
            def incomplete_report(args, **kwargs):
                command, _ = worker_command(args)
                if command is None:
                    return original_popen(args, **kwargs)
                report = copy.deepcopy(result)
                report[field] = value
                return fault_child(args, kwargs,
                    f"pathlib.Path({command[-1]!r}).write_bytes({json.dumps(report).encode()!r})")
            with monkeypatch.context() as fault:
                fault.setattr(subprocess, "Popen", incomplete_report)
                rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert rejected["status"] == "incomplete", (field, rejected)
                assert rejected["issues"][0]["code"] == "SEMANTICS_FAILED"
        assert observed_files() == before
        assert client.post("/jobs/missing-run/cnn-temporal-semantics/validate").status_code == 404
        unsupported = client.post(f"/jobs/{trained_source.name}/cnn-temporal-semantics/validate").json()
        assert unsupported["status"] == "not_checked"
        assert unsupported["issues"][0]["code"] == "UNSUPPORTED_RECIPE"

        # Real, owned byte corruption, not mocked algorithm readers. Refresh
        # only the feature file's declared hashes to distinguish semantic
        # rejection from the original file-only check.
        feature_path = root / "cnn_temporal_features.npz"
        feature_raw = feature_path.read_bytes()
        stage_raw = {p: p.read_bytes() for p in (root / "stages").glob("*.json")}
        for corruption in ("nan", "shape", "dtype", "descriptor", "member", "compression", "allocation_header"):
            with np.load(io.BytesIO(feature_raw), allow_pickle=False) as loaded:
                values = loaded["features"].copy()
                metadata = json.loads(loaded["metadata"].tobytes())
            if corruption == "nan":
                values.flat[0] = np.nan
            elif corruption == "shape":
                values = values[:-1]
            elif corruption == "dtype":
                values = values.astype(np.float64)
            elif corruption == "descriptor":
                metadata["descriptor"]["target_mean"][0] += 1
            metadata["features_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
            arrays = {"features": values, "metadata": np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)}
            if corruption == "member":
                arrays["extra"] = np.zeros(1, dtype=np.float32)
            buffer = io.BytesIO()
            (np.savez_compressed if corruption == "compression" else np.savez)(buffer, **arrays)
            damaged = buffer.getvalue()
            if corruption == "allocation_header":
                # A small real file advertises a huge allocation. Never create
                # that array in the fixture; the public checker must reject the
                # header before NumPy reads an array payload.
                header = io.BytesIO()
                np.lib.format.write_array_header_1_0(header, {
                    "descr": "<f4", "fortran_order": False, "shape": (2 ** 40, 2 ** 40)})
                replacement = io.BytesIO()
                with zipfile.ZipFile(io.BytesIO(damaged)) as source_zip, zipfile.ZipFile(replacement, "w") as target_zip:
                    target_zip.writestr("features.npy", header.getvalue())
                    target_zip.writestr("metadata.npy", source_zip.read("metadata.npy"))
                damaged = replacement.getvalue()
            digest = hashlib.sha256(damaged).hexdigest()
            try:
                feature_path.write_bytes(damaged)
                for path, raw in stage_raw.items():
                    stage = json.loads(raw)
                    if stage["node_id"] == "cnn":
                        stage["output_artifacts"]["features"]["checksum"] = "sha256:" + digest
                        stage["artifact_integrity"]["features"].update(sha256=digest, size_bytes=len(damaged))
                    else:
                        stage["inputs"]["features"]["checksum"] = "sha256:" + digest
                    path.write_text(json.dumps(stage), encoding="utf-8")
                damaged_files = observed_files()
                assert client.post(f"/jobs/{job}/cnn-temporal-artifacts/validate").json()["status"] == "files_verified", corruption
                rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert rejected["status"] == "invalid", (corruption, rejected)
                assert rejected["issues"][0]["code"] == "SEMANTICS_INVALID"
                assert observed_files() == damaged_files
                assert {path: client.get(path).json() for path in paths} == public
            finally:
                feature_path.write_bytes(feature_raw)
                for path, raw in stage_raw.items():
                    path.write_bytes(raw)
        # Missing features must remain missing; no feature regeneration.
        held = feature_path.with_suffix(".held")
        feature_path.rename(held)
        try:
            rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
            assert rejected["status"] == "invalid"
            assert rejected["issues"][0]["code"] == "FILES_NOT_VERIFIED"
            assert not feature_path.exists() and held.read_bytes() == feature_raw
        finally:
            held.rename(feature_path)
        data_raw = data_path.read_bytes()
        try:
            data_path.write_bytes(b"changed owned dataset")
            assert client.post(f"/jobs/{job}/cnn-temporal-artifacts/validate").json()["status"] == "files_verified"
            rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
            assert rejected["status"] == "invalid" and rejected["issues"][0]["code"] == "SEMANTICS_INVALID"
            assert data_path.read_bytes() == b"changed owned dataset"
        finally:
            data_path.write_bytes(data_raw)
        assert client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json() == result
        assert observed_files() == before
        assert {path: client.get(path).json() for path in paths} == public

        # External process faults, all observed through the approved HTTP seam.
        for failure in ("exit", "missing", "json", "oversized"):
            def broken_process(args, **kwargs):
                command, _ = worker_command(args)
                if command is None:
                    return original_popen(args, **kwargs)
                code = ""
                if failure in {"json", "oversized"}:
                    content = "b'not JSON'" if failure == "json" else "b' ' * (64 * 1024 + 1)"
                    code = f"pathlib.Path({command[-1]!r}).write_bytes({content}); "
                return fault_child(args, kwargs, code + f"sys.exit({1 if failure == 'exit' else 0})")
            with monkeypatch.context() as fault:
                fault.setattr(subprocess, "Popen", broken_process)
                rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert rejected["status"] == "incomplete", (failure, rejected)
                assert rejected["issues"][0]["code"] == "SEMANTICS_FAILED"

        # Inject an expired launch budget at the OS boundary, not a fabricated
        # timeout receipt. Both platforms also have real 45s HTTP acceptance.
        processes, temporary_reports = [], []
        def capture_popen(args, **kwargs):
            command, spec_path = worker_command(args)
            if spec_path is not None:
                spec = json.loads(spec_path.read_text())
                assert 0 < spec["deadline"] - time.monotonic() <= 45
                spec["deadline"] = time.monotonic() + .01
                spec_path.write_text(json.dumps(spec))
                temporary_reports.append(Path(command[-1]))
            process = original_popen(args, **kwargs)
            if command is not None:
                processes.append(process)
            return process
        def shortened_deadline(args, **kwargs):
            if "dsnnml.service.cnn_temporal_semantics_process" in args:
                assert kwargs["timeout"] == 45
                temporary_reports.append(Path(args[-1]))
                kwargs["timeout"] = .01
            return original_run(args, **kwargs)
        if os.name != "nt":
            with monkeypatch.context() as fault:
                fault.setattr(subprocess, "Popen", capture_popen)
                if not sys.platform.startswith("linux"):
                    fault.setattr(subprocess, "run", shortened_deadline)
                rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert rejected["status"] == "incomplete" and rejected["issues"][0]["code"] == "SEMANTICS_TIMEOUT"
            assert len(processes) == 1 and processes[0].poll() is not None
            assert len(temporary_reports) == 1 and not temporary_reports[0].parent.exists()

        entered, release = threading.Event(), threading.Event()
        def held_process(args, **kwargs):
            if worker_command(args)[0] is not None:
                entered.set()
                assert release.wait(15)
            return original_popen(args, **kwargs)
        with monkeypatch.context() as fault, ThreadPoolExecutor(max_workers=1) as executor:
            fault.setattr(subprocess, "Popen", held_process)
            first = executor.submit(client.post, f"/jobs/{job}/cnn-temporal-semantics/validate")
            try:
                assert entered.wait(15)
                busy = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert busy["status"] == "not_checked" and busy["issues"][0]["code"] == "SEMANTICS_BUSY"
            finally:
                release.set()
            assert first.result(timeout=60).json() == result

        # The semantic child finishes honestly, then an external writer changes
        # the feature before the parent's final observation: no green result.
        def changed_after_child(args, **kwargs):
            command, _ = worker_command(args)
            process = original_popen(args, **kwargs)
            if command is not None:
                after_exit(process, lambda: feature_path.write_bytes(feature_raw + b"external change"))
            return process
        try:
            with monkeypatch.context() as fault:
                fault.setattr(subprocess, "Popen", changed_after_child)
                rejected = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json()
                assert rejected["status"] == "invalid" and rejected["issues"][0]["code"] == "SEMANTICS_CHANGED"
                assert feature_path.read_bytes() == feature_raw + b"external change"
        finally:
            feature_path.write_bytes(feature_raw)
        assert client.post(f"/jobs/{job}/cnn-temporal-semantics/validate").json() == result
        assert observed_files() == before
        assert {path: client.get(path).json() for path in paths} == public
