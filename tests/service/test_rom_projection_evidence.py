"""New ROM bundles retain the actual projection without granting retry eligibility."""

# ruff: noqa: I001 -- retain qualified onnx-before-numpy/torch native loading order

import hashlib
import io
import json
import zipfile

import onnx  # noqa: F401 -- qualified native import order
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rom import ROOT, approved_rom


@pytest.mark.parametrize("component,fault,rank", [
    ("KrylovReducer", None, 4), ("BalancedTruncationReducer", None, 4),
    ("KrylovReducer", "early_krylov", 1),
    ("BalancedTruncationReducer", "mimo", 4),
    ("BalancedTruncationReducer", "mimo_output", 4),
])
def test_downloaded_rom_retains_source_projection(tmp_path, component, fault, rank):
    with approved_rom(tmp_path, component, data_fault=fault) as (request, _, inputs, _), TestClient(
        create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)
    ) as api:
        response = api.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        assert terminal(api, job_id)["status"] == "succeeded"
        response = api.get(f"/jobs/{job_id}/bundle")
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            for name, identity in manifest["files"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
            checkpoint = torch.load(io.BytesIO(archive.read("rom.pt")), weights_only=True)
            projection = checkpoint["projection"]
            assert projection["contract_id"] == "rom-projection-v1"
            assert projection["kind"] == ("orthogonal_arnoldi" if component == "KrylovReducer" else "balanced_petrov_galerkin")
            left, right = projection["left"], projection["right"]
            assert left.dtype == right.dtype == torch.float64
            assert left.shape == right.shape == (8, rank)
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            np.testing.assert_allclose(left.T @ right, np.eye(rank), rtol=1e-8, atol=1e-8)
            if component == "KrylovReducer":
                assert torch.equal(left, right)
            with np.load(ROOT / "sample_data/minimal_reduction_rom/lti_system_minimal.npz", allow_pickle=False) as source:
                full = {k: source[k] for k in source.files}
            if fault == "early_krylov":
                full = {"A": -np.eye(8), "B": np.ones((8, 1)),
                        "C": np.ones((1, 8)), "D": np.zeros((1, 1))}
            elif fault in {"mimo", "mimo_output"}:
                full["B"] = np.concatenate((full["B"], 2 * full["B"]), axis=1)
                if fault == "mimo_output":
                    full["C"] = np.concatenate((full["C"], 2 * full["C"]), axis=0)
                full["D"] = np.zeros((full["C"].shape[0], 2))
            with np.load(io.BytesIO(archive.read("rom_matrices.npz")), allow_pickle=False) as reduced:
                # These are the projection contract equations, not a re-fit.
                expected = {"A": left.numpy().T @ full["A"] @ right.numpy(),
                            "B": left.numpy().T @ full["B"],
                            "C": full["C"] @ right.numpy(), "D": full["D"]}
                for name, matrix in expected.items():
                    np.testing.assert_allclose(reduced[name], matrix, rtol=1e-10, atol=1e-12)
                    np.testing.assert_array_equal(reduced[name], checkpoint["state_dict"][name].numpy())
            report = json.loads(archive.read("report.json"))
            assert report["projection"] == {"contract_id": "rom-projection-v1", "kind": projection["kind"], "shape": [8, rank], "checkpoint_key": "projection"}
