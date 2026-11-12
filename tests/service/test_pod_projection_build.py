"""Tiny source/basis materialization to isolated artifact, no fitting."""

import hashlib

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction.pod_projection_artifact import load_pod_projection_artifact
from dsnnml.service.pod_projection_build import build_pod_projection
from dsnnml.service.pod_projection_worker import build_isolated
from tests.models.test_pod_projection import models
from tests.models.test_pod_projection_artifact import metadata


def sources(directory):
    system, pod = models()
    source_meta, basis_meta = metadata()
    source_version, basis_version = source_meta.pop("version"), basis_meta.pop("version")
    source_meta["contract_id"] = "pod-continuous-source-v1"
    basis_meta["contract_id"] = "pod-fixed-basis-v1"
    source_path, basis_path = directory / "source.npz", directory / "basis.npz"
    np.savez(source_path, **{name: getattr(system, name).numpy() for name in ("A", "B", "C", "D")})
    np.savez(basis_path, basis=pod.basis.numpy(), mean=pod.field_mean.numpy())
    return (ArtifactRef.from_local_file("source", source_path, kind="dataset", format="npz",
                                        version=source_version, metadata=source_meta).to_dict(),
            ArtifactRef.from_local_file("basis", basis_path, kind="dataset", format="npz",
                                        version=basis_version, metadata=basis_meta).to_dict())


def test_build_from_pinned_separate_sources_preserves_provenance_and_rng(tmp_path):
    source, basis = sources(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    rng = torch.get_rng_state().clone()
    raw, report = build_pod_projection(source, basis, sample_period_seconds=.25)
    rom, manifest = load_pod_projection_artifact(raw, expected_sha256=report["artifact_sha256"])
    np.testing.assert_allclose(rom.decode(rom.step([2.], [1.])), [2 + 3 * np.exp(-.25), 0.])
    assert manifest["source"]["version"] == source["version"]
    assert manifest["basis"]["version"] == basis["version"]
    assert report["source"]["checksum"] == source["checksum"]
    assert report["basis"]["checksum"] == basis["checksum"]
    assert report["training_performed"] is False
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_real_isolated_build_matches_library_bytes(tmp_path):
    source, basis = sources(tmp_path)
    expected = build_pod_projection(source, basis, sample_period_seconds=.25)
    actual = build_isolated(source, basis, sample_period_seconds=.25)
    assert actual == expected


@pytest.mark.parametrize("fault", ["digest", "contract", "unit", "extra", "dimensions", "basis"])
def test_build_rejects_invalid_sources(tmp_path, fault):
    source, basis = sources(tmp_path)
    if fault == "digest":
        source["checksum"] = "sha256:" + "0" * 64
    elif fault == "contract":
        source["metadata"]["contract_id"] = "discrete-lti"
    elif fault == "unit":
        basis["metadata"]["states"][0]["unit"] = "C"
    elif fault == "extra":
        source["metadata"]["infer_operator"] = True
    else:
        path = tmp_path / "basis.npz"
        np.savez(path, basis=np.ones((3, 1)) if fault == "dimensions" else np.array([[2.], [0.]]),
                 mean=np.zeros(3) if fault == "dimensions" else np.zeros(2))
        basis["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        build_pod_projection(source, basis, sample_period_seconds=.25)
