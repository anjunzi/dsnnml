"""Fixed three-transition CPU package roundtrip and hostile archive checks."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from dsnnml.models.reduction.pod_identification_artifact import (
    build_identification_artifact,
    load_identification_artifact,
)
from dsnnml.service.pod_identification_execution import identify_from_artifacts
from tests.models.test_pod_identification import trajectory
from tests.service.test_pod_identification_execution import sources


def package(tmp_path):
    model, report = identify_from_artifacts(*sources(tmp_path), sample_period_seconds=.25)
    return model, build_identification_artifact(model, report)


def load(raw):
    return load_identification_artifact(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_package_roundtrip_without_fitting(tmp_path, monkeypatch):
    original, raw = package(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("loading must not fit")

    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    model, manifest = load(raw)
    data = trajectory(8, [-1, 2, 0])
    kwargs = dict(initial_state=data["states"][0], controls=data["controls"], times_seconds=data["times_seconds"])
    np.testing.assert_array_equal(model.rollout(**kwargs)["outputs"], original.rollout(**kwargs)["outputs"])
    with pytest.raises(ValueError):
        model.A.setflags(write=True)
    assert build_identification_artifact(model, manifest["report"]) == raw
    with pytest.raises(ValueError, match="摘要"):
        load_identification_artifact(raw, expected_sha256="0" * 64)


@pytest.mark.parametrize("fault", ["extra", "compressed", "array", "shape", "period", "identity", "axes", "source_axes"])
def test_malformed_archive_rejected_even_with_new_outer_digest(tmp_path, fault):
    _, raw = package(tmp_path)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    if fault == "extra":
        entries["../unexpected"] = b"x"
    elif fault == "array":
        entries["A.bin"] = b"wrong"
    elif fault == "shape":
        manifest["arrays"]["A"]["shape"] = [True, 1]
    elif fault == "period":
        manifest["sample_period_seconds"] = True
    elif fault == "identity":
        manifest["report"]["fit"]["identity_sha256"] = "0" * 64
    elif fault == "axes":
        manifest["report"]["coordinates"]["states"].pop()
    elif fault == "source_axes":
        manifest["report"]["training"][0]["metadata"]["states"][0]["unit"] = "wrong"
    entries["manifest.json"] = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                          allow_nan=False, separators=(",", ":")).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED if fault == "compressed" else zipfile.ZIP_STORED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError):
        load(stream.getvalue())
