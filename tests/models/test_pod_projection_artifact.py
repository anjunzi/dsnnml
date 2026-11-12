"""Small CPU round trips and hostile package checks; no training/filesystem writes."""

import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from dsnnml.models.reduction.pod_projection_artifact import (
    build_pod_projection_artifact,
    load_pod_projection_artifact,
)
from tests.models.test_pod_projection import models


def metadata():
    states = [{"name": "temperature_0", "unit": "K"}, {"name": "temperature_1", "unit": "K"}]
    return ({"version": "source-1", "coordinate_frame": "grid-1", "states": states,
             "controls": [{"name": "heater", "unit": "W"}],
             "outputs": [{"name": "sensor", "unit": "K"}]},
            {"version": "pod-1", "coordinate_frame": "grid-1", "states": copy.deepcopy(states)})


def package(source=None, basis=None):
    s, b = metadata()
    return build_pod_projection_artifact(*models(), sample_period_seconds=.25,
                                        source_metadata=s if source is None else source,
                                        basis_metadata=b if basis is None else basis)


def load(raw):
    return load_pod_projection_artifact(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


def rewrite(raw, change):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    change(entries)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return stream.getvalue()


def test_deterministic_round_trip_and_provenance_identity():
    raw = package()
    assert raw == package()
    rom, manifest = load(raw)
    result = rom.rollout([5., 0.], [[1.]], times_seconds=[0., .25])
    np.testing.assert_allclose(result["states"][1], [2 + 3 * np.exp(-.25), 0.])
    assert manifest["source"] == metadata()[0]
    source, basis = metadata()
    source["version"] = "source-2"
    other, other_manifest = load(package(source, basis))
    assert other.identity_sha256 == rom.identity_sha256
    assert other_manifest["artifact_sha256"] != manifest["artifact_sha256"]


@pytest.mark.parametrize("fault", ["order", "unit", "frame", "duplicate", "extra", "version"])
def test_rejects_ambiguous_physical_metadata(fault):
    source, basis = metadata()
    if fault == "order":
        basis["states"].reverse()
    elif fault == "unit":
        basis["states"][0]["unit"] = "Celsius"
    elif fault == "frame":
        basis["coordinate_frame"] = "grid-2"
    elif fault == "duplicate":
        source["states"][1]["name"] = source["states"][0]["name"]
    elif fault == "extra":
        source["guess_units"] = True
    else:
        basis["version"] = " "
    with pytest.raises(ValueError):
        package(source, basis)


def test_expected_digest_is_required_and_detects_replacement():
    with pytest.raises(ValueError, match="SHA256"):
        load_pod_projection_artifact(package(), expected_sha256="0" * 64)


@pytest.mark.parametrize("fault", ["bytes", "extra", "manifest", "shape"])
def test_rejects_bad_entries_even_with_matching_outer_digest(fault):
    def mutate(entries):
        if fault == "bytes":
            entries["A.bin"] = b"x" * len(entries["A.bin"])
        elif fault == "extra":
            entries["../outside"] = b"unsafe"
        elif fault == "manifest":
            entries["manifest.json"] = b'{"contract":1,"contract":2}'
        else:
            manifest = json.loads(entries["manifest.json"])
            manifest["arrays"]["basis"]["shape"] = [2, True]
            entries["manifest.json"] = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                                   separators=(",", ":")).encode()
    with pytest.raises(ValueError):
        load(rewrite(package(), mutate))


def test_rebuild_detects_numerically_changed_source_despite_updated_array_hash():
    def mutate(entries):
        entries["A.bin"] = np.array([[-2., 0.], [0., -2.]], dtype="<f8").tobytes()
        manifest = json.loads(entries["manifest.json"])
        manifest["arrays"]["A"]["sha256"] = hashlib.sha256(entries["A.bin"]).hexdigest()
        entries["manifest.json"] = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                               separators=(",", ":")).encode()
    with pytest.raises(ValueError, match="数值身份"):
        load(rewrite(package(), mutate))


def test_rejects_compressed_and_duplicate_entries():
    with zipfile.ZipFile(io.BytesIO(package())) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    compressed = io.BytesIO()
    with zipfile.ZipFile(compressed, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in entries.items():
            archive.writestr(name, raw)
    with pytest.raises(ValueError):
        load(compressed.getvalue())
    duplicate = io.BytesIO(package())
    with zipfile.ZipFile(duplicate, "a") as archive:
        with pytest.warns(UserWarning):
            archive.writestr("A.bin", entries["A.bin"])
    with pytest.raises(ValueError):
        load(duplicate.getvalue())
