"""Tiny CPU stage artifacts: integrity, reuse, cancellation and no overwrite."""

import hashlib
import io
import json
import shutil
import zipfile

import numpy as np
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.cnn_temporal import FrozenCNNLSTM
from dsnnml.service.cnn_temporal_source_validation import _validate
from dsnnml.service.cnn_temporal_stage import prepare_cnn_temporal_stage
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only stage"))


@pytest.fixture
def case(source, tmp_path):
    request = body(tmp_path)
    report = _validate({"parent": str(source), "body": request})
    assert report["valid"], report
    workspace = source.parent / "feature-run"
    workspace.mkdir()
    kwargs = dict(parent=source, workspace=workspace, artifact=request["artifact"], parameters=request["parameters"],
                  expected_source_identity=report["report"]["source"]["source_identity"], extraction_batch_size=2)
    return kwargs


def test_real_frozen_stage_reuses_without_encoding_and_matches_physical_path(case, monkeypatch):
    before, rng = files(case["parent"]), torch.get_rng_state().clone()
    stage = prepare_cnn_temporal_stage(**case)
    assert not stage.reused and not stage.features.flags.writeable
    assert torch.equal(rng, torch.get_rng_state())
    assert stage.descriptor["window_counts"] == {"train": 6, "validation": 3, "test": 3}
    assert stage.artifact_sha256 == hashlib.sha256(stage.artifact_path.read_bytes()).hexdigest()
    frozen = {key: value.clone() for key, value in stage.encoder.state_dict().items()}
    mean, scale = (torch.tensor(stage.descriptor[name]) for name in ("target_mean", "target_scale"))
    model = FrozenCNNLSTM(stage.encoder, 2, mean, scale, hidden_dims=[4])
    optimizer = torch.optim.Adam(model.network.parameters(), lr=.001)
    initial = {key: value.clone() for key, value in model.network.state_dict().items()}
    # One real LSTM update proves the stage seam is trainable, not a new trainer.
    x, y = stage.window("train", 0)
    prediction = model.forward_features(torch.from_numpy(x.copy()[None]))
    (((prediction - torch.from_numpy(y.copy()[None])) / scale) ** 2).mean().backward()
    optimizer.step()
    assert any(not torch.equal(value, model.network.state_dict()[key]) for key, value in initial.items())
    model.eval()
    for split in ("train", "validation", "test"):
        x, y = stage.window(split, 0)
        grids, target = stage.data.window(split, 0)
        assert np.array_equal(y, target)
        torch.testing.assert_close(model.forward_features(torch.from_numpy(x.copy()[None])),
            model(torch.from_numpy(grids.copy().reshape(1, -1))), rtol=1e-5, atol=1e-5)
    assert all(torch.equal(value, stage.encoder.state_dict()[key]) for key, value in frozen.items())
    from dsnnml.models.cnn_features import FrozenCNNFeatures
    monkeypatch.setattr(FrozenCNNFeatures, "forward", lambda *a, **kw: pytest.fail("reused stage re-encoded grids"))
    again = prepare_cnn_temporal_stage(**case, expected_artifact_sha256=stage.artifact_sha256)
    assert again.reused and np.array_equal(stage.features, again.features)
    assert again.descriptor == stage.descriptor and files(case["parent"]) == before
    with pytest.raises(IndexError):
        again.window("train", -1)


def test_explicit_copy_to_different_run_requires_same_pin_and_leaves_original(case):
    stage = prepare_cnn_temporal_stage(**case)
    before = files(case["workspace"])
    target = case["workspace"].parent / "retry-run"
    target.mkdir()
    # A future runner must explicitly copy a trusted completed stage; this
    # module neither searches old runs nor chooses an arbitrary matching cache.
    shutil.copyfile(stage.artifact_path, target / stage.artifact_path.name)
    case["workspace"] = target
    copied = prepare_cnn_temporal_stage(**case, expected_artifact_sha256=stage.artifact_sha256)
    assert copied.reused and copied.artifact_sha256 == stage.artifact_sha256
    assert np.array_equal(stage.features, copied.features) and files(stage.artifact_path.parent) == before


def test_cancel_during_reuse_preserves_complete_artifact(case):
    stage = prepare_cnn_temporal_stage(**case)
    before = files(case["workspace"])
    class Interrupt(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            if safe_point == "cnn_temporal_stage_reused":
                self.request("cancel reused stage")
            super().raise_if_requested(safe_point)
    with pytest.raises(CancellationRequested):
        prepare_cnn_temporal_stage(**case, expected_artifact_sha256=stage.artifact_sha256, cancellation_token=Interrupt())
    assert files(case["workspace"]) == before


@pytest.mark.parametrize("fault", ["checksum", "metadata", "nonfinite", "shape", "dtype", "extra", "duplicate", "forged_header"])
def test_corrupt_stage_rejected_without_rebuild_or_allocation(case, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_stage as module
    stage = prepare_cnn_temporal_stage(**case)
    with np.load(stage.artifact_path, allow_pickle=False) as archive:
        features, metadata = archive["features"], archive["metadata"]
    if fault == "checksum":
        features[0, 0] += 1
    elif fault == "metadata":
        value = json.loads(metadata.tobytes())
        value["descriptor"]["extraction_batch_size"] = 3
        metadata = np.frombuffer(json.dumps(value).encode(), dtype=np.uint8)
    elif fault == "nonfinite":
        features[0, 0] = float("nan")
    elif fault == "shape":
        features = features[:-1]
    elif fault == "dtype":
        features = features.astype(np.float64)
    if fault in {"duplicate", "forged_header"}:
        with zipfile.ZipFile(stage.artifact_path, "w") as archive:
            for name, array in (("features.npy", features), ("metadata.npy", metadata)):
                stream = io.BytesIO()
                np.lib.format.write_array(stream, array, allow_pickle=False)
                if fault == "forged_header" and name == "features.npy":
                    stream = io.BytesIO()
                    np.lib.format.write_array_header_1_0(stream, {"descr": "<f4", "fortran_order": False, "shape": (10**12, 10**12)})
                archive.writestr(name, stream.getvalue())
            if fault == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr("features.npy", b"duplicate")
    else:
        with stage.artifact_path.open("wb") as stream:
            np.savez(stream, features=features, metadata=metadata, **({"extra": np.ones(1)} if fault == "extra" else {}))
    damaged = stage.artifact_path.read_bytes()
    from dsnnml.models.cnn_features import FrozenCNNFeatures
    monkeypatch.setattr(FrozenCNNFeatures, "forward", lambda *a, **kw: pytest.fail("corrupt stage silently rebuilt"))
    if fault in {"shape", "dtype", "extra", "duplicate", "forged_header"}:
        # Isolate this check from the original dataset's shared NumPy loader.
        with monkeypatch.context() as scoped:
            scoped.setattr(module.np.lib.format, "read_array", lambda *a, **kw: pytest.fail("allocated before header validation"))
            with pytest.raises(ValueError):
                module._read_stage(damaged, stage.descriptor)
    with pytest.raises(ValueError):
        prepare_cnn_temporal_stage(**case)
    assert stage.artifact_path.read_bytes() == damaged
    assert not list(case["workspace"].glob(".cnn-temporal-*"))


@pytest.mark.parametrize("fault", ["source", "data", "parameters", "batch", "implementation", "pinned_digest", "missing"])
def test_reuse_rechecks_all_bound_inputs(case, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_stage as module
    stage = prepare_cnn_temporal_stage(**case)
    if fault == "source":
        (case["parent"] / "cnn/cnn_field.pt").write_bytes(b"changed source")
    elif fault == "data":
        from dsnnml.domain.artifacts import ArtifactRef
        ArtifactRef.from_value(case["artifact"]).local_path().write_bytes(b"changed data")
    elif fault == "parameters":
        case["parameters"]["stride"] = 2
    elif fault == "batch":
        case["extraction_batch_size"] = 3
    elif fault == "implementation":
        monkeypatch.setattr(module, "_implementation", lambda: {"changed": True})
    elif fault == "pinned_digest":
        case["expected_artifact_sha256"] = "0" * 64
    else:
        stage.artifact_path.unlink()
        case["expected_artifact_sha256"] = stage.artifact_sha256
    before = files(case["workspace"])
    with pytest.raises((ValueError, OSError)):
        prepare_cnn_temporal_stage(**case)
    assert files(case["workspace"]) == before


@pytest.mark.parametrize("point", ["cnn_temporal_stage_start", "cnn_temporal_data_loaded", "cnn_temporal_encode_batch",
    "cnn_temporal_before_stage_write", "cnn_temporal_before_stage_publish"])
def test_cancellation_never_publishes_partial_features(case, point):
    class Interrupt(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            if safe_point == point:
                self.request("test stage cancellation")
            super().raise_if_requested(safe_point)
    before = files(case["parent"])
    with pytest.raises(CancellationRequested):
        prepare_cnn_temporal_stage(**case, cancellation_token=Interrupt())
    assert list(case["workspace"].iterdir()) == [] and files(case["parent"]) == before
    assert not prepare_cnn_temporal_stage(**case).reused


@pytest.mark.parametrize("fault", ["source_workspace", "outside_workspace", "batch_bool", "batch_large", "unpinned", "feature_budget", "map_budget", "publish_failure", "existing_race"])
def test_resource_and_publication_guards(case, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_stage as module
    if fault == "source_workspace":
        case["workspace"] = case["parent"]
    elif fault == "outside_workspace":
        case["workspace"] = case["workspace"].parent
    elif fault == "batch_bool":
        case["extraction_batch_size"] = True
    elif fault == "batch_large":
        case["extraction_batch_size"] = 257
    elif fault == "unpinned":
        case["expected_source_identity"] = None
    elif fault == "feature_budget":
        monkeypatch.setattr(module, "MAX_FEATURE_BYTES", 1)
    elif fault == "map_budget":
        monkeypatch.setattr(module, "MAX_BATCH_MAP_BYTES", 1)
    else:
        link = module.os.link
        def fail_link(source_path, target):
            if fault == "existing_race":
                target.write_bytes(b"other writer")
                return link(source_path, target)
            raise OSError("simulated unsupported filesystem")
        monkeypatch.setattr(module.os, "link", fail_link)
    before = files(case["parent"])
    with pytest.raises((ValueError, OSError)):
        prepare_cnn_temporal_stage(**case)
    assert files(case["parent"]) == before
    if fault == "existing_race":
        assert (case["workspace"] / "cnn_temporal_features.npz").read_bytes() == b"other writer"
    assert not list(case["workspace"].glob(".cnn-temporal-*"))
