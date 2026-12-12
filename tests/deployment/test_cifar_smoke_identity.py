"""Exercise the benchmark command's input identity before any training starts."""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.run_resnet18_cifar100_smoke import main


def subset_bytes(*, valid_partition):
    split = np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100)
    if not valid_partition:
        split[:] = 0
    stream = io.BytesIO()
    np.savez_compressed(stream, images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
                        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                        source_indices=np.arange(1000, dtype=np.int32), split=split)
    return stream.getvalue()


def test_smoke_command_cannot_validate_replacement_under_original_digest(tmp_path, monkeypatch):
    data, output = tmp_path / "subset.npz", tmp_path / "new-run"
    original = subset_bytes(valid_partition=False)
    replacement = subset_bytes(valid_partition=True)
    data.write_bytes(original)
    (tmp_path / "benchmark_manifest.json").write_text(json.dumps(dict(
        sha256=hashlib.sha256(original).hexdigest(), source_split="official_train", official_test_used=False,
    )), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_resnet18_cifar100_smoke", "--data", str(data), "--output", str(output)])
    read_bytes, mkdir = Path.read_bytes, Path.mkdir
    replaced = []

    def replace_after_read(path):
        payload = read_bytes(path)
        if path == data and not replaced:
            # Model an external writer after the observed bytes have been read.
            data.write_bytes(replacement)
            replaced.append(True)
        return payload

    def refuse_training_output(path, *args, **kwargs):
        if path == output:
            raise AssertionError("replacement bytes passed validation under the original dataset digest")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    monkeypatch.setattr(Path, "mkdir", refuse_training_output)
    with pytest.raises(ValueError, match="split 8/1/1"):
        main()
    assert replaced == [True]
    assert not output.exists()
    assert read_bytes(data) == replacement


@pytest.mark.parametrize("replace_path", [False, True])
def test_smoke_command_validates_pinned_snapshot_before_training(tmp_path, monkeypatch, replace_path):
    data, output = tmp_path / "subset.npz", tmp_path / "new-run"
    original = subset_bytes(valid_partition=True)
    replacement = subset_bytes(valid_partition=False)
    data.write_bytes(original)
    (tmp_path / "benchmark_manifest.json").write_text(json.dumps(dict(
        sha256=hashlib.sha256(original).hexdigest(), source_split="official_train", official_test_used=False,
    )), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_resnet18_cifar100_smoke", "--data", str(data), "--output", str(output)])
    read_bytes, mkdir = Path.read_bytes, Path.mkdir
    observations = []

    class TrainingBoundaryReached(Exception):
        pass

    def observe_read(path):
        payload = read_bytes(path)
        if path == data:
            observations.append(hashlib.sha256(payload).hexdigest())
            if replace_path:
                data.write_bytes(replacement)
        return payload

    def stop_before_training(path, *args, **kwargs):
        if path == output:
            raise TrainingBoundaryReached
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", observe_read)
    monkeypatch.setattr(Path, "mkdir", stop_before_training)
    with pytest.raises(TrainingBoundaryReached):
        main()
    assert observations == [hashlib.sha256(original).hexdigest()]
    assert not output.exists()
    assert read_bytes(data) == (replacement if replace_path else original)


@pytest.mark.parametrize("fault", ["checksum", "source_split", "official_test", "source_indices"])
def test_smoke_command_preserves_training_source_rejections(tmp_path, monkeypatch, fault):
    data, output = tmp_path / "subset.npz", tmp_path / "new-run"
    payload = subset_bytes(valid_partition=True)
    if fault == "source_indices":
        with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
            arrays = {name: bundle[name] for name in bundle.files}
        arrays["source_indices"][-1] = 5000
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        payload = stream.getvalue()
    data.write_bytes(payload)
    manifest = dict(sha256=hashlib.sha256(payload).hexdigest(), source_split="official_train", official_test_used=False)
    if fault == "checksum":
        manifest["sha256"] = "0" * 64
    elif fault == "source_split":
        manifest["source_split"] = "official_test"
    elif fault == "official_test":
        manifest["official_test_used"] = True
    (tmp_path / "benchmark_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_resnet18_cifar100_smoke", "--data", str(data), "--output", str(output)])
    mkdir = Path.mkdir

    def refuse_training(path, *args, **kwargs):
        if path == output:
            raise AssertionError("invalid training source reached execution")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", refuse_training)
    message = "split 8/1/1" if fault == "source_indices" else "training-only manifest"
    with pytest.raises(ValueError, match=message):
        main()
    assert not output.exists()
    assert data.read_bytes() == payload
