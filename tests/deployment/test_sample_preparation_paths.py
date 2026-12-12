"""Deep sample preparation is file-only; never train or create an archive."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.dataset_validation import validate_dataset_artifact
from scripts.prepare_sample_data import collect, prepare


def deep_directory(tmp_path, label):
    root = tmp_path / label
    while len(str(root)) < 285:
        root = root / ("nested-" + "p" * 28)
    return root


def test_preparation_and_relocation_keep_plain_identity_and_original_bytes(tmp_path):
    root = deep_directory(tmp_path, "prepared")
    report = prepare(root)
    assert sum(item["kind"] == "production_order" for item in report["samples"]) == 19
    assert len(report["samples"]) == 24
    assert report["training_executed"] is False
    assert all(check["report"]["valid"] for item in report["samples"] for check in item["validation"])
    before = {path.relative_to(io_path(root)).as_posix(): path.read_bytes()
              for path in io_path(root).rglob("*") if path.is_file()}
    relocated = deep_directory(tmp_path, "relocated")
    copied = prepare(relocated, source=root)
    assert copied["training_executed"] is False
    assert len(copied["samples"]) == 24
    for item in copied["samples"]:
        body = json.loads(io_path(relocated / item["file"]).read_text(encoding="utf-8"))
        artifacts = body["data_bindings"].values() if item["kind"] == "production_order" else [body["artifact"]]
        for artifact in artifacts:
            assert artifact["uri"].startswith(relocated.as_uri() + "/")
            assert "\\\\?\\" not in artifact["uri"] and "%3F" not in artifact["uri"]
        for check in item["validation"]:
            assert check["report"]["valid"]
    for relative, raw in before.items():
        assert io_path(root / relative).read_bytes() == raw
        if relative.endswith((".npz", ".csv", ".parquet")):
            # Source data copied without rewriting; generated workflow data too.
            assert hashlib.sha256(io_path(relocated / relative).read_bytes()).digest() == hashlib.sha256(raw).digest()
    with pytest.raises(FileExistsError):
        prepare(root)
    assert {path.relative_to(io_path(root)).as_posix(): path.read_bytes()
            for path in io_path(root).rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("contract", ["grid-supervised-v1", "timeseries-supervised-v1",
    "cifar100-train-subset-v1", "modal-supervision-npz-v1", "cnn-grid-sequence-v1"])
def test_deep_dataset_read_still_rejects_checksum_damage_without_writing(tmp_path, contract):
    check = next(check for entry in collect() for check in entry["checks"]
                 if check["request"]["contract_id"] == contract)
    body = copy.deepcopy(check["request"])
    original = ArtifactRef.from_value(body["artifact"]).local_path().read_bytes()
    root = deep_directory(tmp_path, "readonly")
    io_path(root).mkdir(parents=True)
    source = root / ("source.parquet" if contract == "timeseries-supervised-v1" else "source.npz")
    io_path(source).write_bytes(original)
    body["artifact"]["uri"] = source.as_uri()
    good = validate_dataset_artifact(body["contract_id"], body["artifact"], body["parameters"]).to_dict()
    assert good["valid"], good
    body["artifact"]["checksum"] = "sha256:" + "0" * 64
    denied = validate_dataset_artifact(body["contract_id"], body["artifact"], body["parameters"]).to_dict()
    assert not denied["valid"] and denied["findings"][0]["code"] == "DATASET_ARTIFACT_UNREADABLE", denied
    assert io_path(source).read_bytes() == original
    assert list(io_path(root).iterdir()) == [io_path(source)]


def test_real_prepare_command_handles_deep_output_and_refuses_second_write(tmp_path):
    root = deep_directory(tmp_path, "command")
    command = [sys.executable, "-B", "-m", "scripts.prepare_sample_data", "--output-dir", str(root)]
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=environment, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"scope": "materialized_pack", "production_orders": 19,
        "preflight_only": 5, "training_executed": False, "valid": True}
    before = io_path(root / "sample_catalog.json").read_bytes()
    again = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=environment, timeout=30)
    assert again.returncode != 0 and "FileExistsError" in again.stderr
    assert io_path(root / "sample_catalog.json").read_bytes() == before


def test_deep_image_preflight_keeps_single_bounded_read(tmp_path, monkeypatch):
    root = deep_directory(tmp_path, "bounded-image")
    io_path(root).mkdir(parents=True)
    source = root / "oversize.npz"
    payload = b"x" * (4 * 1024 * 1024 + 512)
    io_path(source).write_bytes(payload)
    artifact = dict(artifact_id="synthetic-oversize", version="v1", kind="dataset", format="npz",
                    uri=source.as_uri(), checksum="sha256:" + hashlib.sha256(payload).hexdigest(),
                    metadata={"contract_id": "cifar100-train-subset-v1"})
    original_open, reads = Path.open, []

    @contextmanager
    def observed(path, mode="r", *args, **kwargs):
        with original_open(path, mode, *args, **kwargs) as stream:
            if plain_path(path) != source or mode != "rb":
                yield stream
                return

            def read(size=-1):
                assert size == 4 * 1024 * 1024 + 1
                chunk = stream.read(size)
                reads.append(len(chunk))
                return chunk

            yield SimpleNamespace(read=read)

    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "open", observed)
        report = validate_dataset_artifact("cifar100-train-subset-v1", artifact).to_dict()
    assert not report["valid"] and "4 MiB" in report["findings"][0]["message"]
    assert reads == [4 * 1024 * 1024 + 1]
    assert io_path(source).read_bytes() == payload
