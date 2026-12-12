"""Public offline-delivery CLI contracts; synthetic files, no Docker or training."""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def inputs(tmp_path, *, s3=False):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="dsnnml"\nversion="0.1.16"\n')
    (root / "README.md").write_text("synthetic delivery source")
    (root / "dsnnml").mkdir()
    (root / "dsnnml/__init__.py").write_text("# fixture, never executed\n")
    locks = root / "deployment/docker"
    locks.mkdir(parents=True)
    from scripts.verify_wheelhouse_bootstrap import _profiles
    for name in ("requirements-service-py38.lock", "requirements-grpc-py38.lock", "requirements-optuna-py38.lock"):
        shutil.copyfile(ROOT / "deployment/docker" / name, locks / name)
    pins = _profiles["read_exact_pins"](locks / "requirements-service-py38.lock")
    pins.update(pip="25.0.1", setuptools="75.3.2", wheel="0.45.1", torch="2.4.1+cpu")
    features = ["grpc", "optuna"]
    if s3:
        features.append("s3")
        shutil.copyfile(ROOT / "deployment/docker/requirements-s3-py38.lock", locks / "requirements-s3-py38.lock")
    for name in features:
        pins.update(_profiles["read_exact_pins"](locks / ("requirements-" + name + "-py38.lock")))
    cpu = tmp_path / "cpu"
    cpu.mkdir()
    records = []
    for name, version in sorted(pins.items()):
        file = cpu / (name.replace("-", "_") + "-" + version + "-py3-none-any.whl")
        file.write_bytes((name + version).encode())
        records.append(dict(filename=file.name, distribution=name, version=version,
                            size_bytes=file.stat().st_size, sha256="sha256:" + digest(file)))
    manifest = dict(complete=True, target=dict(python_version="3.8.20"), files=records, file_count=len(records))
    if s3:
        manifest.update(schema_version="3.2", inputs=dict(features=features))
    write(cpu / "wheelhouse-manifest.json", manifest)
    cuda = tmp_path / "cuda"
    (cuda / "files").mkdir(parents=True)
    file = cuda / "files/torch-2.4.1+cu121-py3-none-any.whl"
    file.write_bytes(b"synthetic CUDA wheel")
    write(cuda / "verification.json", dict(passed=True, dependency_closure=True, python="3.8.20",
        source_records=[dict(filename=file.name, sha256=digest(file), distribution="torch", version="2.4.1+cu121")]))
    (cuda / "requirements-cuda.lock").write_text("torch==2.4.1+cu121 --hash=sha256:" + digest(file) + "\n")
    sample = tmp_path / "samples.zip"
    payload = {"README.txt": b"synthetic", "models/demo/model.onnx": b"synthetic model",
               "models/demo/card.json": b"{}", "data/input.npz": b"synthetic data"}
    manifest = dict(complete=True, synthetic=True, models=[dict(model="models/demo/model.onnx", card="models/demo/card.json",
        run_identity_reusable=False)], implementation={"producer": "fixture"}, files=[dict(path=n, size=len(b),
        sha256=hashlib.sha256(b).hexdigest()) for n, b in payload.items()])
    with zipfile.ZipFile(sample, "w") as archive:
        for name, raw in payload.items():
            archive.writestr(name, raw)
        archive.writestr("delivery-manifest.json", json.dumps(manifest))
    config = tmp_path / "config.json"
    write(config, dict(schema_version="1.0", python_base=dict(reference="python:3.8.20-slim-bookworm", image_id="sha256:" + "1"*64),
        cpu=dict(directory=str(cpu), manifest_sha256=digest(cpu / "wheelhouse-manifest.json")),
        cuda=dict(directory=str(cuda), manifest_sha256=digest(cuda / "verification.json"), lock_sha256=digest(cuda / "requirements-cuda.lock"), cudnn_version=90100),
        samples=dict(archive=str(sample), sha256=digest(sample))))
    return root, config


def cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "scripts.offline_delivery", *map(str, args)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=30)


def prepare(root, config, output):
    return cli("prepare", "--root", root, "--config", config,
               "--config-sha256", digest(config), "--output", output, "--allow-uncommitted")


def test_s3_delivery_is_explicit_and_build_uses_the_verified_profile(tmp_path):
    root, config = inputs(tmp_path, s3=True)
    output = tmp_path / "delivery"
    assert prepare(root, config, output).returncode == 1
    settings = json.loads(config.read_text())
    settings["cpu"]["features"] = ["grpc", "optuna", "s3"]
    write(config, settings)
    result = prepare(root, config, output)
    assert result.returncode == 0, result.stdout + result.stderr
    preview = cli("build", "--delivery", output, "--plan-sha256", digest(output / "plan.json"), "--dry-run")
    assert preview.returncode == 0, preview.stdout + preview.stderr
    assert "WHEELHOUSE_FEATURES=grpc optuna s3" in json.loads(preview.stdout)["commands"][0]


def test_prepared_delivery_excludes_workspace_noise_and_records_sample_provenance(tmp_path):
    root, config = inputs(tmp_path)
    (root / ".t12345678").mkdir()
    (root / ".t12345678/secret.db").write_bytes(b"must not be delivered")
    (root / ".env").write_text("TOKEN=not-for-delivery")
    output = tmp_path / "delivery"
    result = prepare(root, config, output)
    assert result.returncode == 0, result.stderr
    plan = json.loads((output / "plan.json").read_text())
    assert (output / "context/README.md").read_text() == "synthetic delivery source"
    assert not (output / "context/.env").exists()
    assert not (output / "context/.t12345678").exists()
    assert plan["samples"]["models"] == 1
    assert plan["samples"]["run_identity_reusable"] is False
    assert plan["production_approved"] is False
    assert plan["source"]["clean"] is False


@pytest.mark.parametrize("fault", [None, "context", "extra_context", "wheel_missing", "sample", "plan"])
def test_verification_rejects_changed_prepared_inputs(tmp_path, fault):
    root, config = inputs(tmp_path)
    output = tmp_path / "delivery"
    assert prepare(root, config, output).returncode == 0
    expected = digest(output / "plan.json")
    if fault == "context":
        (output / "context/dsnnml/__init__.py").write_text("# changed")
    elif fault == "extra_context":
        (output / "context/secret.key").write_text("must not be sent to Docker")
    elif fault == "wheel_missing":
        next((tmp_path / "cpu").glob("*.whl")).unlink()
    elif fault == "sample":
        (output / "sample-delivery.zip").write_bytes(b"changed")
    elif fault == "plan":
        (output / "plan.json").write_text("{}")
    result = cli("verify", "--delivery", output, "--plan-sha256", expected)
    assert result.returncode == (0 if fault is None else 1), result.stdout + result.stderr
    if fault is None:
        assert json.loads(result.stdout)["runtime_accepted"] is False


def test_reviewed_manifest_cannot_replace_locked_runtime_version(tmp_path):
    root, config = inputs(tmp_path)
    cpu = tmp_path / "cpu/wheelhouse-manifest.json"
    value = json.loads(cpu.read_text())
    value["files"][0]["version"] = "999.0"
    write(cpu, value)
    settings = json.loads(config.read_text())
    settings["cpu"]["manifest_sha256"] = digest(cpu)
    write(config, settings)
    result = prepare(root, config, tmp_path / "refused")
    assert result.returncode == 1, result.stdout
    assert not (tmp_path / "refused").exists()


def test_build_preview_does_not_need_historical_dsnnml_tags_or_start_docker(tmp_path):
    root, config = inputs(tmp_path)
    output = tmp_path / "delivery"
    assert prepare(root, config, output).returncode == 0
    expected = digest(output / "plan.json")
    result = cli("build", "--delivery", output, "--plan-sha256", expected, "--dry-run")
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview["executed"] is False
    assert preview["commands"][0][0:3] == ["docker", "build", "--network=none"]
    assert any("PYTHON_BASE_IMAGE=python:3.8.20-slim-bookworm" == x for x in preview["commands"][0])
    assert "api133" not in result.stdout and "gpu-py38-cu121-20261112" not in result.stdout
    assert not (output / "build").exists()
    refused = cli("build", "--delivery", output, "--plan-sha256", expected)
    assert refused.returncode == 1
    assert "committed" in refused.stdout


def exported_fixture(tmp_path):
    folder = tmp_path / "export"
    folder.mkdir()
    blobs, manifests, descriptors, images = {}, [], [], {}
    def blob(raw):
        h = hashlib.sha256(raw).hexdigest()
        blobs["blobs/sha256/" + h] = raw
        return dict(digest="sha256:" + h, size=len(raw))
    for kind in ("cpu", "gpu"):
        config = blob(json.dumps(dict(architecture="amd64", os="linux", fixture=kind)).encode())
        layer = blob(b"synthetic layer")
        config["mediaType"] = "application/vnd.oci.image.config.v1+json"
        layer["mediaType"] = "application/vnd.oci.image.layer.v1.tar"
        descriptor = blob(json.dumps(dict(schemaVersion=2, config=config, layers=[layer])).encode())
        descriptor["mediaType"] = "application/vnd.oci.image.manifest.v1+json"
        descriptor["annotations"] = {"io.containerd.image.name": "docker.io/library/dsnnml-test:" + kind}
        descriptors.append(descriptor)
        images[kind] = dict(tag="dsnnml-test:" + kind, image_id=descriptor["digest"])
        manifests.append(dict(Config="blobs/sha256/" + config["digest"][7:], RepoTags=[images[kind]["tag"]],
                              Layers=["blobs/sha256/" + layer["digest"][7:]]))
    blobs["index.json"] = json.dumps(dict(schemaVersion=2, manifests=descriptors)).encode()
    blobs["manifest.json"] = json.dumps(manifests).encode()
    archive = folder / "images.tar"
    with tarfile.open(archive, "w") as stream:
        for name, raw in blobs.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            stream.addfile(entry, io.BytesIO(raw))
    write(folder / "delivery.json", dict(schema_version="1.0", archive="images.tar", images=images,
        files={"images.tar":digest(archive)}, runtime_accepted=False, production_approved=False))
    return folder


@pytest.mark.parametrize("fault", [None, "archive", "wrong_identity", "extra_file", "layers"])
def test_export_verification_checks_blobs_and_exact_tag_identity_without_docker(tmp_path, fault):
    folder = exported_fixture(tmp_path)
    if fault == "archive":
        with (folder / "images.tar").open("r+b") as stream:
            stream.seek(512)
            stream.write(b"X")
        # A rehashed outer tar must not hide a damaged content-addressed blob.
        value = json.loads((folder / "delivery.json").read_text())
        value["files"]["images.tar"] = digest(folder / "images.tar")
        write(folder / "delivery.json", value)
    elif fault == "wrong_identity":
        value = json.loads((folder / "delivery.json").read_text())
        value["images"]["cpu"]["image_id"] = value["images"]["gpu"]["image_id"]
        write(folder / "delivery.json", value)
    elif fault == "extra_file":
        (folder / "private.key").write_text("must not travel with the delivery")
    elif fault == "layers":
        archive = folder / "images.tar"
        with tarfile.open(archive, "r:") as stream:
            payload = {m.name:stream.extractfile(m).read() for m in stream.getmembers()}
        legacy = json.loads(payload["manifest.json"])
        legacy[0]["Layers"] = [legacy[0]["Config"]]
        payload["manifest.json"] = json.dumps(legacy).encode()
        with tarfile.open(archive, "w") as stream:
            for name, raw in payload.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(raw)
                stream.addfile(entry, io.BytesIO(raw))
        value = json.loads((folder / "delivery.json").read_text())
        value["files"]["images.tar"] = digest(archive)
        write(folder / "delivery.json", value)
    result = cli("verify-export", "--package", folder, "--manifest-sha256", digest(folder / "delivery.json"))
    assert result.returncode == (0 if fault is None else 1), result.stdout + result.stderr
    if fault is None:
        assert json.loads(result.stdout)["archive_verified"] is True


def test_import_refuses_conflicting_existing_tag_before_loading(tmp_path, monkeypatch, capsys):
    from scripts import offline_delivery
    folder = exported_fixture(tmp_path)
    def engine(command, **kwargs):
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, json.dumps([{"Id":"sha256:" + "9"*64}]), "")
        raise AssertionError("must not load or overwrite an existing conflicting image")
    monkeypatch.setattr(subprocess, "run", engine)
    result = offline_delivery.main(["import", "--package", str(folder), "--manifest-sha256",
        digest(folder / "delivery.json"), "--output", str(tmp_path / "receipt")])
    assert result == 1
    assert "conflict" in capsys.readouterr().out
    assert not (tmp_path / "receipt").exists()


def test_export_requires_actual_matching_runtime_receipts_before_saving(tmp_path, monkeypatch, capsys):
    from scripts import offline_delivery
    root, config = inputs(tmp_path)
    folder = tmp_path / "delivery"
    assert prepare(root, config, folder).returncode == 0
    plan_sha = digest(folder / "plan.json")
    write(folder / "build/result.json", dict(plan_sha256=plan_sha, source_commit="fixture", images={
        kind:dict(tag="test:"+kind, image_id="sha256:"+str(i)*64) for i,kind in enumerate(("cpu","gpu"),1)}))
    def no_docker(*args, **kwargs):
        raise AssertionError("missing receipts must fail before Docker save")
    monkeypatch.setattr(subprocess, "run", no_docker)
    result = offline_delivery.main(["export", "--delivery", str(folder), "--plan-sha256", plan_sha,
                                    "--output", str(tmp_path / "export")])
    assert result == 1
    assert "receipt" in capsys.readouterr().out
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("name", ["private.key", "signing-key", ".maintainer-store.json", ".maintainer-start.json", "supervisor.sock"])
def test_prepare_refuses_sensitive_file_inside_source_allowlist(tmp_path, name):
    root, config = inputs(tmp_path)
    (root / "dsnnml" / name).write_text("not for delivery")
    result = prepare(root, config, tmp_path / "delivery")
    assert result.returncode == 1
    assert not (tmp_path / "delivery").exists()


def test_import_never_writes_receipts_inside_sealed_package(tmp_path, monkeypatch, capsys):
    from scripts import offline_delivery
    folder = exported_fixture(tmp_path)
    def no_docker(*args, **kwargs):
        raise AssertionError("invalid output must fail before Docker")
    monkeypatch.setattr(subprocess, "run", no_docker)
    assert offline_delivery.main(["import", "--package", str(folder), "--manifest-sha256",
        digest(folder / "delivery.json"), "--output", str(folder / "receipt")]) == 1
    assert "outside" in capsys.readouterr().out
