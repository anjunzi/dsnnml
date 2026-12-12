"""Real generic candidate HTTP entry points must honor source maintenance fences."""
import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_field_candidate_runtime import produced  # noqa: F401
from tests.service.test_lstm_candidate_api import _body
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "lstm", "onnx"])
def test_generic_candidate_parent_and_submission_refuse_protected_files(tmp_path, monkeypatch, family, protected):
    training, artifact = training_request(tmp_path, family)
    jobs = tmp_path / "jobs"
    # Close the owner so deferred source cleanup finishes before observing files.
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent_url = f"/jobs/{parent}/candidate-parent-validation"
        normal = api.get(parent_url)
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        directory = jobs / parent if protected == "root" else jobs / parent / protected
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
        assert original
        (directory / ".maintainer-store.json").write_text('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        original_open, original_popen = Path.open, subprocess.Popen
        reads, launches = [], []

        def open_file(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in original:
                reads.append(path)
            return original_open(path, *args, **kwargs)

        def launch(*args, **kwargs):
            launches.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", open_file)
            files.setattr(subprocess, "Popen", launch)
            preview = api.get(parent_url)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"] and not preview.json()["observed_hashes"]
            submitted = api.post(f"/jobs/{parent}/candidates", json={
                "artifact": artifact, "reason": "protected-source", "epochs": 1})
            assert submitted.status_code == 409, submitted.text
            assert submitted.json()["error"]["code"] == "PARENT_ARTIFACT_INVALID"
        assert not reads and not launches, (reads, launches)
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("protected", ["root", "lstm", "onnx", "new", "retention", "adaptation"])
def test_candidate_configuration_preview_refuses_before_child_launch(tmp_path, monkeypatch, protected):
    data = tmp_path / "data"
    data.mkdir()
    training, _ = training_request(data, "preset")
    body = _body(data)
    directories = {}
    for role, artifact in (("new", body["artifact"]),
                           ("retention", body["assessment"]["retention_data"]),
                           ("adaptation", body["assessment"]["adaptation_data"])):
        directory = data / role
        directory.mkdir()
        destination = directory / "data.parquet"
        shutil.copyfile(ArtifactRef.from_value(artifact).local_uri_path(), destination)
        artifact["uri"] = destination.as_uri()
        directories[role] = directory
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    with TestClient(create_app(jobs_dir=jobs)) as api:
        url = f"/jobs/{parent}/candidates/validate"
        normal = api.post(url, json=body)
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        directories.update(root=jobs / parent, lstm=jobs / parent / "lstm", onnx=jobs / parent / "onnx")
        directory = directories[protected]
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
        (directory / ".maintainer-store.json").write_text('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        launches = []
        original_popen = subprocess.Popen

        def launch(*args, **kwargs):
            launches.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as boundary:
            boundary.setattr(subprocess, "Popen", launch)
            response = api.post(url, json=body)
        assert response.status_code == 200 and not response.json()["eligible"], response.text
        assert response.json()["issues"] and not response.json()["observed_hashes"]
        assert not launches, "protected sources must be rejected before numerical preview"
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("protected", ["lstm", "onnx"])
def test_parent_final_read_rechecks_previously_read_directories(tmp_path, monkeypatch, protected):
    training, artifact = training_request(tmp_path, "preset")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    root = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    original_open = Path.open
    fired = []

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if not fired and path == root / "onnx/blackbox_step.onnx" and "r" in mode:
            fired.append(path)
            with original_open(root / protected / ".maintainer-store.json", "x") as stream:
                stream.write('{"contract":"unverifiable-synthetic-storage"}')
        return original_open(path, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        before = api.get("/jobs").json()
        with monkeypatch.context() as boundary:
            boundary.setattr(Path, "open", open_file)
            preview = api.get(f"/jobs/{parent}/candidate-parent-validation")
        assert fired and preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert not preview.json()["observed_hashes"]
        response = api.post(f"/jobs/{parent}/candidates", json={"artifact": artifact, "reason": "late-fence"})
        assert response.status_code == 409, response.text
        assert api.get("/jobs").json() == before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("protected", ["source", "new_data"])
def test_configuration_return_rechecks_source_and_data_after_real_child(tmp_path, monkeypatch, protected):
    data = tmp_path / "data"
    data.mkdir()
    training, _ = training_request(data, "preset")
    body = _body(data)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    root = jobs / parent
    directory = root / "lstm" if protected == "source" else data
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
    original_run = subprocess.run
    fired = []

    def run(command, *args, **kwargs):
        completed = original_run(command, *args, **kwargs)
        if "dsnnml.service.candidate_validation" in command:
            assert completed.returncode == 0
            fired.append(1)
            (directory / ".maintainer-store.json").write_text('{"contract":"unverifiable-synthetic-storage"}')
        return completed

    with TestClient(create_app(jobs_dir=jobs)) as api:
        before = api.get("/jobs").json()
        with monkeypatch.context() as boundary:
            boundary.setattr(subprocess, "run", run)
            result = api.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert fired == [1] and result.status_code == 200, result.text
        assert not result.json()["eligible"] and not result.json()["observed_hashes"], result.text
        assert result.json()["issues"] and api.get("/jobs").json() == before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_field_stage_metadata_is_guarded_before_all_three_candidate_entries(produced, monkeypatch):  # noqa: F811
    _, _, artifact, root = produced
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    stages = root / "stages"
    (stages / ".maintainer-store.json").write_text('{"contract":"unverifiable-synthetic-storage"}')
    original_open, original_popen = Path.open, subprocess.Popen
    reads, launches = [], []

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode and path.parent == stages and path in original:
            reads.append(path)
        return original_open(path, *args, **kwargs)

    def launch(*args, **kwargs):
        launches.append(1)
        return original_popen(*args, **kwargs)

    with TestClient(create_app(jobs_dir=root.parent)) as api:
        before = api.get("/jobs").json()
        body = dict(artifact=artifact, reason="protected-stage", epochs=1, device="cpu")
        with monkeypatch.context() as boundary:
            boundary.setattr(Path, "open", open_file)
            boundary.setattr(subprocess, "Popen", launch)
            previews = [api.get(f"/jobs/{root.name}/candidate-parent-validation"),
                        api.post(f"/jobs/{root.name}/candidates/validate", json=body)]
            for result in previews:
                assert result.status_code == 200 and not result.json()["eligible"], result.text
                assert not result.json()["observed_hashes"]
            rejected = api.post(f"/jobs/{root.name}/candidates", json=body)
            assert rejected.status_code == 409, rejected.text
        assert not reads and not launches
        assert api.get("/jobs").json() == before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
