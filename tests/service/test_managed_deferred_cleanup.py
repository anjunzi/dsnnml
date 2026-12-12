"""Success remains durable when protected owned progress cannot be cleaned."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_field_parent import field_parent as field_parent


def test_success_cleanup_refuses_protected_progress_without_reversing_success(field_parent, monkeypatch):
    _protected_cleanup(field_parent, monkeypatch, phase="published")


def test_success_cleanup_rechecks_protection_after_manifest_read(field_parent, monkeypatch):
    _protected_cleanup(field_parent, monkeypatch, phase="manifest_close")


def test_success_cleanup_rechecks_protection_before_nested_clear(field_parent, monkeypatch):
    _protected_cleanup(field_parent, monkeypatch, phase="payload_resolve")


def test_success_cleanup_rechecks_nested_manifest_before_index_changes(field_parent, monkeypatch):
    _protected_cleanup(field_parent, monkeypatch, phase="nested_manifest_close")


def _protected_cleanup(field_parent, monkeypatch, *, phase):
    jobs, parent, artifact, _ = field_parent
    replace, opener, unlink, resolve = Path.replace, Path.open, Path.unlink, Path.resolve
    armed, protected, protected_reads, delete_attempts, before = [], [], [], [], {}
    connect, index_deletes = sqlite3.connect, []
    mkdir, nested_ready = Path.mkdir, []

    def connect_database(*args, **kwargs):
        connection = connect(*args, **kwargs)

        def trace(statement):
            if protected and "DELETE FROM EPOCH_CHECKPOINTS" in statement.upper():
                index_deletes.append(statement)

        connection.set_trace_callback(trace)
        return connection

    def mark():
        with (armed[0] / ".maintainer-store.json").open("x") as marker:
            marker.write('{"contract":"unverifiable-synthetic-storage"}')
        protected.append(phase)

    def publish(path, target, *args, **kwargs):
        result = replace(path, target, *args, **kwargs)
        destination = Path(target).resolve()
        if (not armed and destination.name == "status.json" and destination.parent.parent == jobs
                and destination.parent.name != parent):
            info = json.loads(destination.read_text())
            if info["status"] == "succeeded":
                progress = destination.parent / "checkpoints/field_candidate_in_progress"
                manifest, = progress.glob("*-resume.json")
                payload, = progress.glob("*.pt")
                for file in (manifest, payload):
                    before[file] = hashlib.sha256(file.read_bytes()).hexdigest()
                armed.append(progress)
                if phase == "published":
                    mark()
        return result

    @contextmanager
    def after_read(stream):
        with stream:
            yield stream
        mark()

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if protected and path in before and "r" in mode:
            protected_reads.append(path)
        stream = opener(path, *args, **kwargs)
        watching_close = phase == "manifest_close" or (phase == "nested_manifest_close" and nested_ready)
        if (armed and not protected and watching_close and path in before
                and path.name.endswith("-resume.json") and "r" in mode):
            return after_read(stream)
        return stream

    def refuse_delete(path, *args, **kwargs):
        if armed and armed[0] in path.parents:
            delete_attempts.append(path)
            # Test safety tripwire: never actually delete protected synthetic files.
            raise OSError("synthetic protected cleanup deletion blocked")
        return unlink(path, *args, **kwargs)

    def resolve_file(path, *args, **kwargs):
        result = resolve(path, *args, **kwargs)
        if armed and not protected and phase == "payload_resolve" and path in before and path.suffix == ".pt":
            mark()
        return result

    def prepare_directory(path, *args, **kwargs):
        result = mkdir(path, *args, **kwargs)
        if armed and path == armed[0]:
            nested_ready.append(path)
        return result

    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "replace", publish)
        boundary.setattr(Path, "open", open_file)
        boundary.setattr(Path, "unlink", refuse_delete)
        boundary.setattr(Path, "resolve", resolve_file)
        boundary.setattr(sqlite3, "connect", connect_database)
        boundary.setattr(Path, "mkdir", prepare_directory)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=artifact,
                reason="protected post-success progress", device="cpu", epochs=1, batch_size=8, seed=7, lr=.001))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert done["status"] == "succeeded", done
            assert api.get(f"/jobs/{child}/model").status_code == 200
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
        # Exiting the real service joins its owned future, including post-commit cleanup.
    assert armed == [jobs / child / "checkpoints/field_candidate_in_progress"]
    assert protected == [phase]
    assert not protected_reads, protected_reads
    assert not delete_attempts, delete_attempts
    assert not index_deletes, index_deletes
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(f"/jobs/{child}").json()["status"] == "succeeded"
        assert api.get(f"/jobs/{child}/model").status_code == 200
