"""Source collection refuses secret/link candidates without opening an archive."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_release_bundle as release
from scripts import build_windows_test_bundle as windows
from scripts import offline_delivery as offline
from tests.deployment import test_docker_deployment as docker
from tests.deployment import test_maintainer_protocol as protocol


@pytest.mark.parametrize("relative", [
    "design/.env", "examples/.env.production", "scripts/.aws/credentials",
    "configs/.ssh/id_ed25519", "tests/signing-key", "design/server.pem",
    "configs/CLIENT.KEY", "design/.maintainer-store.json", "examples/jobs/run.json",
    "tests/checkpoints/model.pt", "scripts/session.sqlite3", "tests/logs/run.log",
])
def test_sensitive_source_candidate_refused_without_opening_bytes(tmp_path, monkeypatch, relative):
    candidate = tmp_path / relative
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"synthetic marker, not a credential")

    def forbidden(*args, **kwargs):
        pytest.fail("collection must not read any file contents")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    with pytest.raises(ValueError, match="sensitive/runtime"):
        release.collect_files(tmp_path)


def test_public_template_and_sources_remain_selected_but_caches_are_pruned(tmp_path):
    names = ["deployment/docker/.env.example", "dsnnml/models/probe.py", "tests/test_credentials.py",
             "design/example.json", "scripts/__pycache__/cache.pyc", "tests/.venv38/site.py"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic public fixture")
    assert {p.relative_to(tmp_path).as_posix() for p in release.collect_files(tmp_path)} == set(names[:4])


@pytest.mark.skipif(__import__('sys').platform != 'linux', reason='real POSIX links; Windows reparse tested separately')
@pytest.mark.parametrize("kind", ["file", "directory", "dangling", "root"])
def test_real_redirected_source_is_refused(tmp_path, monkeypatch, kind):
    root, external = tmp_path / "source", tmp_path / "external"
    root.mkdir()
    external.mkdir()
    (external / "probe.py").write_bytes(b"external synthetic marker")
    if kind == "root":
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
    elif kind == "directory":
        (root / "dsnnml").symlink_to(external, target_is_directory=True)
    else:
        (root / "dsnnml").mkdir()
        (root / "dsnnml/probe.py").symlink_to(external / ("missing" if kind == "dangling" else "probe.py"))

    def forbidden(*args, **kwargs):
        pytest.fail("redirected input must be refused before reading bytes")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    with pytest.raises(ValueError, match="symlink/reparse"):
        release.collect_files(root)


def test_windows_reparse_attribute_refused_before_file_read(tmp_path, monkeypatch):
    candidate = tmp_path / "design/linked.json"
    candidate.parent.mkdir()
    candidate.write_bytes(b"synthetic reparse marker")
    original = Path.lstat

    def info(path):
        value = original(path)
        if path == candidate:
            return SimpleNamespace(st_mode=value.st_mode, st_file_attributes=1024)
        return value

    monkeypatch.setattr(Path, "lstat", info)
    with pytest.raises(ValueError, match="symlink/reparse"):
        release.collect_files(tmp_path)


def test_offline_prepare_rejects_redirected_root_before_reading_config(tmp_path, monkeypatch):
    original = Path.lstat

    def info(path):
        value = original(path)
        if path == tmp_path:
            return SimpleNamespace(st_mode=value.st_mode, st_file_attributes=1024)
        return value

    def forbidden(*args, **kwargs):
        pytest.fail("redirected root must be rejected before reading configuration")

    monkeypatch.setattr(Path, "lstat", info)
    monkeypatch.setattr(offline, "bound", forbidden)
    with pytest.raises(ValueError, match="symlink/reparse"):
        offline.prepare(tmp_path, tmp_path / "missing-config", "0" * 64, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("entry", ["release", "windows"])
def test_both_bundle_entries_refuse_before_reading_sensitive_contents_or_output(tmp_path, monkeypatch, entry):
    root = tmp_path / "source"
    candidate = root / "design/.env"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"synthetic marker")
    image = tmp_path / "image.tar"
    image.write_bytes(b"synthetic image placeholder")
    output = tmp_path / "not-created/output.zip"
    original = Path.read_bytes

    def read(path):
        if path == candidate:
            pytest.fail("entry opened a sensitive source")
        return original(path)

    def archive(*args, **kwargs):
        pytest.fail("no archive may be created during refusal checks")

    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(release.zipfile, "ZipFile", archive)
    with pytest.raises(ValueError, match="sensitive/runtime"):
        if entry == "release":
            release.build_bundle(root, output)
        else:
            windows.build_windows_bundle(root, tmp_path / "missing-wheels", image, output)
    assert not output.parent.exists()


def test_cpu_compose_guard_detects_nested_gpu_reservation(monkeypatch):
    compose = docker._compose()
    compose["services"]["api"]["deploy"] = {"resources": {"reservations": {
        "devices": [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]}}}
    monkeypatch.setattr(docker, "_compose", lambda: compose)
    with pytest.raises(AssertionError):
        docker.test_gpu_compose_reserves_one_nvidia_device_without_changing_cpu_compose()


def test_maintainer_fixture_bounds_accepted_connection_before_reading(tmp_path, monkeypatch):
    calls = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, value):
            assert 0 < value < 5
            calls.append("connection timeout")

        def sendall(self, value):
            pass

    class Server(Connection):
        def bind(self, path):
            pass

        def listen(self, count):
            pass

        def settimeout(self, value):
            calls.append("listener timeout")

        def accept(self):
            return Connection(), None

    class Thread:
        def __init__(self, target):
            self.target = target

        def start(self):
            self.target()

        def join(self, timeout):
            pass

        def is_alive(self):
            return False

    def receive(connection, limit):
        assert calls == ["listener timeout", "connection timeout"]
        return {"challenge": "synthetic"}

    monkeypatch.setattr(protocol.socket, "AF_UNIX", 1, raising=False)  # No real socket is created.
    monkeypatch.setattr(protocol.socket, "socket", lambda *args: Server())
    monkeypatch.setattr(protocol.threading, "Thread", Thread)
    monkeypatch.setattr(protocol, "receive", receive)
    monkeypatch.setattr(protocol, "request", lambda *args: {"recovery_authorized": False})
    protocol.test_challenge_bound_reply_never_accepts_stale_or_changed_envelope(tmp_path, "valid")
    assert calls == ["listener timeout", "connection timeout"]
