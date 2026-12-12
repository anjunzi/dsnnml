"""Host CLI contract with a simulated Docker boundary, never a real stop proof.

Only new synthetic stores; no image, training, artifact movement or deletion.
Real locks and durable host records are exercised through maintainer commands.
"""
import copy
import json
import subprocess
import sys
import uuid

import pytest

from dsnnml.service.maintainer_protocol import atomic, read
from dsnnml.service.pod_process_identity import capture_pod_process
from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="same-host Linux maintainer commands")


@pytest.fixture
def managed(tmp_path, monkeypatch, capsys):
    import os

    from scripts import maintainer_container, maintainer_supervisor

    root, jobs = tmp_path / "control", tmp_path / "jobs"
    container_id = "a" * 64
    owner = capture_pod_process(os.getpid())
    value = dict(Id=container_id, Image="sha256:" + "b" * 64,
        Config=dict(User="10001:10001"), HostConfig=dict(CapDrop=["ALL"],
        SecurityOpt=["no-new-privileges"], ReadonlyRootfs=True,
        RestartPolicy=dict(Name="no"), PidMode="private", IpcMode="private", NetworkMode="none", UsernsMode=""),
        Mounts=[dict(Type="bind", Source=str(jobs), Destination="/jobs", RW=True, Propagation="rprivate"),
                dict(Type="bind", Source=str(root / "public"), Destination="/maintainer", RW=False,
                     Propagation="rprivate")],
        State=dict(Status="created", Running=False, Pid=0, StartedAt="never"))
    state = dict(value=value, lock=None, starts=0, other=None)

    def docker(*args):
        if args[:2] == ("container", "inspect"):
            item = state["value"] if args[2] == container_id else state["other"]
            assert item is not None and item["Id"] == args[2]
            return json.dumps([item])
        if args[0] == "ps":
            return "\n".join(item["Id"] for item in (state["value"], state["other"])
                             if item is not None and item["State"]["Running"])
        if args[0] == "exec":
            return json.dumps(owner)
        if args[0] == "start":
            state["starts"] += 1
            state["value"]["State"] = dict(Status="running", Running=True, Pid=os.getpid(),
                                         StartedAt="synthetic-start-" + str(state["starts"]))
            state["lock"] = AnalysisOwnerLock(jobs / ".maintainer-owner.lock")
            atomic(jobs / ".maintainer-start.json", dict(store_id=read(jobs / ".maintainer-store.json")["store_id"],
                   nonce=uuid.uuid4().hex, owner=owner))
            return container_id
        if args[0] == "kill":
            state["lock"].close()
            state["lock"] = None
            state["value"]["State"].update(Status="exited", Running=False, Pid=0)
            return container_id
        raise AssertionError("unexpected Docker command " + repr(args))

    monkeypatch.setattr(maintainer_container, "docker", docker)
    monkeypatch.setattr(maintainer_container, "host", lambda: dict(engine_id="synthetic-engine",
                        boot_id=owner["identity"]["scope"]["boot_id"]))

    def command(action, *args, success=True):
        code = maintainer_supervisor.main([action, "--root", str(root), *map(str, args)])
        output = capsys.readouterr().out.strip().splitlines()
        assert code == (0 if success else 1), output
        return json.loads(output[-1])

    command("init", "--jobs", jobs, "--maintenance")
    command("enroll", "--container", container_id)
    try:
        yield command, state, root, jobs
    finally:
        if state["lock"] is not None:
            state["lock"].close()


def test_planned_service_use_and_fence_survive_command_restart(managed):
    command, engine, root, jobs = managed
    command("start")
    using = command("maintenance-status")
    assert using["uses"] == [{"generation": 1, "state": "active"}]
    assert "planned stopped" in command("maintenance-begin", "--request-id", "check-1", success=False)["error"]
    command("stop", "--checkpoint-stop")
    marker_before = (jobs / ".maintainer-store.json").read_bytes()
    fenced = command("maintenance-begin", "--request-id", "check-1")
    assert fenced["fence"] == {"request_id": "check-1", "generation": 1, "state": "held"}
    assert fenced["uses"] == [{"generation": 1, "state": "stopped"}]
    assert fenced["isolation_allowed"] is False and fenced["coverage_complete"] is False
    assert command("maintenance-status") == fenced
    # A new Python process reads the same durable fence; no daemon or Docker is
    # contacted for status, and start must fail before any Docker invocation.
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.maintainer_supervisor",
                             "maintenance-status", "--root", str(root)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == fenced
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.maintainer_supervisor",
                             "start", "--root", str(root)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 1 and "maintenance fence" in result.stdout
    assert command("maintenance-begin", "--request-id", "check-1") == fenced
    assert "maintenance fence" in command("start", success=False)["error"]
    assert engine["starts"] == 1
    assert "identity" in command("maintenance-end", "--request-id", "other", "--generation", 1,
                                 success=False)["error"]
    ended = command("maintenance-end", "--request-id", "check-1", "--generation", 1)
    assert ended["fence"]["state"] == "released"
    assert (jobs / ".maintainer-store.json").read_bytes() == marker_before
    command("start")
    assert engine["starts"] == 2
    assert command("maintenance-status")["uses"] == [
        {"generation": 1, "state": "stopped"}, {"generation": 2, "state": "active"}]


def test_readonly_container_use_and_live_store_lock_block_maintenance(managed):
    command, engine, root, jobs = managed
    command("start")
    command("stop", "--checkpoint-stop")
    reader = copy.deepcopy(engine["value"])
    reader["Id"] = "c" * 64
    reader["State"].update(Running=True, Status="running", Pid=123)
    reader["Mounts"] = [dict(Type="bind", Source=str(jobs), RW=False)]
    engine["other"] = reader
    assert "another running container" in command("maintenance-begin", "--request-id", "read-1",
                                                  success=False)["error"]
    assert command("maintenance-status")["fence"] is None
    engine["other"] = None
    lock = AnalysisOwnerLock(jobs / ".maintainer-owner.lock")
    try:
        command("maintenance-begin", "--request-id", "read-1", success=False)
        assert command("maintenance-status")["fence"] is None
    finally:
        lock.close()
    assert command("maintenance-begin", "--request-id", "read-1")["fence"]["state"] == "held"


def test_replayed_release_and_revocation_never_clear_a_new_fence(managed):
    command, engine, root, jobs = managed
    command("start")
    command("stop", "--checkpoint-stop")
    command("maintenance-begin", "--request-id", "first")
    command("maintenance-end", "--request-id", "first", "--generation", 1)
    assert "replay" in command("maintenance-begin", "--request-id", "first", success=False)["error"]
    current = command("maintenance-begin", "--request-id", "second")
    assert current["fence"]["generation"] == 2
    command("maintenance-end", "--request-id", "first", "--generation", 1, success=False)
    assert command("maintenance-status") == current
    command("revoke")
    command("maintenance-end", "--request-id", "second", "--generation", 2, success=False)
    command("start", success=False)
    assert command("maintenance-status") == current


@pytest.mark.parametrize("failure", ["unexpected_exit", "stop_commit", "start_failure"])
def test_unresolved_service_use_is_retained_and_cannot_be_adopted(managed, monkeypatch, failure):
    command, engine, root, jobs = managed
    from scripts import maintainer_container

    original = maintainer_container.docker
    if failure == "start_failure":
        def docker(*args):
            if args[0] == "start":
                raise OSError("synthetic external start failure")
            return original(*args)
        monkeypatch.setattr(maintainer_container, "docker", docker)
        command("start", success=False)
        expected = "reserved"
    else:
        command("start")
        if failure == "unexpected_exit":
            original("kill", "--signal", "KILL", engine["value"]["Id"])
        else:
            # A filesystem rename failure after the external stop is a real
            # persistence-boundary fault; never patch the service registry.
            import os
            replace = os.replace

            def broken_replace(source, destination):
                if not engine["value"]["State"]["Running"]:
                    raise OSError("synthetic failed stop commit")
                return replace(source, destination)
            monkeypatch.setattr(os, "replace", broken_replace)
        command("stop", "--checkpoint-stop", success=False)
        expected = "active"
    command("maintenance-begin", "--request-id", "unproven", success=False)
    assert command("maintenance-status")["uses"] == [{"generation": 1, "state": expected}]
    command("start", success=False)


@pytest.mark.parametrize("fault", ["missing_registry", "missing_fence", "changed_storage", "duplicate_request"])
def test_corrupt_private_record_never_turns_into_an_unfenced_start(managed, fault):
    command, engine, root, jobs = managed
    command("start")
    command("stop", "--checkpoint-stop")
    command("maintenance-begin", "--request-id", "protected")
    path = root / "private/state.json"
    original = path.read_bytes()
    value = json.loads(original)
    if fault == "missing_registry":
        del value["maintenance"]
    elif fault == "missing_fence":
        value["maintenance"]["fence"] = None
    elif fault == "changed_storage":
        value["maintenance"]["storage"]["inode"] += 1
    else:
        value["maintenance"]["request_ids"].append("protected")
    atomic(path, value)  # Only this test's new private record; no historical proof.
    corrupted = path.read_bytes()
    command("maintenance-status", success=False)
    command("start", success=False)
    assert path.read_bytes() == corrupted and engine["starts"] == 1
    path.write_bytes(original)


def test_changed_container_instance_does_not_release_fence(managed):
    command, engine, root, jobs = managed
    command("start")
    command("stop", "--checkpoint-stop")
    current = command("maintenance-begin", "--request-id", "identity")
    engine["value"]["State"]["StartedAt"] = "unregistered-other-instance"
    command("maintenance-end", "--request-id", "identity", "--generation", 1, success=False)
    assert command("maintenance-status") == current


def test_competing_operation_cannot_start_or_fence_before_lock_release(managed):
    command, engine, root, jobs = managed
    command("start")
    command("stop", "--checkpoint-stop")
    before = (root / "private/state.json").read_bytes()
    lock = AnalysisOwnerLock(root / "private/operation.lock")
    try:
        command("maintenance-begin", "--request-id", "competing", success=False)
        command("start", success=False)
        assert (root / "private/state.json").read_bytes() == before
        assert engine["starts"] == 1
    finally:
        lock.close()
    assert command("maintenance-begin", "--request-id", "competing")["fence"]["state"] == "held"


def test_opted_in_store_still_refuses_unmanaged_service_before_database_creation(managed):
    from dsnnml.service.app import create_app

    command, engine, root, jobs = managed
    with pytest.raises(ValueError, match="maintainer service entry"):
        create_app(jobs_dir=jobs)
    assert not (jobs / "control_plane.sqlite3").exists()
    assert command("maintenance-status")["uses"] == []
    command("maintenance-begin", "--request-id", "never-started", success=False)
