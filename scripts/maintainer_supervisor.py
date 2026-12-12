"""Maintainer-only planned-stop tool. Never builds/exports images or adopts old Runs."""
import argparse
import hashlib
import json
import os
import re
import socketserver
import subprocess
import sys
import time
import uuid
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from dsnnml.service.maintainer_protocol import CONTRACT, atomic, canonical, read, receive, request
from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock


def write_new(path, value):
    descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def initialize(root, jobs, *, maintenance=False):
    root, jobs = Path(root).absolute(), Path(jobs).absolute()
    if root.resolve() != root or jobs.resolve() != jobs or root == jobs or root in jobs.parents or jobs in root.parents:
        raise ValueError("control and task storage must be separate non-redirected directories")
    if root.exists() or jobs.exists() and any(jobs.iterdir()):
        raise ValueError("fresh control and empty task storage required; no historical adoption")
    root.mkdir(parents=True, mode=0o700)
    private, public = root / "private", root / "public"
    private.mkdir(mode=0o700)
    public.mkdir(mode=0o755)
    jobs.mkdir(parents=True, exist_ok=True)
    if sys.platform == "linux" and os.geteuid() == 0:
        os.chown(str(jobs), 10001, 10001)
        lock_path = jobs / ".maintainer-owner.lock"
        with lock_path.open("xb") as stream:
            stream.write(b"0")
        os.chown(str(lock_path), 10001, 10001)
        os.chmod(str(lock_path), 0o600)
    key = Ed25519PrivateKey.generate()
    raw = key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    descriptor = os.open(str(private / "signing-key"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    with (public / "verification-key").open("xb") as stream:
        stream.write(pub)
    store_id = uuid.uuid4().hex
    pin = hashlib.sha256(pub).hexdigest()
    marker = dict(contract="maintainer-planned-store-v1", store_id=store_id, public_key_sha256=pin)
    extra = {}
    if maintenance:
        from scripts import maintainer_maintenance
        marker["maintenance_contract"] = maintainer_maintenance.CONTRACT
        extra["maintenance"] = maintainer_maintenance.initialize(jobs)
    write_new(jobs / ".maintainer-store.json", marker)
    os.chmod(str(jobs / ".maintainer-store.json"), 0o644)
    write_new(private / "state.json", dict(contract="maintainer-planned-stop-v1", store_id=store_id,
        jobs=str(jobs), state="unregistered", generation=0, sequence=0, receipts={}, target=None, launch=None, **extra))
    return dict(state="unregistered", store_id=store_id, public_key_sha256=pin,
                public_directory=str(public), recovery_authorized=False)


def load(root):
    root = Path(root).absolute()
    if root.resolve() != root or root.is_symlink():
        raise ValueError("redirected supervisor root")
    private = root / "private"
    for path in (root, private, private / "signing-key", private / "state.json"):
        if path.is_symlink() or os.name != "nt" and (path.stat().st_uid != os.geteuid() or path.stat().st_mode & 0o077):
            raise ValueError("supervisor private storage must be owner-only")
    state = read(private / "state.json")
    jobs = Path(state["jobs"])
    if not jobs.is_absolute() or jobs.resolve() != jobs:
        raise ValueError("redirected task store")
    marker = read(jobs / ".maintainer-store.json")
    public = Ed25519PrivateKey.from_private_bytes((private / "signing-key").read_bytes()).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    expected_marker = dict(contract="maintainer-planned-store-v1", store_id=state["store_id"],
                           public_key_sha256=hashlib.sha256(public).hexdigest())
    if "maintenance" in state:
        from scripts import maintainer_maintenance
        maintainer_maintenance.contract(state)
        expected_marker["maintenance_contract"] = maintainer_maintenance.CONTRACT
    if (marker != expected_marker
            or (root / "public/verification-key").read_bytes() != public):
        raise ValueError("task store identity changed")
    return root, state, marker


def save(root, state):
    state["sequence"] += 1
    atomic(root / "private/state.json", state)


def store_lock(state):
    return AnalysisOwnerLock(Path(state["jobs"]) / ".maintainer-owner.lock")


def enroll(root, state, container):
    from scripts.maintainer_container import identity, inspect, verify
    if state["state"] != "unregistered":
        raise ValueError("store already enrolled")
    value = inspect(container)
    if value["State"].get("Status") != "created":
        raise ValueError("only never-started containers can enroll")
    state["target"] = identity(value, root, state["jobs"])
    verify(state, root, running=False)
    lock = store_lock(state)
    try:
        state["state"] = "enrolled"
        save(root, state)
    finally:
        lock.close()


def start(root, state):
    from scripts.maintainer_container import docker, process_identity, verify
    from scripts.maintainer_maintenance import (
        record_service,
        require_start_allowed,
        reserve_service,
    )
    if state["state"] not in {"enrolled", "stopped"} or state["generation"] >= 64:
        raise ValueError("planned start unavailable; no adoption of uncertain state")
    require_start_allowed(state)
    verify(state, root, running=False)
    lock = store_lock(state)
    lock.close()
    bootstrap_path = Path(state["jobs"]) / ".maintainer-start.json"
    previous = read(bootstrap_path) if bootstrap_path.exists() else None
    state.update(state="starting", generation=state["generation"] + 1)
    reserve_service(state)
    save(root, state)  # Failure below remains closed, never implicitly adopted.
    docker("start", state["target"]["container_id"])
    bootstrap = None
    for _ in range(100):
        try:
            bootstrap = read(bootstrap_path)
            if bootstrap != previous:
                break
        except (ValueError, OSError):
            pass
        time.sleep(0.1)
    value = verify(state, root, running=True)
    owner = process_identity(state["target"]["container_id"])
    if (type(bootstrap) is not dict or set(bootstrap) != {"store_id", "nonce", "owner"}
            or bootstrap == previous or bootstrap["store_id"] != state["store_id"]
            or bootstrap["owner"] != owner or len(bootstrap["nonce"]) != 32
            or owner["identity"]["scope"]["boot_id"] != state["target"]["host"]["boot_id"]):
        raise ValueError("bootstrap not bound to the actual enrolled PID 1")
    # A cooperating wrapper must already own the task store. Do not mistake a
    # leftover file for a held OS lock.
    try:
        lock = store_lock(state)
    except BlockingIOError:
        pass
    else:
        lock.close()
        raise ValueError("service has not acquired exclusive task-store ownership")
    state.update(state="active", launch=dict(store_id=state["store_id"], generation=state["generation"],
        target=state["target"], bootstrap=bootstrap, started_at=value["State"]["StartedAt"]))
    record_service(state, "active")
    save(root, state)


def stop(root, state):
    import sqlite3
    from contextlib import closing

    from dsnnml.service.maintainer_session import proof_binding
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from scripts.maintainer_container import docker, verify

    if state["state"] not in {"active", "revoked", "starting", "stopping"}:
        raise ValueError("no planned active service to stop")
    value = verify(state, root)
    launch = state["launch"]
    eligible = state["state"] == "active" and launch is not None
    if eligible and (not value["State"]["Running"] or value["State"]["StartedAt"] != launch["started_at"]):
        raise ValueError("unplanned exit/restart cannot receive planned-stop evidence")
    revoked = state["state"] == "revoked"
    state["state"] = "revoked" if revoked else "stopping"
    save(root, state)
    if value["State"]["Running"]:
        # Explicit checkpoint-stop is not the HTTP cancellation operation.
        # SIGTERM's ordinary graceful shutdown can mark process-mode Runs as
        # canceled; never reinterpret those canceled Runs as failures later.
        docker("kill", "--signal", "KILL", state["target"]["container_id"])
    stopped = verify(state, root, running=False)
    if eligible and stopped["State"]["StartedAt"] != launch["started_at"]:
        raise ValueError("container instance changed while stopping")
    lock = store_lock(state)
    try:
        db = Path(state["jobs"]) / "control_plane.sqlite3"
        if eligible and db.exists():
            repository = ReadOnlyRunRepository(db)
            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
                rows = connection.execute("SELECT job_id FROM training_runs LIMIT 257").fetchall()
            if len(rows) > 256:
                raise ValueError("planned-stop Run inventory exceeds first-version bound")
            for (run_id,) in rows:
                record = repository.get_run_with_order(run_id)
                if record["run"].get("maintainer_launch") == launch:
                    state["receipts"][run_id] = dict(launch=launch, binding=proof_binding(record))
        state["state"] = "revoked" if revoked else "stopped"
        if eligible:
            from scripts.maintainer_maintenance import record_service
            record_service(state, "stopped")
        save(root, state)
    finally:
        lock.close()


def attest(root, state, query):
    from scripts.maintainer_container import verify
    if state["state"] != "active" or not state["launch"]:
        raise ValueError("no active maintainer session")
    current = verify(state, root, running=True)
    if (query.get("launch") != state["launch"]["bootstrap"]
            or current["State"]["StartedAt"] != state["launch"]["started_at"]):
        raise ValueError("session scope or container instance changed")
    result = dict(launch=state["launch"], recovery_authorized=False)
    if query.get("source") is not None:
        receipt = state["receipts"].get(query["source"])
        if not receipt or receipt["launch"]["generation"] >= state["generation"]:
            raise ValueError("source has no prior planned-stop receipt")
        result.update(receipt=receipt, recovery_authorized=True)
    return result


def daemon(root):
    if sys.platform != "linux":
        raise ValueError("supervisor execution requires Linux")
    root, state, marker = load(root)
    key = Ed25519PrivateKey.from_private_bytes((root / "private/signing-key").read_bytes())
    ownership = AnalysisOwnerLock(root / "private/daemon.lock")
    address = root / "public/supervisor.sock"
    if address.exists():
        # A live daemon holds the lock; a stale socket alone never proves liveness.
        if not address.is_socket() or address.is_symlink():
            ownership.close()
            raise ValueError("unexpected supervisor socket path")
        address.unlink()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(2.0)
            query = {}
            lock = None
            try:
                query = receive(self.request, 4096)
                if (set(query) != {"operation", "challenge", "launch", "source"}
                        or type(query["challenge"]) is not str or not re.fullmatch("[0-9a-f]{32}", query["challenge"])):
                    raise ValueError("invalid supervisor challenge")
                lock = AnalysisOwnerLock(root / "private/operation.lock")
                _, current, _ = load(root)
                if query.get("operation") not in {"status", "attest"}:
                    raise ValueError("unsupported read-only supervisor operation")
                payload = dict(contract=CONTRACT, challenge=query["challenge"], state=current["state"],
                               store_id=current["store_id"], sequence=current["sequence"], recovery_authorized=False)
                if query["operation"] == "attest":
                    payload.update(attest(root, current, query))
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                payload = dict(contract=CONTRACT, challenge=query.get("challenge"), error=str(exc), recovery_authorized=False)
            finally:
                if lock is not None:
                    lock.close()
            self.request.sendall(canonical(dict(payload=payload, signature=key.sign(canonical(payload)).hex())) + b"\n")

    try:
        with socketserver.UnixStreamServer(str(address), Handler) as server:
            os.chown(str(address), -1, 10001)
            os.chmod(str(address), 0o660)
            server.serve_forever(poll_interval=0.2)
    finally:
        ownership.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("init")
    command.add_argument("--root", type=Path, required=True)
    command.add_argument("--jobs", type=Path, required=True)
    command.add_argument("--maintenance", action="store_true", help="Fresh synthetic maintenance enrollment; no isolation permission")
    for name in ("daemon", "status", "enroll", "start", "stop", "revoke",
                 "maintenance-status", "maintenance-begin", "maintenance-end"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        if name == "enroll":
            command.add_argument("--container", required=True)
        if name == "stop":
            command.add_argument("--checkpoint-stop", action="store_true",
                help="Explicitly terminate the registered instance; uncommitted progress is lost, complete checkpoints retained")
        if name in {"maintenance-begin", "maintenance-end"}:
            command.add_argument("--request-id", required=True)
        if name == "maintenance-end":
            command.add_argument("--generation", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "init":
            result = initialize(args.root, args.jobs, maintenance=args.maintenance)
        elif args.action == "daemon":
            return daemon(args.root)
        elif args.action == "status":
            root, state, marker = load(args.root)
            result = request(root / "public", marker["public_key_sha256"])
            if "error" in result:
                raise ValueError(result["error"])
        else:
            if sys.platform != "linux":
                raise ValueError("maintainer container control requires Linux")
            root, _, _ = load(args.root)
            lock = AnalysisOwnerLock(root / "private/operation.lock")
            try:
                _, state, _ = load(root)
                if args.action.startswith("maintenance-"):
                    from scripts.maintainer_maintenance import report, transition
                    if args.action == "maintenance-status":
                        result = report(state)
                    else:
                        result = transition(root, state, args.request_id,
                                            generation=args.generation if args.action == "maintenance-end" else None)
                elif args.action == "enroll":
                    enroll(root, state, args.container)
                elif args.action == "start":
                    start(root, state)
                elif args.action == "stop":
                    if not args.checkpoint_stop:
                        raise ValueError("stop requires --checkpoint-stop; only committed checkpoints are retained")
                    stop(root, state)
                else:
                    state["state"] = "revoked"
                    save(root, state)
                if not args.action.startswith("maintenance-"):
                    result = dict(state=state["state"], generation=state["generation"], recovery_authorized=False)
            finally:
                lock.close()
        print(json.dumps(result))
        return 0
    except (ValueError, OSError, KeyError, TypeError, InvalidSignature, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(error=str(exc), recovery_authorized=False)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
