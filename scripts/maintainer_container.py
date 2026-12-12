"""Fail-closed Docker boundary for a single enrolled, same-host container.

Docker daemon/host administrators are trusted. This is not remote attestation,
nor proof about processes outside the enrolled private PID namespace.
"""
import http.client
import json
import os
import re
import socket
import subprocess
from pathlib import Path

from dsnnml.service.maintainer_protocol import digest


def docker(*args):
    result = subprocess.run(["docker", "--host", "unix:///var/run/docker.sock", *args], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise ValueError("Docker operation failed: " + result.stderr[-1000:])
    if len(result.stdout) > 4 * 1024 * 1024:
        raise ValueError("Docker observation exceeds bounds")
    return result.stdout.strip()


def inspect(container):
    if not re.fullmatch("[0-9a-f]{64}", container):
        raise ValueError("full immutable container ID required")
    values = json.loads(docker("container", "inspect", container))
    if len(values) != 1 or values[0]["Id"] != container:
        raise ValueError("container identity unavailable")
    return values[0]


def host():
    # Docker CLI info also enumerates client extensions. Observe only the local
    # engine /info endpoint, bounded and pinned to the same socket as commands.
    connection = http.client.HTTPConnection("localhost", timeout=2)
    connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.sock.settimeout(2)
    try:
        connection.sock.connect("/var/run/docker.sock")
        connection.request("GET", "/info")
        response = connection.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        if response.status != 200 or len(raw) > 4 * 1024 * 1024:
            raise ValueError("local Docker engine information unavailable")
        value = json.loads(raw)
    finally:
        connection.close()
    if value.get("OSType") != "linux" or not value.get("ID"):
        raise ValueError("Linux Docker engine identity required")
    return dict(engine_id=value["ID"], boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def identity(value, root, jobs, *, audit_mounts=True):
    config, settings = value["Config"], value["HostConfig"]
    if (config.get("User") != "10001:10001" or settings.get("Privileged")
            or settings.get("PidMode") not in ("", "private")
            or settings.get("IpcMode") not in ("private", "none")
            or settings.get("NetworkMode") not in ("none", "bridge")
            or settings.get("CapAdd") or settings.get("CapDrop") != ["ALL"]
            or settings.get("SecurityOpt") != ["no-new-privileges"]
            or not settings.get("ReadonlyRootfs") or settings.get("Init")
            or settings.get("RestartPolicy", {}).get("Name") != "no"
            or settings.get("Devices") or settings.get("VolumesFrom")
            or settings.get("AutoRemove") or settings.get("UsernsMode") not in ("", "private")):
        raise ValueError("container does not meet the planned-stop isolation contract")
    mounts = value["Mounts"]
    writable = [m for m in mounts if m.get("RW")]
    expected = str(Path(jobs))
    if (len(writable) != 1 or writable[0].get("Type") != "bind"
            or writable[0].get("Source") != expected or writable[0].get("Destination") != "/jobs"):
        raise ValueError("exactly one writable task-store bind at /jobs required")
    public = [m for m in mounts if m.get("Destination") == "/maintainer"]
    if (len(public) != 1 or public[0].get("RW") or public[0].get("Type") != "bind"
            or public[0].get("Source") != str(root / "public")):
        raise ValueError("read-only public supervisor mount required")
    for mount in mounts:
        if mount.get("Type") != "bind" or mount.get("Propagation") != "rprivate":
            raise ValueError("only private bind mounts supported")
        source = Path(mount["Source"])
        if source != root / "public" and (source == root or source in root.parents or root in source.parents):
            raise ValueError("private supervisor authority must not be mounted")
        if source.name.endswith(".sock") or not source.is_dir() or source.resolve() != source:
            raise ValueError("socket, non-directory or redirected bind rejected")
        if audit_mounts and source not in {Path(jobs), root / "public"}:
            # A read-only bind does NOT make a nested Unix socket read-only.
            # Inspect bounded code/data trees; never mount a broad system tree.
            entries = 0
            for directory, directories, files in os.walk(str(source), followlinks=False):
                for name in directories + files:
                    entry = Path(directory) / name
                    entries += 1
                    if entries > 20000 or entry.is_symlink() or entry.is_socket():
                        raise ValueError("read-only bind contains redirects/sockets or exceeds inspection bound")
    # /tmp is volatile and never used as recovery evidence.
    if set(settings.get("Tmpfs") or {}) - {"/tmp"}:
        raise ValueError("only /tmp tmpfs supported")
    if config.get("Volumes"):
        raise ValueError("implicit image volumes not supported")
    return dict(container_id=value["Id"], image_id=value["Image"],
                configuration_sha256=digest(dict(config=config, host_config=settings, mounts=mounts)),
                host=host())


def exclusive(target, jobs, *, include_readers=False):
    ids = docker("ps", "--no-trunc", "--format", "{{.ID}}").splitlines()
    if len(ids) > 128:
        raise ValueError("too many containers for bounded task-store observation")
    for identifier in ids:
        if identifier == target["container_id"]:
            continue
        for mount in inspect(identifier)["Mounts"]:
            if not include_readers and not mount.get("RW"):
                continue
            source, task = Path(mount["Source"]), Path(jobs)
            if not source.is_absolute():
                raise ValueError("other writable mount cannot be observed on this host")
            source, task = source.resolve(strict=True), task.resolve(strict=True)
            def inode(path):
                metadata = path.stat()
                return metadata.st_dev, metadata.st_ino
            # Include physical directory identity: a bind alias can have a
            # different resolved spelling while naming the same storage.
            overlap = (inode(source) in {inode(p) for p in (task, *task.parents)}
                       or inode(task) in {inode(p) for p in (source, *source.parents)})
            if overlap or source == task or source in task.parents or task in source.parents:
                raise ValueError("task store is mounted by another running container")


def verify(state, root, *, running=None):
    target = state["target"]
    if not isinstance(target, dict):
        raise ValueError("no enrolled container")
    value = inspect(target["container_id"])
    if identity(value, root, state["jobs"], audit_mounts=False) != target:
        raise ValueError("host, image or container configuration changed")
    runtime = value["State"]
    if runtime.get("Dead") or runtime.get("Restarting") or runtime.get("Paused"):
        raise ValueError("container state is not verifiable")
    if running is True and (runtime.get("Status") != "running" or not runtime.get("Running") or runtime.get("Pid", 0) <= 0):
        raise ValueError("enrolled service is not running")
    if running is False and (runtime.get("Running") or runtime.get("Pid") != 0 or runtime.get("Status") not in {"created", "exited"}):
        raise ValueError("old container has not stopped")
    exclusive(target, state["jobs"])
    return value


def process_identity(container):
    code = "import json; from dsnnml.service.pod_process_identity import capture_pod_process; print(json.dumps(capture_pod_process(1)))"
    return json.loads(docker("exec", container, "python", "-B", "-c", code))
