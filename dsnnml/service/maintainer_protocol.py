"""Bounded, challenge-bound attestations; no control operations in this protocol."""
import hashlib
import json
import os
from pathlib import Path
import socket
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

CONTRACT = "maintainer-attestation-v1"
MARKER = ".maintainer-store.json"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def decode(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate supervisor JSON field")
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=pairs)
    if type(value) is not dict:
        raise ValueError("supervisor message must be an object")
    canonical(value)  # Reject NaN/Infinity accepted by Python's JSON decoder.
    return value


def read(path, limit=2 * 1024 * 1024):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing/redirected maintainer record")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("maintainer record exceeds limit")
    return decode(raw)


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    descriptor = os.open(str(temporary), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))
    if os.name != "nt":
        descriptor = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def receive(stream, limit):
    raw = bytearray()
    while b"\n" not in raw:
        block = stream.recv(min(4096, limit + 1 - len(raw)))
        if not block:
            raise ValueError("incomplete supervisor reply")
        raw.extend(block)
        if len(raw) > limit:
            raise ValueError("supervisor message exceeds limit")
    if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
        raise ValueError("unexpected supervisor framing")
    return decode(raw)


def request(public, pin, operation="status", *, launch=None, source=None):
    public = Path(public)
    key_path = public / "verification-key"
    if key_path.is_symlink():
        raise ValueError("redirected verification key")
    key = key_path.read_bytes()
    if len(key) != 32 or hashlib.sha256(key).hexdigest() != pin:
        raise ValueError("maintainer verification key differs from enrollment")
    challenge = uuid.uuid4().hex
    query = dict(operation=operation, challenge=challenge, launch=launch, source=source)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(2.0)
        stream.connect(str(public / "supervisor.sock"))
        stream.sendall(canonical(query) + b"\n")
        envelope = receive(stream, 65536)
    if type(envelope) is not dict or set(envelope) != {"payload", "signature"}:
        raise ValueError("invalid supervisor envelope")
    payload = envelope["payload"]
    Ed25519PublicKey.from_public_bytes(key).verify(bytes.fromhex(envelope["signature"]), canonical(payload))
    if payload.get("contract") != CONTRACT or payload.get("challenge") != challenge:
        raise ValueError("supervisor reply replay or contract mismatch")
    return payload
