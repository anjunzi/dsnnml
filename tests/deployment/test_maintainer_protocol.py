"""Faults at the external signed Unix-socket boundary; no Run credentials forged."""
import hashlib
import socket
import sys
import threading

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from dsnnml.service.maintainer_protocol import CONTRACT, canonical, decode, receive, request


@pytest.mark.parametrize("raw", [b'{"state":1,"state":2}', b'{"value":NaN}', b'[]', b'null'])
def test_ambiguous_protocol_json_is_rejected(raw):
    with pytest.raises(ValueError):
        decode(raw)


@pytest.mark.skipif(sys.platform != "linux", reason="Unix supervisor transport")
@pytest.mark.parametrize("fault", ["replay", "signature", "contract", "oversize", "truncated", "valid"])
def test_challenge_bound_reply_never_accepts_stale_or_changed_envelope(tmp_path, fault):
    key = Ed25519PrivateKey.generate()
    raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    (tmp_path / "verification-key").write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    failures = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(tmp_path / "supervisor.sock"))
        server.listen(1)
        server.settimeout(5)

        def reply():
            try:
                connection, _ = server.accept()
                with connection:
                    connection.settimeout(2.0)  # Listener timeout is not inherited by accepted sockets.
                    query = receive(connection, 4096)
                    payload = dict(contract=CONTRACT, challenge=query["challenge"], recovery_authorized=False)
                    if fault == "replay":
                        payload["challenge"] = "0" * 32
                    if fault == "contract":
                        payload["contract"] = "different-contract"
                    signature = key.sign(canonical(payload)).hex()
                    if fault == "signature":
                        signature = "0" * len(signature)
                    message = canonical(dict(payload=payload, signature=signature)) + b"\n"
                    if fault == "oversize":
                        message = b"x" * 65537 + b"\n"
                    if fault == "truncated":
                        message = b'{"payload":'
                    try:
                        connection.sendall(message)
                    except BrokenPipeError:
                        assert fault == "oversize"
            except BaseException as exc:
                failures.append(exc)

        thread = threading.Thread(target=reply)
        thread.start()
        try:
            if fault == "valid":
                assert request(tmp_path, pin)["recovery_authorized"] is False
            else:
                with pytest.raises((ValueError, InvalidSignature)):
                    request(tmp_path, pin)
        finally:
            thread.join(timeout=5)
        assert not thread.is_alive() and not failures
