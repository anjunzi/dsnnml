"""Local HTTPS S3-protocol fixture, not a MinIO/IAM/signature validator.

Only synthetic credentials/objects are accepted. No filesystem persistence.
"""

import base64
import hashlib
import ipaddress
import ssl
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


@contextmanager
def s3_https_fixture(root):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DSNNML synthetic S3")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    cert_path, key_path = root / "test-ca.pem", root / "test-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    state = SimpleNamespace(objects={}, latest={}, requests=[], drop_put_reply=False, deny_prefix=None,
                            fail_put_key=None, truncate=False, redirect=False, after_put=None)
    lock = threading.Lock()

    def seed(key, payload, version="seed-v1"):
        state.objects[(key, version)] = payload
        state.latest[key] = version
        return version

    state.seed = seed

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, status, body=b"", **headers):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def failure(self, status, code):
            self.reply(status, f"<Error><Code>{code}</Code></Error>".encode())

        def route(self):
            parsed = urlsplit(self.path)
            key = unquote(parsed.path[len("/test-bucket/"):]) if parsed.path.startswith("/test-bucket/") else unquote(parsed.path)
            query = parse_qs(parsed.query, keep_blank_values=True)
            if (not parsed.path.startswith("/test-bucket/")
                    or "Credential=synthetic/" not in self.headers.get("Authorization", "")):
                self.failure(403, "AccessDenied")
                return
            state.requests.append((self.command, key, query))
            if state.deny_prefix and key.startswith(state.deny_prefix):
                self.failure(403, "AccessDenied")
                return
            if state.redirect:
                self.reply(307, Location="https://blocked.invalid/private")
                return
            if self.command == "PUT":
                size = int(self.headers.get("Content-Length", "0"))
                if size > 16 * 1024 * 1024:
                    self.failure(413, "EntityTooLarge")
                    return
                payload = self.rfile.read(size)
                if self.headers.get("If-None-Match") != "*":
                    self.failure(400, "InvalidRequest")
                    return
                checksum = base64.b64encode(hashlib.sha256(payload).digest()).decode()
                if self.headers.get("x-amz-checksum-sha256") != checksum:
                    self.failure(400, "BadDigest")
                    return
                if key == state.fail_put_key:
                    self.failure(503, "SlowDown")
                    return
                with lock:
                    if key in state.latest:
                        self.failure(412, "PreconditionFailed")
                        return
                    version = f"v{len(state.objects) + 1}"
                    seed(key, payload, version)
                # Optional external-store failure window: an owned service may
                # exit after the object is committed but before seeing a reply.
                if state.after_put is not None and state.after_put(key, version):
                    self.close_connection = True
                    return
                if state.drop_put_reply:
                    state.drop_put_reply = False
                    self.close_connection = True
                    return
                self.reply(200, **{"x-amz-version-id": version})
                return
            version = query.get("versionId", [state.latest.get(key)])[0]
            payload = state.objects.get((key, version))
            if payload is None:
                self.failure(404, "NoSuchVersion")
                return
            if state.truncate and self.command == "GET":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("x-amz-version-id", version)
                self.end_headers()
                self.wfile.write(payload[:1])
                self.close_connection = True
                return
            self.reply(200, payload, **{"x-amz-version-id": version})

        do_GET = do_PUT = do_HEAD = route

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_path), str(key_path))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    state.endpoint_url = f"https://127.0.0.1:{server.server_port}"
    state.ca_bundle = str(cert_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
