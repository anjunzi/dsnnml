from __future__ import annotations

import hashlib
import json
import ssl
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from dsnnml.service.remote_control_cli import main
from dsnnml.service.remote_control_server import (
    VerifiedMTLSH11Protocol,
    VerifiedPeerASGI,
    build_remote_control_server,
    build_remote_control_ssl_context,
    load_remote_worker_authorizer,
    verified_peer_from_ssl_object,
)
from dsnnml.service.remote_execution_http import (
    VERIFIED_MTLS_PEER_SCOPE_KEY,
    RemoteWorkerAuthorizationError,
    VerifiedMTLSPeer,
)

IDENTITY = "spiffe://dsnnml.local/worker/pool-a"


def _write_tls_material(tmp_path, *, remaining_days: int = 30):
    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=90))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
        .issuer_name(ca.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=remaining_days))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = tmp_path / "ca.pem"
    ca_key_path = tmp_path / "ca-key.pem"
    certificate_path = tmp_path / "server.pem"
    key_path = tmp_path / "server-key.pem"
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    ca_key_path.write_bytes(
        ca_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    certificate_path.write_bytes(server.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_path, certificate_path, key_path, server


def _write_client_material(tmp_path):
    now = datetime.now(timezone.utc)
    ca = x509.load_pem_x509_certificate((tmp_path / "ca.pem").read_bytes())
    ca_key = serialization.load_pem_private_key(
        (tmp_path / "ca-key.pem").read_bytes(),
        password=None,
    )
    client_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    client = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "worker")]))
        .issuer_name(ca.subject)
        .public_key(client_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.UniformResourceIdentifier(IDENTITY)]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    certificate_path = tmp_path / "client.pem"
    key_path = tmp_path / "client-key.pem"
    certificate_path.write_bytes(client.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        client_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, key_path, client, ca, ca_key


def _write_crl(tmp_path, *, client, ca, ca_key):
    now = datetime.now(timezone.utc)
    crl = (
        x509.CertificateRevocationListBuilder()
        .issuer_name(ca.subject)
        .last_update(now - timedelta(minutes=5))
        .next_update(now + timedelta(days=7))
        .add_revoked_certificate(
            x509.RevokedCertificateBuilder()
            .serial_number(client.serial_number)
            .revocation_date(now - timedelta(minutes=1))
            .build()
        )
        .sign(ca_key, hashes.SHA256())
    )
    path = tmp_path / "client.crl.pem"
    path.write_bytes(crl.public_bytes(serialization.Encoding.PEM))
    return path


def _complete_tls_handshake(server_context, client_context) -> None:
    server_in = ssl.MemoryBIO()
    server_out = ssl.MemoryBIO()
    client_in = ssl.MemoryBIO()
    client_out = ssl.MemoryBIO()
    server = server_context.wrap_bio(server_in, server_out, server_side=True)
    client = client_context.wrap_bio(
        client_in,
        client_out,
        server_side=False,
        server_hostname="localhost",
    )
    server_done = client_done = False
    for _ in range(100):
        if not client_done:
            try:
                client.do_handshake()
                client_done = True
            except ssl.SSLWantReadError:
                pass
        client_bytes = client_out.read()
        if client_bytes:
            server_in.write(client_bytes)
        if not server_done:
            try:
                server.do_handshake()
                server_done = True
            except ssl.SSLWantReadError:
                pass
        server_bytes = server_out.read()
        if server_bytes:
            client_in.write(server_bytes)
        if server_done and client_done:
            return
    raise AssertionError("TLS handshake did not complete")


def _write_grants(tmp_path, *, fingerprint: str = ""):
    path = tmp_path / "grants.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "grants": [
                    {
                        "service_identity": IDENTITY,
                        "worker_id_prefixes": ["pool-a-"],
                        "capabilities": ["PODReducer", "python38"],
                        "max_cpu_cores": 8,
                        "max_memory_mb": 16384,
                        "certificate_sha256_allowlist": (
                            [fingerprint] if fingerprint else []
                        ),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


class _FakeSSLObject:
    def __init__(self, certificate_der: bytes, identities) -> None:
        self._certificate_der = certificate_der
        self._identities = identities

    def getpeercert(self, binary_form=False):
        if binary_form:
            return self._certificate_der
        return {"subjectAltName": tuple(("URI", item) for item in self._identities)}


def test_verified_peer_comes_from_single_spiffe_uri() -> None:
    certificate = b"verified-certificate"
    peer = verified_peer_from_ssl_object(_FakeSSLObject(certificate, [IDENTITY]))

    assert peer.service_identity == IDENTITY
    assert peer.certificate_sha256 == hashlib.sha256(certificate).hexdigest()


@pytest.mark.parametrize("identities", [[], [IDENTITY, IDENTITY + "/other"]])
def test_verified_peer_rejects_missing_or_ambiguous_identity(identities) -> None:
    with pytest.raises(ValueError, match="exactly one SPIFFE"):
        verified_peer_from_ssl_object(_FakeSSLObject(b"certificate", identities))


def test_verified_peer_asgi_injects_transport_identity() -> None:
    observed = {}

    async def app(scope, receive, send):
        observed.update(scope)

    peer = VerifiedMTLSPeer(IDENTITY, "a" * 64)
    wrapper = VerifiedPeerASGI(app, peer)

    async def invoke():
        await wrapper({"type": "http", "headers": []}, None, None)

    import asyncio

    asyncio.run(invoke())
    assert observed[VERIFIED_MTLS_PEER_SCOPE_KEY] is peer


def test_build_ssl_context_requires_client_certificate_and_tls12(tmp_path) -> None:
    ca_path, certificate_path, key_path, _ = _write_tls_material(tmp_path)

    context, report = build_remote_control_ssl_context(
        certificate=certificate_path,
        private_key=key_path,
        client_ca_bundle=ca_path,
    )

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.minimum_version == ssl.TLSVersion.TLSv1_2
    assert report.client_certificate_required is True
    assert report.server_dns_names == ("localhost",)
    assert report.server_ip_addresses == ("127.0.0.1",)
    assert report.client_ca_certificates == 1


def test_build_ssl_context_rejects_certificate_near_expiry(tmp_path) -> None:
    ca_path, certificate_path, key_path, _ = _write_tls_material(
        tmp_path,
        remaining_days=2,
    )

    with pytest.raises(ValueError, match="expires within 7 days"):
        build_remote_control_ssl_context(
            certificate=certificate_path,
            private_key=key_path,
            client_ca_bundle=ca_path,
        )


def test_mtls_handshake_requires_valid_non_revoked_client(tmp_path) -> None:
    ca_path, certificate_path, key_path, _ = _write_tls_material(tmp_path)
    client_certificate, client_key, client, ca, ca_key = _write_client_material(
        tmp_path
    )
    server_context, _ = build_remote_control_ssl_context(
        certificate=certificate_path,
        private_key=key_path,
        client_ca_bundle=ca_path,
    )
    client_context = ssl.create_default_context(
        ssl.Purpose.SERVER_AUTH,
        cafile=str(ca_path),
    )
    client_context.load_cert_chain(str(client_certificate), str(client_key))

    _complete_tls_handshake(server_context, client_context)

    unauthenticated_context = ssl.create_default_context(
        ssl.Purpose.SERVER_AUTH,
        cafile=str(ca_path),
    )
    with pytest.raises(ssl.SSLError):
        _complete_tls_handshake(server_context, unauthenticated_context)

    crl_path = _write_crl(tmp_path, client=client, ca=ca, ca_key=ca_key)
    revoked_server_context, report = build_remote_control_ssl_context(
        certificate=certificate_path,
        private_key=key_path,
        client_ca_bundle=ca_path,
        crl_file=crl_path,
    )
    assert report.crl_enabled is True
    with pytest.raises(ssl.SSLError):
        _complete_tls_handshake(revoked_server_context, client_context)


def test_grant_fingerprint_overlap_accepts_only_configured_certificates(tmp_path) -> None:
    fingerprint = "A" * 64
    authorizer, report = load_remote_worker_authorizer(
        _write_grants(tmp_path, fingerprint=fingerprint)
    )
    arguments = {
        "worker_id": "pool-a-01",
        "capabilities": ("PODReducer",),
        "cpu_cores": 4,
        "memory_mb": 4096,
        "accelerator_kind": "",
        "accelerator_count": 0,
        "max_slots": 1,
    }

    authorizer.authorize(VerifiedMTLSPeer(IDENTITY, "a" * 64), **arguments)
    with pytest.raises(RemoteWorkerAuthorizationError, match="fingerprint"):
        authorizer.authorize(VerifiedMTLSPeer(IDENTITY, "b" * 64), **arguments)
    assert report["fingerprint_pinning_enabled"] == 1


def test_grant_loader_rejects_unknown_fields(tmp_path) -> None:
    path = _write_grants(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["grants"][0]["unexpected"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        load_remote_worker_authorizer(path)


def test_build_server_fixes_h11_protocol_and_supplied_context(tmp_path) -> None:
    ca_path, certificate_path, key_path, _ = _write_tls_material(tmp_path)
    context, _ = build_remote_control_ssl_context(
        certificate=certificate_path,
        private_key=key_path,
        client_ca_bundle=ca_path,
    )

    async def app(scope, receive, send):
        return None

    server = build_remote_control_server(
        app,
        host="127.0.0.1",
        port=8443,
        ssl_context=context,
        certificate=certificate_path,
        private_key=key_path,
        client_ca_bundle=ca_path,
    )

    assert server.config.http_protocol_class is VerifiedMTLSH11Protocol
    assert server.config.proxy_headers is False
    assert server.config.ssl is context


def test_cli_check_validates_without_creating_repository(tmp_path, capsys, monkeypatch) -> None:
    from dsnnml.service import remote_control_cli

    def forbidden(*args, **kwargs):
        pytest.fail("--check must not create a repository, app or listener")

    for name in ("RemoteExecutionRepository", "create_internal_remote_app", "build_remote_control_server"):
        monkeypatch.setattr(remote_control_cli, name, forbidden)
    ca_path, certificate_path, key_path, _ = _write_tls_material(tmp_path)
    jobs_dir = tmp_path / "jobs"

    result = main(
        [
            "--jobs-dir",
            str(jobs_dir),
            "--server-certificate",
            str(certificate_path),
            "--server-private-key",
            str(key_path),
            "--client-ca-bundle",
            str(ca_path),
            "--worker-grants",
            str(_write_grants(tmp_path)),
            "--check",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert result == 0
    assert report["status"] == "valid"
    assert report["remote_executor_registered"] is False
    assert not jobs_dir.exists()
