"""TLS boundary and deployment helpers for the private remote control plane."""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import typing as _typing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtendedKeyUsageOID
from uvicorn.protocols.http.h11_impl import H11Protocol

from dsnnml.service.remote_execution_http import (
    VERIFIED_MTLS_PEER_SCOPE_KEY,
    RemoteWorkerGrant,
    StaticRemoteWorkerAuthorizer,
    VerifiedMTLSPeer,
)

_PEM_CERTIFICATE = re.compile(
    b"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----",
    re.DOTALL,
)
_PEM_CRL = re.compile(
    b"-----BEGIN X509 CRL-----.*?-----END X509 CRL-----",
    re.DOTALL,
)


@dataclass(frozen=True)
class RemoteControlTLSReport:
    """Auditable certificate facts emitted before the listener starts."""

    server_certificate_sha256: str
    server_not_before: str
    server_not_after: str
    server_dns_names: _typing.Tuple[str, ...]
    server_ip_addresses: _typing.Tuple[str, ...]
    client_ca_certificates: int
    client_ca_earliest_expiry: str
    crl_enabled: bool
    crl_next_update: str
    minimum_tls_version: str = "TLSv1.2"
    client_certificate_required: bool = True

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {
            "server_certificate_sha256": self.server_certificate_sha256,
            "server_not_before": self.server_not_before,
            "server_not_after": self.server_not_after,
            "server_dns_names": list(self.server_dns_names),
            "server_ip_addresses": list(self.server_ip_addresses),
            "client_ca_certificates": self.client_ca_certificates,
            "client_ca_earliest_expiry": self.client_ca_earliest_expiry,
            "crl_enabled": self.crl_enabled,
            "crl_next_update": self.crl_next_update,
            "minimum_tls_version": self.minimum_tls_version,
            "client_certificate_required": self.client_certificate_required,
        }


class VerifiedPeerASGI:
    """Inject one identity derived from the connection's verified TLS peer."""

    def __init__(self, app: Any, peer: VerifiedMTLSPeer) -> None:
        peer.validate()
        self._app = app
        self._peer = peer

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http":
            scope = dict(scope)
            scope[VERIFIED_MTLS_PEER_SCOPE_KEY] = self._peer
        await self._app(scope, receive, send)


class VerifiedMTLSH11Protocol(H11Protocol):
    """H11 protocol that trusts identity only from the live TLS session."""

    def connection_made(self, transport) -> None:
        super().connection_made(transport)
        try:
            ssl_object = transport.get_extra_info("ssl_object")
            peer = verified_peer_from_ssl_object(ssl_object)
        except (TypeError, ValueError, ssl.SSLError):
            self.logger.warning("remote control connection rejected: invalid mTLS peer")
            transport.close()
            return
        self.app = VerifiedPeerASGI(self.app, peer)


def verified_peer_from_ssl_object(ssl_object: Any) -> VerifiedMTLSPeer:
    """Extract a single SPIFFE URI SAN and fingerprint after TLS verification."""

    if ssl_object is None or not hasattr(ssl_object, "getpeercert"):
        raise TypeError("remote control connection requires a TLS peer certificate")
    certificate_der = ssl_object.getpeercert(binary_form=True)
    certificate_info = ssl_object.getpeercert()
    if not isinstance(certificate_der, bytes) or not certificate_der:
        raise ValueError("remote control TLS peer certificate is unavailable")
    if not isinstance(certificate_info, Mapping):
        raise ValueError("remote control TLS peer certificate details are unavailable")
    identities = [
        value
        for kind, value in certificate_info.get("subjectAltName", ())
        if kind == "URI" and isinstance(value, str) and value.startswith("spiffe://")
    ]
    if len(identities) != 1:
        raise ValueError("remote control TLS peer requires exactly one SPIFFE URI SAN")
    peer = VerifiedMTLSPeer(
        service_identity=identities[0],
        certificate_sha256=hashlib.sha256(certificate_der).hexdigest(),
    )
    peer.validate()
    return peer


def build_remote_control_ssl_context(
    *,
    certificate: Path,
    private_key: Path,
    client_ca_bundle: Path,
    private_key_password: _typing.Union[str, None] = None,
    crl_file: _typing.Union[Path, None] = None,
    minimum_remaining_days: int = 7,
) -> _typing.Tuple[ssl.SSLContext, RemoteControlTLSReport]:
    """Validate deployment material and build a fail-closed mTLS context."""

    if not isinstance(minimum_remaining_days, int) or minimum_remaining_days < 0:
        raise ValueError("minimum_remaining_days must be a nonnegative integer")
    certificate = _required_file(certificate, "server certificate")
    private_key = _required_file(private_key, "server private key")
    client_ca_bundle = _required_file(client_ca_bundle, "client CA bundle")
    if crl_file is not None:
        crl_file = _required_file(crl_file, "client certificate revocation list")

    now = datetime.now(timezone.utc)
    server_certificate = _load_certificates(certificate)[0]
    _validate_server_certificate(
        server_certificate,
        now=now,
        minimum_remaining_days=minimum_remaining_days,
    )
    ca_certificates = _load_certificates(client_ca_bundle)
    _validate_ca_certificates(
        ca_certificates,
        now=now,
        minimum_remaining_days=minimum_remaining_days,
    )
    crl_next_update = ""
    if crl_file is not None:
        crl_next_update = _validate_crls(
            crl_file,
            ca_certificates=ca_certificates,
            now=now,
        )

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = False
    context.options |= ssl.OP_NO_COMPRESSION
    context.set_alpn_protocols(["http/1.1"])
    context.load_cert_chain(
        certfile=str(certificate),
        keyfile=str(private_key),
        password=private_key_password,
    )
    context.load_verify_locations(cafile=str(client_ca_bundle))
    if crl_file is not None:
        context.load_verify_locations(cafile=str(crl_file))
        context.verify_flags |= ssl.VERIFY_CRL_CHECK_LEAF

    dns_names, ip_addresses = _server_names(server_certificate)
    report = RemoteControlTLSReport(
        server_certificate_sha256=server_certificate.fingerprint(
            hashes.SHA256()
        ).hex(),
        server_not_before=_timestamp(_not_before(server_certificate)),
        server_not_after=_timestamp(_not_after(server_certificate)),
        server_dns_names=dns_names,
        server_ip_addresses=ip_addresses,
        client_ca_certificates=len(ca_certificates),
        client_ca_earliest_expiry=_timestamp(
            min(_not_after(item) for item in ca_certificates)
        ),
        crl_enabled=crl_file is not None,
        crl_next_update=crl_next_update,
    )
    return context, report


def load_remote_worker_authorizer(
    path: Path,
) -> _typing.Tuple[StaticRemoteWorkerAuthorizer, _typing.Dict[str, Any]]:
    """Load a strict, immutable SPIFFE identity grant snapshot."""

    path = _required_file(path, "remote Worker grants")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise ValueError("remote Worker grants require schema_version 1.0")
    unknown_root_fields = set(payload) - {
        "schema_version",
        "grants",
        "observer_identities",
    }
    if unknown_root_fields:
        raise ValueError(
            f"remote Worker grants have unknown fields: {sorted(unknown_root_fields)}"
        )
    observer_identities = _string_tuple(
        payload,
        "observer_identities",
        default=(),
    )
    if any(not identity.startswith("spiffe://") for identity in observer_identities):
        raise ValueError("remote observer identities must be SPIFFE identities")
    if len(set(observer_identities)) != len(observer_identities):
        raise ValueError("remote observer identities cannot contain duplicates")
    rows = payload.get("grants")
    if not isinstance(rows, list) or not rows:
        raise ValueError("remote Worker grants require a non-empty grants array")
    grants = {}
    allowed_fields = {
        "service_identity",
        "worker_id_prefixes",
        "capabilities",
        "max_cpu_cores",
        "max_memory_mb",
        "accelerator_kinds",
        "max_accelerator_count",
        "max_slots",
        "certificate_sha256_allowlist",
    }
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"remote Worker grant {index} must be an object")
        unknown = set(row) - allowed_fields
        if unknown:
            raise ValueError(
                f"remote Worker grant {index} has unknown fields: {sorted(unknown)}"
            )
        identity = row.get("service_identity")
        if not isinstance(identity, str) or not identity.startswith("spiffe://"):
            raise ValueError(
                f"remote Worker grant {index} requires a SPIFFE service_identity"
            )
        if identity in grants:
            raise ValueError(f"duplicate remote Worker service_identity: {identity}")
        grant = RemoteWorkerGrant(
            worker_id_prefixes=_string_tuple(row, "worker_id_prefixes"),
            capabilities=frozenset(_string_tuple(row, "capabilities")),
            max_cpu_cores=_positive_int(row, "max_cpu_cores"),
            max_memory_mb=_positive_int(row, "max_memory_mb"),
            accelerator_kinds=frozenset(
                _string_tuple(row, "accelerator_kinds", default=("",))
            ),
            max_accelerator_count=_nonnegative_int(
                row,
                "max_accelerator_count",
                default=0,
            ),
            max_slots=_positive_int(row, "max_slots", default=1),
            certificate_sha256_allowlist=frozenset(
                _string_tuple(
                    row,
                    "certificate_sha256_allowlist",
                    default=(),
                )
            ),
        )
        grant.validate()
        grants[identity] = grant
    authorizer = StaticRemoteWorkerAuthorizer(grants)
    report = {
        "schema_version": "1.0",
        "grant_count": len(grants),
        "identities": sorted(grants),
        "fingerprint_pinning_enabled": sum(
            bool(grant.certificate_sha256_allowlist) for grant in grants.values()
        ),
        "observer_identities": sorted(observer_identities),
    }
    return authorizer, report


def build_remote_control_server(
    app: Any,
    *,
    host: str,
    port: int,
    ssl_context: ssl.SSLContext,
    certificate: Path,
    private_key: Path,
    client_ca_bundle: Path,
    private_key_password: _typing.Union[str, None] = None,
    limit_concurrency: int = 256,
    backlog: int = 512,
    log_level: str = "info",
) -> uvicorn.Server:
    """Build the single-process H11 server used by the private listener."""

    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("remote control port must be between 1 and 65535")
    if not isinstance(limit_concurrency, int) or limit_concurrency < 1:
        raise ValueError("remote control concurrency limit must be positive")
    if not isinstance(backlog, int) or backlog < 1:
        raise ValueError("remote control backlog must be positive")
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        http=VerifiedMTLSH11Protocol,
        ws="none",
        lifespan="on",
        proxy_headers=False,
        server_header=False,
        date_header=True,
        limit_concurrency=limit_concurrency,
        backlog=backlog,
        timeout_keep_alive=5,
        log_level=log_level,
        ssl_certfile=str(certificate),
        ssl_keyfile=str(private_key),
        ssl_keyfile_password=private_key_password,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
        ssl_ca_certs=str(client_ca_bundle),
    )
    config.load()
    config.ssl = ssl_context
    return uvicorn.Server(config)


def _required_file(path: Path, name: str) -> Path:
    if not isinstance(path, Path):
        path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not a file: {path}")
    return path


def _load_certificates(path: Path) -> _typing.Tuple[x509.Certificate, ...]:
    blocks = _PEM_CERTIFICATE.findall(path.read_bytes())
    if not blocks:
        raise ValueError(f"certificate file contains no PEM certificates: {path}")
    return tuple(x509.load_pem_x509_certificate(block) for block in blocks)


def _validate_server_certificate(
    certificate: x509.Certificate,
    *,
    now: datetime,
    minimum_remaining_days: int,
) -> None:
    _validate_certificate_window(
        certificate,
        now=now,
        minimum_remaining_days=minimum_remaining_days,
        name="server certificate",
    )
    try:
        basic = certificate.extensions.get_extension_for_class(
            x509.BasicConstraints
        ).value
    except x509.ExtensionNotFound as exc:
        raise ValueError("server certificate requires BasicConstraints") from exc
    if basic.ca:
        raise ValueError("server certificate cannot be a CA certificate")
    try:
        usage = certificate.extensions.get_extension_for_class(
            x509.ExtendedKeyUsage
        ).value
    except x509.ExtensionNotFound as exc:
        raise ValueError("server certificate requires serverAuth EKU") from exc
    if ExtendedKeyUsageOID.SERVER_AUTH not in usage:
        raise ValueError("server certificate is not valid for serverAuth")
    dns_names, ip_addresses = _server_names(certificate)
    if not dns_names and not ip_addresses:
        raise ValueError("server certificate requires a DNS or IP SAN")


def _validate_ca_certificates(
    certificates: _typing.Tuple[x509.Certificate, ...],
    *,
    now: datetime,
    minimum_remaining_days: int,
) -> None:
    for certificate in certificates:
        _validate_certificate_window(
            certificate,
            now=now,
            minimum_remaining_days=minimum_remaining_days,
            name="client CA certificate",
        )
        try:
            basic = certificate.extensions.get_extension_for_class(
                x509.BasicConstraints
            ).value
        except x509.ExtensionNotFound as exc:
            raise ValueError("client CA certificate requires BasicConstraints") from exc
        if not basic.ca:
            raise ValueError("client CA bundle contains a non-CA certificate")


def _validate_certificate_window(
    certificate: x509.Certificate,
    *,
    now: datetime,
    minimum_remaining_days: int,
    name: str,
) -> None:
    not_before = _not_before(certificate)
    not_after = _not_after(certificate)
    if now < not_before:
        raise ValueError(f"{name} is not yet valid")
    if now >= not_after:
        raise ValueError(f"{name} has expired")
    if (not_after - now).total_seconds() < minimum_remaining_days * 86400:
        raise ValueError(
            f"{name} expires within {minimum_remaining_days} days"
        )


def _validate_crls(
    path: Path,
    *,
    ca_certificates: _typing.Tuple[x509.Certificate, ...],
    now: datetime,
) -> str:
    blocks = _PEM_CRL.findall(path.read_bytes())
    if not blocks:
        raise ValueError("client CRL file contains no PEM CRL")
    ca_subjects = {item.subject for item in ca_certificates}
    next_updates = []
    for block in blocks:
        crl = x509.load_pem_x509_crl(block)
        if crl.issuer not in ca_subjects:
            raise ValueError("client CRL issuer is absent from the CA bundle")
        last_update = _crl_last_update(crl)
        next_update = _crl_next_update(crl)
        if last_update > now:
            raise ValueError("client CRL is not yet valid")
        if next_update is None or next_update <= now:
            raise ValueError("client CRL is expired or has no next_update")
        next_updates.append(next_update)
    return _timestamp(min(next_updates))


def _server_names(
    certificate: x509.Certificate,
) -> _typing.Tuple[_typing.Tuple[str, ...], _typing.Tuple[str, ...]]:
    try:
        san = certificate.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value
    except x509.ExtensionNotFound:
        return (), ()
    dns_names = tuple(sorted(san.get_values_for_type(x509.DNSName)))
    ip_addresses = tuple(
        sorted(str(item) for item in san.get_values_for_type(x509.IPAddress))
    )
    return dns_names, ip_addresses


def _not_before(certificate: x509.Certificate) -> datetime:
    value = getattr(certificate, "not_valid_before_utc", None)
    return value if value is not None else certificate.not_valid_before.replace(
        tzinfo=timezone.utc
    )


def _not_after(certificate: x509.Certificate) -> datetime:
    value = getattr(certificate, "not_valid_after_utc", None)
    return value if value is not None else certificate.not_valid_after.replace(
        tzinfo=timezone.utc
    )


def _crl_last_update(crl: x509.CertificateRevocationList) -> datetime:
    value = getattr(crl, "last_update_utc", None)
    return value if value is not None else crl.last_update.replace(tzinfo=timezone.utc)


def _crl_next_update(
    crl: x509.CertificateRevocationList,
) -> _typing.Union[datetime, None]:
    value = getattr(crl, "next_update_utc", None)
    if value is not None:
        return value
    legacy = crl.next_update
    return legacy.replace(tzinfo=timezone.utc) if legacy is not None else None


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _string_tuple(
    row: Mapping[str, Any],
    name: str,
    *,
    default: _typing.Union[_typing.Tuple[str, ...], None] = None,
) -> _typing.Tuple[str, ...]:
    value = row.get(name, default)
    if not isinstance(value, list) and not isinstance(value, tuple):
        raise ValueError(f"remote Worker grant {name} must be an array")
    if any(not isinstance(item, str) for item in value):
        raise ValueError(f"remote Worker grant {name} must contain strings")
    return tuple(value)


def _positive_int(
    row: Mapping[str, Any],
    name: str,
    *,
    default: _typing.Union[int, None] = None,
) -> int:
    value = row.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"remote Worker grant {name} must be positive")
    return value


def _nonnegative_int(
    row: Mapping[str, Any],
    name: str,
    *,
    default: int,
) -> int:
    value = row.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"remote Worker grant {name} must be nonnegative")
    return value
